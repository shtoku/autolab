import ast
import json
import os
import re
import subprocess
import time
from difflib import SequenceMatcher
from typing import Literal, TypedDict
import httpx
from langgraph.graph import END, START, StateGraph

MAX_STEPS = int(os.getenv("MAX_STEPS", "5"))
HISTORY_FILE = "reports/history.md"
HISTORY_WINDOW = int(os.getenv("HISTORY_WINDOW", "10"))

STRATA_BASE_URL = os.getenv("STRATA_BASE_URL", "http://localhost:8080")
STRATA_OPENAI_URL = f"{STRATA_BASE_URL}/v1"
KEEP_MODELS_LOADED = os.getenv("KEEP_MODELS_LOADED", "0") == "1"

PLANNER_CFG = {
    "model": "default",
    # 1.15 produced malformed double family tags ("[lut] [lut]", "[fmm] <fmm>")
    # that corrupted island stats; island forcing now supplies the diversity.
    "temperature": 0.95,
    "top_p": 0.95,
    "presence_penalty": 0.9,
    "max_tokens": 4096,
    "reasoning_budget_tokens": 1500,
    "reasoning_budget_message": (
        "\nVerified math and 16GB VRAM limit up to N=100,000. Outputting the"
        " 2-line answer now."
    ),
    "chat_template_kwargs": {
        "enable_thinking": True,
        "reasoning_effort": "medium",
    },
}

CODER_CFG = {
    "model": "default",
    "temperature": 0.2,
    "top_p": 0.80,
    "presence_penalty": 0.0,
    "max_tokens": 4096,
    "chat_template_kwargs": {
        "enable_thinking": False,
    },
}

COORD_SPEC = """device = object_data.device
hologram_x = pitch * torch.arange(-width // 2, width // 2, device=device, dtype=torch.float32)  # (W,)
hologram_y = pitch * torch.arange(-height // 2, height // 2, device=device, dtype=torch.float32)  # (H,)
k = 2.0 * torch.pi / wavelength  # spherical wave phase convention: (1/r) * exp(+1j * k * r)"""

# --- Multi-paradigm / island archives --------------------------------------
# Each distinct algorithm family is an "island". Values: (method summary,
# cross-domain mathematical analogy to inject into the planner). Keys are the
# family ids that classify() emits and that report.py tallies per island.
ISLANDS = {
    "fmm": (
        "Spatial partitioning: near/far split, octree or tile boxes, aggregate"
        " far points by cluster instead of point-by-point.",
        "Fast Multipole Method (FMM): L1 aggregate far-field multipoles per"
        " box, L2 translate to target box, L3 evaluate near points directly"
        " (O(N log N) instead of O(N*H*W)).",
    ),
    "nufft": (
        "Non-uniform spectral synthesis: scatter point phase ramps into a"
        " frequency grid then one inverse FFT (precompute per-depth grids).",
        "Type-3 nonuniform FFT (NUFFT) / Gaussian kernel density + gridding;"
        " separable quadratic-phase chirp deramp before the FFT (SAR"
        " chirp-scaling / omega-k focusing).",
    ),
    "low-rank": (
        "Kernel factorization: separable / rank-M kernel via SVD so the field"
        " is one batched matmul of (H,N)@(N,W) factors.",
        "Low-rank matrix-multiplication lemma: separable paraxial outer"
        " product exp(ik(x-xi)^2/2z)exp(ik(y-yi)^2/2z); truncate rank-M to fit"
        " 16GB VRAM at N=100,000.",
    ),
    "lut": (
        "Precomputed interpolation: tabulate the point spread function over a"
        "(dx,dy,r) LUT and scatter-add with bilinear weights.",
        "Stationary phase / Polar-Moment Estimator (PME); analytic PSF LUT"
        " replaces the per-point sqrt/exp; moment-corrected binning.",
    ),
    "fresnel-fft": (
        "Band-limited angular-spectrum / Fresnel FFT beam propagation from binned"
        " depth planes.",
        "Synthetic Aperture Radar (SAR) matched filter + chirp-scaling:"
        " multiply by transfer function H(fx,fy)=exp(i 2 pi z sqrt(1/lam^2-"
        "fx^2-fy^2)) in the FFT domain (angular spectrum).",
    ),
}


def classify(text: str) -> str:
  t = (text or "").lower()
  m = re.match(r"\s*(?:approach:\s*)?\[([a-z0-9][a-z0-9-]*)\]", t)
  if m and m.group(1) in ISLANDS:
    return m.group(1)
  kw = {
      "fmm": ("fmm", "fast multipole", "near/far", "near-far", "far-field",
              "octree", "tile-partition", "tile partition", "spatial partition",
              "cluster"),
      "nufft": ("nufft", "nonuniform", "non-uniform", "nfft", "type-3",
                "type 3", "gridding", "deramp", "chirp-scaling", "chirp scaling"),
      "low-rank": ("low-rank", "low rank", "rank-1", "rank-m", "separable",
                   "outer product", "svd", "matmul", "matrix multiplication",
                   "factoriz"),
      "lut": ("lut", "lookup table", "interpolat", "stationary phase", "moment",
              "pme", "precomput", "point spread"),
      "fresnel-fft": ("fresnel", "angular spectrum", "beam propagation", "fft",
                      "transfer function", "matched filter", "sar", "paraxial"),
  }
  for fam, words in kw.items():
    if any(w in t for w in words):
      return fam
  return "other"


FAULT_TOKENS = ("PHASE-SIGN", "PHASE wrong", "SCALING", "ALIASING", "FATAL")

# Fault -> actionable recipe fed back into planner/coder prompts. Attributing
# the failure (phase vs r^-1 scaling vs aliasing vs speed) prevents the
# history's recurring pattern of re-attempting the same family with the same
# conjugated-phase / under-banded bug.
FIX_HINTS = {
    "PHASE-SIGN": "conjugated phase: use exp(+ikr)/r per COORD_SPEC (a"
                  " signFlip score near 0.9 proves the kernel was exp(-ikr))",
    "PHASE wrong": "carry the per-point pre-phase exp(-ik(x_i^2+y_i^2)/2z_i)"
                   " and bin-center cross terms; unit-check phase vs"
                   " prepare._exact_field on ~8 points before scaling to N",
    "SCALING": "keep the 1/z_i (paraxial) amplitude factor with per-bin weight"
               " exp(ikz_b)/z_b; ampOnly~0.93 with bad phase means only the"
               " phase model is wrong, do not touch amplitudes",
    "ALIASING": "kernel/transfer function under-samples the 6.4um grid:"
                " band-limit H(fx,fy) to the optical passband and/or"
                " supersample-then-crop; do not widen the LUT stencil",
    "FATAL": "total-energy ratio diverged -> check bin weights and FFT"
             " normalization (fft2/ifft2 scale, fftshift/ifftshift ordering)",
    "slow": "accuracy already >= 0.92 here: change ONLY constants/complexity"
            " (batch the bin/loop dimension, kill per-tile python loops);"
            " do not redesign the math",
}


def _family_stats(history: list[str]) -> dict:
  st = {k: {"n": 0, "best": 0.0, "faults": set(), "slow": False}
        for k in list(ISLANDS) + ["other"]}
  for line in history:
    s = st.setdefault(classify(line), {"n": 0, "best": 0.0, "faults": set(),
                                       "slow": False})
    s["n"] += 1
    for m in re.finditer(r"sim[:=]([-\d.]+)", line):
      try:
        s["best"] = max(s["best"], float(m.group(1)))
      except ValueError:
        pass
    for tok in FAULT_TOKENS:
      if tok in line:
        s["faults"].add(tok)
    m = re.search(r"DROP \(\d+(?:\.\d+)?ms, sim:([\d.]+)\)", line)
    if m and float(m.group(1)) >= 0.92:
      s["slow"] = True
  return st


def _island_tally(history: list[str]) -> dict:
  return {k: v["n"] for k, v in _family_stats(history).items()}


def _target_island(history: list[str], step: int) -> str:
  st = _family_stats(history)
  champ = next(
      (classify(l) for l in reversed(history) if l.startswith("KEEP")), None
  )
  # Anti mode-collapse: never force the champion's own family (the history's
  # repeated paraxial variants all came from re-entering the winning island).
  cand = [k for k in ISLANDS if k != champ] or list(ISLANDS)

  def score(k):
    s = st[k]
    # slow-but-accurate islands are the most promising (math validated, only
    # constants wrong), then best-similarity seen, then fewest attempts.
    return (1 if s["slow"] else 0, min(max(s["best"], 0.0), 1.0), -s["n"])

  ranked = sorted(cand, key=score, reverse=True)
  best = score(ranked[0])
  # near-ties (within 0.05 best-sim, same slow-flag tier) rotate across steps
  # so two promising islands (e.g. fmm @sim1.0-slow and lut @sim0.99-slow)
  # alternate instead of one hogging every step.
  top = [k for k in ranked
         if score(k)[0] == best[0] and best[1] - score(k)[1] <= 0.05]
  return top[step % len(top)]


def _compact_fb(fb: str) -> str:
  # The 90-char DROP field previously truncated the phase/amplitude diagnosis
  # ("...| accur"), so fault attribution never reached the planner or report.
  if "accuracy fault:" in fb:
    m = re.search(r"sim=([-\d.]+).*?signFlip=([-\d.]+)", fb)
    head = f"sim={m.group(1)}" if m else "low-acc"
    if m and float(m.group(2)) > 0.8:
      head += " PHASE-SIGN"
    fault = fb.partition("accuracy fault:")[2].strip()
    return f"{head} | FAULT: {fault[:72]}"
  return fb[:90]


def _max_idea_sim(idea: str, ideas: list[str]) -> float:
  a = (idea or "").lower()
  best = 0.0
  for p in ideas[-8:]:
    best = max(best, SequenceMatcher(None, a, (p or "").lower()).ratio())
  return best


def _error_memo(history: list[str]) -> str:
  # Cross-step implementation-bug memo: the history repeated the identical
  # `IndexError: index 3 ... size 3` (object_data has ONLY columns x,y,z) in
  # two different steps because errors were only seen within one step.
  sigs: dict[str, int] = {}
  for line in history:
    m = re.search(
        r"DROP \(((?:Index|Runtime|Type|Value|Attribute)Error:[^)]{0,80})", line
    )
    if m:
      s = m.group(1)[:60]
      sigs[s] = sigs.get(s, 0) + 1
  rep = [s for s, c in sigs.items() if c >= 2]
  return max(rep, key=lambda s: sigs[s]) if rep else ""


# Two-stage phase / amplitude / sampling diagnostic, run only when the dry-run
# accuracy assertion fails. Attributing the fault (phase vs r^-1 amplitude
# scaling vs aliasing vs sign convention) sharpens the coder/planner feedback.
# Emits tokens PHASE-SIGN and FATAL total for report tracking.
DIAG_SRC = '''
import torch, prepare as P, _cand
if torch.cuda.is_available():
    torch.cuda.empty_cache()
pts = P.OBJECT_DATA[:8]  # tiny probe: fault attribution is O(N*H*W); keep
                        # it alive even when the LLM server holds VRAM
W, H, pw, wl = P.WIDTH, P.HEIGHT, P.PITCH, P.WAVELENGTH
ref = P._exact_field(pts, W, H, pw, wl)
c = _cand.function(pts, W, H, pw, wl)
rc = lambda u: P._reconstruct_amp(u, P.DISTANCE)
sim = P._sim
full = sim(rc(c), rc(ref))
ac, ar = torch.abs(c), torch.abs(ref)
pc, pr = torch.angle(c), torch.angle(ref)
ph_only  = sim(rc(torch.polar(ar, pc)), rc(ref))   # ref amp + CAND phase
amp_only = sim(rc(torch.polar(ac, pr)), rc(ref))   # CAND amp + ref phase
flip     = sim(rc(torch.polar(ac, -pc)), rc(ref))  # CAND phase sign-negated
sc, sr = float(torch.abs(torch.sum(c))), float(torch.abs(torch.sum(ref)))
ratio = sc / (sr + 1e-9)
faults = []
if flip > full + 0.15 and flip >= 0.85:
    faults.append("PHASE-SIGN flip: use exp(+ikr) convention, not exp(-ikr)"
                  " (kernel was conjugated)")
if ph_only >= 0.85 and ph_only > amp_only + 0.1:
    faults.append("SCALING: amplitude / r^-1 wrong (phase OK) - restore 1/z_i"
                  " weights exp(ikz_b)/z_b")
if amp_only >= 0.85 and amp_only > ph_only + 0.1:
    faults.append("PHASE wrong (amplitude / r^-1 OK) - per-point pre-phase"
                  " exp(-ik(x_i^2+y_i^2)/2z_i) and bin cross-terms are"
                  " missing or mis-signed")
if max(ph_only, amp_only) < 0.85:
    faults.append("ALIASING: sampling - band-limit transfer/LUT to optical"
                  " passband or supersample-then-crop")
if ratio < 0.05 or ratio > 20.0:
    faults.append("FATAL total field energy ratio=%.3g: check bin weights and"
                  " fft2/ifft2 normalization + fftshift order" % ratio)
print("__DIAG__sim=%.3f phOnly=%.3f ampOnly=%.3f signFlip=%.3f E_ratio=%.3g | "
      "accuracy fault: %s" % (full, ph_only, amp_only, flip, ratio,
                              ("; ".join(faults) or "structural / unattributed")))
'''



def unload_model() -> None:
  if KEEP_MODELS_LOADED:
    return
  try:
    httpx.post(f"{STRATA_BASE_URL}/unload", json={}, timeout=15.0).raise_for_status()
  except Exception as e:
    print(f"  [Warning] Unload error: {e}")


def invoke_llm(cfg: dict, prompt: str, unload_after: bool = True) -> str:
  payload = {**cfg, "messages": [{"role": "user", "content": prompt}]}
  try:
    resp = httpx.post(
        f"{STRATA_OPENAI_URL}/chat/completions", json=payload, timeout=300.0
    )
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]

    txt = (msg.get("content") or "").strip()
    txt = re.sub(
        r"<think>.*?</think>|<\|thought\|>.*?<\|/thought\|>",
        "",
        txt,
        flags=re.DOTALL,
    )
    if "<|channel|>final<|message|>" in txt:
      txt = txt.split("<|channel|>final<|message|>")[-1]
    txt = txt.strip()

    if not txt:
      rc = (msg.get("reasoning_content") or "").strip()
      txt = (
          ("Approach:" + rc.split("Approach:")[-1])
          if "Approach:" in rc
          else "\n".join(rc.splitlines()[-2:])
      )
    return txt.strip()
  except httpx.HTTPError as e:
    print(f"  [Warning] LLM request error: {e}")
    return ""
  finally:
    if unload_after:
      unload_model()


class State(TypedDict):
  best_code: str
  best_ms: float
  num_points: int
  idea: str
  code: str
  prev_code: str
  feedback: str
  prev_feedback: str
  retries: int
  history: list[str]
  ideas: list[str]
  step: int
  # Slow-but-accurate archive: history discarded 4 designs at sim>=0.92
  # (4311/2599/3187/1479ms) whose math was validated — only the constant
  # factor was wrong. Keep the code so the next step is a speed-surgery
  # hill-climb on it instead of a from-scratch re-invention.
  alt_code: str
  alt_ms: float
  alt_idea: str
  alt_fam: str
  alt_tries: int
  surgery: bool


def _is_fatal(fb: str) -> bool:
  return (
      fb in ("Empty code output", "Identical to base code", "Missing `def function`")
      or fb.startswith("FATAL")
      or "FATAL total" in fb
  )


def run_cmd(cmd: str, timeout: int = 180) -> tuple[int, str, str]:
  try:
    p = subprocess.run(
        ["python3", "-c", cmd], capture_output=True, text=True, timeout=timeout
    )
    return p.returncode, p.stdout, p.stderr
  except subprocess.TimeoutExpired:
    return 1, "", f"Timeout ({timeout}s)"


def log_history(line: str) -> None:
  os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
  with open(HISTORY_FILE, "a", encoding="utf-8") as f:
    f.write(f"- {line}\n")
  update_report()


def update_report() -> None:
  try:
    subprocess.run(
        ["python3", "report.py"], capture_output=True, timeout=60
    )
  except Exception as e:
    print(f"  [Warning] report update failed: {e}")


def planner(state: State) -> dict:
  step = state["step"] + 1

  # --- Speed-surgery step ---------------------------------------------------
  # A validated-but-slow candidate (sim >= 0.92) exists in the archive:
  # skip the planner LLM and force a constants/complexity-only edit of its
  # exact code (FIX_HINTS["slow"]). This hill-climbs 4311->? ms designs that
  # history previously threw away, and lets the champion's family be tuned
  # without re-introducing paraxial mode collapse (math is frozen).
  alt_code = state.get("alt_code", "")
  if alt_code and state.get("alt_tries", 0) < 2:
    fam = state.get("alt_fam", "other")
    idea = (
        f"Approach: [{fam}] Speed-only surgery on validated candidate"
        f" (prev {state.get('alt_ms', 0)}ms, sim>=0.92) — keep the exact math,"
        " weights and phase model; change ONLY batching, vectorization of"
        " tile/box/bin Python loops, patch/LUT footprint and dtypes to beat"
        f" {round(state['best_ms'] * 0.95, 1)}ms"
    )
    print(f"\n[{step:02d}/{MAX_STEPS}] [{fam}] {idea}")
    return {
        "idea": idea,
        "feedback": "",
        "prev_feedback": "",
        "retries": 0,
        "ideas": state.get("ideas", []) + [idea],
        "step": step,
        "surgery": True,
    }

  hist_win = state["history"][-HISTORY_WINDOW:]
  # Champion KEEP lines and slow-but-accurate DROPs stay visible even after
  # they age out of the sliding window — they encode what already works.
  must = [
      l for l in state["history"]
      if l.startswith("KEEP")
      or re.search(r"DROP \(\d+(?:\.\d+)?ms, sim:(?:0\.9[2-9][0-9]*|1\.0)\)", l)
  ]
  pre = [l for l in must[-4:] if l not in hist_win]
  hist = "\n".join(pre + hist_win) or "None"
  ideas = state.get("ideas", [])
  stats = _family_stats(state["history"])
  target = _target_island(state["history"], step)
  tmethod, tanalogy = ISLANDS[target]

  tally_line = ", ".join(
      f"{k}: n={stats[k]['n']}, bestSim={stats[k]['best']:.2f}"
      + (", SLOW-BUT-ACCURATE" if stats[k]["slow"] else "")
      + (f", faults={sorted(stats[k]['faults'])}" if stats[k]["faults"] else "")
      for k in ISLANDS
  )
  untried = [k for k in ISLANDS if stats[k]["n"] == 0]
  recent = "; ".join(i[:90] for i in ideas[-6:]) or "None"

  tfaults = stats[target]["faults"] | ({"slow"} if stats[target]["slow"] else set())
  fault_block = (
      "\nKNOWN failure modes for family '" + target + "' — the design MUST"
      " neutralize each one up front:"
      + "".join(f"\n  - {t}: {FIX_HINTS[t]}" for t in sorted(tfaults))
      if tfaults else ""
  )

  archive_block = (
      f"\nIsland archive (attempts / best similarity ever seen per family):"
      f" {tally_line}."
      f"\nMANDATORY this step: the Approach MUST belong to family"
      f" '{target}' (most-promising under-explored island, excluding the"
      f" champion's family) and be structurally distinct from every History"
      f" entry and every Recent idea."
      f"\n{target} method hint: {tmethod}"
      f"\n{target} cross-domain analogy: {tanalogy}"
      + fault_block
      + (f"\nStill-unexplored islands to prefer over the current champion's"
         f" family: {', '.join(untried)}." if untried else "")
      +        f"\nRecent ideas to AVOID duplicating: {recent}\n"
       + (f"\nValidated-but-slow archive: family '{state['alt_fam']}' at"
          f" {state['alt_ms']}ms already reaches sim>=0.92 (math correct,"
          " constant factor wrong) — if you propose that family, design for"
          " batched tensor ops with zero Python tile/box/bin loops."
          if state.get("alt_code") else "")
  )

  def build_prompt(extra: str) -> str:
    return (
        f"Current best (N={state['num_points']:,}):"
        f" {state['best_ms']}ms\n```python\n{state['best_code']}\n```\n\nHistory:"
        f"\n{hist}\n{archive_block}{extra}\nProblem:"
        " 3D point-cloud holography up to N = 100,000 points (z ~ 0.3m), grid"
        " (H, W) = (1080, 1920), pitch = 6.4e-6m, wavelength = 532e-9m.\nGoal: >5%"
        " speedup over current best with reconstructed amplitude similarity >="
        " 0.92 across all 3 depth planes (z = 0.297m, 0.300m,"
        " 0.303m).\nConstraints:\n- Exact spherical distance `sqrt` is NOT"
        " required; any mathematical approximation (e.g., paraxial/Fresnel) that"
        " achieves similarity >= 0.92 is valid.\n- Pure PyTorch eager mode on a"
        " dedicated 16GB VRAM GPU (no custom CUDA extensions, no"
        " torch.compile).\n- Scale cleanly up to N = 100,000 points within 16GB"
        " VRAM and reduce complexity below O(N*H*W).\n- Propose an approach"
        " structurally distinct from History.\n\nOutput STRICTLY 2"
        " lines (the Approach name MUST start with the bracketed family id,"
        f" e.g. `[{target}]`):\nApproach: [<family-id>] <short name>\nMethod:"
        " <1 sentence describing the math, tensor shapes, and complexity>"
    )

  def parse(res: str) -> str:
    res = re.sub(r"<think>.*?</think>|```.*?```", "", res, flags=re.DOTALL)
    res = res.replace("**", "")
    lines = [l.strip() for l in res.splitlines() if l.strip()]
    return " ".join(lines[-2:])[:350] if lines else "Fallback: empty planner output"

  # Coderも同じStrataインスタンス上のモデルを使うため、ここではアンロードしない
  idea = parse(invoke_llm(PLANNER_CFG, build_prompt(""), unload_after=False))

  # Idea-diversity gate: if the proposal is a near-duplicate of a recent idea,
  # force ONE re-plan pinned to the under-explored island.
  dup = _max_idea_sim(idea, ideas)
  if dup > 0.78:
    forced = (
        "\nYour previous proposal was a near-duplicate (similarity"
        f" {dup:.0%}). Re-invent: pick a DIFFERENT family from the champion and"
        f" you MUST use '{target}' ({tanalogy})"
        + (f"; sidestep its known faults: {'; '.join(sorted(tfaults))}"
           if tfaults else "")
        + " — do not reuse the paraxial outer-product champion."
    )
    alt = parse(invoke_llm(PLANNER_CFG, build_prompt(forced), unload_after=False))
    if _max_idea_sim(alt, ideas) < dup:
      idea = alt

  # Island-archive integrity: if the model ignored the mandatory family tag,
  # pin it to the target so stats/_target_island never misfile an entry by
  # loose keyword matching (e.g. "No Matmul" counting as the low-rank island).
  if classify(idea) == "other":
    idea = (
        re.sub(r"(?i)^approach:\s*", f"Approach: [{target}] ", idea, count=1)
        if idea.lower().startswith("approach:")
        else f"Approach: [{target}] {idea}"
    )

  # Normalize malformed double tags ("[lut] [lut] ...") into one family tag.
  idea = re.sub(
      r"(?i)^(approach:\s*)(\[[a-z0-9-]+\])(?:\s*\[[a-z0-9-]+\])+",
      r"\1\2",
      idea,
      count=1,
  )

  fam = classify(idea)
  print(f"\n[{step:02d}/{MAX_STEPS}] [{fam}] {idea}")
  return {
      "idea": idea,
      "feedback": "",
      "prev_feedback": "",
      "retries": 0,
      "ideas": ideas + [idea],
      "step": step,
      "surgery": False,
  }


def coder(state: State) -> dict:
  fb = state["feedback"]

  rules = (
    "\nRules:\n- Always start"
    " your code with `import torch`.\n- Write a clean, concise"
    " implementation of the proposed algorithm (avoid verbose comments).\n-"
    " Exact signature: `function(object_data: torch.Tensor, width: int,"
    " height: int, pitch: float, wavelength: float) -> torch.Tensor`.\n-"
    " Return complex `(height, width)` tensor on `object_data.device` (handle"
    " N = 0 up to N = 100,000 within 16GB VRAM).\n- Pure PyTorch only (no"
    " numpy, scipy, or torch.compile).\nOutput ONLY Python code inside"
    " ```python ... ```."
  )

  if state.get("surgery"):
    # Speed-only hill-climb on the archived sim>=0.92 candidate: freeze the
    # math, edit only parallelism/constants. prev_code = alt_code so the
    # reviewer rejects a byte-identical no-op "repair".
    alt = state.get("alt_code", "")
    prompt = (
        "Surgical SPEED-ONLY edit of this VALIDATED working code (its"
        f" accuracy is already >= 0.92):\n```python\n{alt}\n```\nGoal:"
        f"\n{state['idea']}\n" + FIX_HINTS["slow"] + "\nCoordinate & phase"
        f" conventions (unchanged):\n```python\n{COORD_SPEC}\n```\n" + rules
    )
    txt = invoke_llm(CODER_CFG, prompt, unload_after=True)
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL)
    m = re.search(r"```(?:python)?\s*\n(.*?)\s*```", txt, re.DOTALL)
    code = m.group(1).strip() if m else txt.strip()
    return {
        "code": code,
        "prev_code": alt or state["code"],
        "retries": state["retries"] + 1,
    }

  err_ctx = (
      f"\nPrevious attempt:\n```python\n{state['code']}\n```\nError:"
      f" {fb}\nFix the error while strictly implementing the"
      " proposed algorithm.\n"
      if fb
      else ""
  )
  # Feed the two-stage diagnostic's fault attribution (PHASE-SIGN / SCALING /
  # ALIASING / FATAL) directly into the repair, not just the raw assertion.
  fix = (
      "\nAttributed fault — apply this recipe before"
      " rewriting:" + "".join(f"\n  - {FIX_HINTS[t]}" for t in FAULT_TOKENS if t in fb)
      if any(t in fb for t in FAULT_TOKENS)
      else ""
  )
  memo = _error_memo(state["history"])
  trap = (
      f"\nRECURRING bug already seen in history: `{memo}` — object_data has"
      " EXACTLY 3 columns (x, y, z): index 0..2 only. Check every tensor"
      " shape/index (H=1080, W=1920) against the coordinate spec before"
      " indexing." if memo else ""
  )

  prompt = (
      "Implement this algorithm from scratch into"
      f" `function`:\n{state['idea']}\n{err_ctx}{fix}{trap}\nCoordinate & phase"
      f" conventions:\n```python\n{COORD_SPEC}\n```\n\nRules:\n- Always start"
      " your code with `import torch`.\n- Write a clean, concise"
      " implementation of the proposed algorithm (avoid verbose comments).\n-"
      " Exact signature: `function(object_data: torch.Tensor, width: int,"
      " height: int, pitch: float, wavelength: float) -> torch.Tensor`.\n-"
      " Return complex `(height, width)` tensor on `object_data.device` (handle"
      " N = 0 up to N = 100,000 within 16GB VRAM).\n- Pure PyTorch only (no"
      " numpy, scipy, or torch.compile).\nOutput ONLY Python code inside"
      " ```python ... ```."
  )

  txt = invoke_llm(CODER_CFG, prompt, unload_after=True)
  txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL)
  m = re.search(r"```(?:python)?\s*\n(.*?)\s*```", txt, re.DOTALL)
  code = m.group(1).strip() if m else txt.strip()
  return {
      "code": code,
      "prev_code": state["code"] or state.get("prev_code", ""),
      "retries": state["retries"] + 1,
  }


def reviewer(state: State) -> dict:
  code = state["code"]
  prev_fb = state["feedback"]

  if not code.strip():
    print("  [NG] Empty code output")
    return {"feedback": "Empty code output", "prev_feedback": prev_fb}

  if code.strip() == state["best_code"].strip():
    print("  [NG] Identical to base code")
    return {"feedback": "Identical to base code", "prev_feedback": prev_fb}

  # Identical-code retry guard: the coder previously could re-emit the last
  # (failed) candidate verbatim, burning a retry on a byte-identical program.
  if code.strip() and code.strip() == state.get("prev_code", "").strip():
    print("  [NG] Identical to previous attempt")
    return {
        "feedback": "Identical to previous attempt (byte-for-byte rewrite"
                    " rejected — change the failing lines, not just comments)",
        "prev_feedback": prev_fb,
    }

  try:
    ast.parse(code)
  except SyntaxError as e:
    msg = f"SyntaxError line {e.lineno}: {e.msg}"
    print(f"  [NG] {msg}")
    return {"feedback": msg, "prev_feedback": prev_fb}

  if "def function" not in code:
    print("  [NG] Missing `def function`")
    return {"feedback": "Missing `def function`", "prev_feedback": prev_fb}

  with open("_cand.py", "w", encoding="utf-8") as f:
    f.write(code + "\n")
  rc, _, stderr = run_cmd(
      "import prepare, _cand; prepare.dry_run(_cand.function)", timeout=120
  )

  if rc != 0:
    errlines = [l.strip() for l in stderr.splitlines() if l.strip()]
    msg = errlines[-1] if errlines else "Dry-run failed"
    if "Low reconstructed image accuracy" in stderr or "rec_sim" in stderr:
      try:
        drc, dout, _ = run_cmd(DIAG_SRC, timeout=120)
        dline = next(
            (l for l in dout.splitlines() if l.startswith("__DIAG__")), None
        )
        if drc == 0 and dline:
          msg = "Low accuracy — " + dline[len("__DIAG__"):].strip()
      except Exception as e:
        print(f"  [Warning] diagnostic failed: {e}")
    if os.path.exists("_cand.py"):
      os.remove("_cand.py")
    print(f"  [NG] {msg}")
    return {"feedback": msg, "prev_feedback": prev_fb}

  if os.path.exists("_cand.py"):
    os.remove("_cand.py")
  print("  [OK]")
  return {"feedback": "OK", "prev_feedback": prev_fb}


def evaluator(state: State) -> dict:
  fam = classify(state["idea"])
  base = state["idea"].replace("Approach:", "").replace("Method:", "—").strip()
  summary = f"[{fam}] {base}"[:300]

  if state["feedback"] != "OK":
    entry = f"DROP ({_compact_fb(state['feedback'])}) | {summary}"
    print(f"  -> {entry}")
    log_history(entry)
    upd = {"history": state["history"] + [entry]}
    if state.get("surgery"):  # surgery never reached eval: still count it
      upd["alt_tries"] = state.get("alt_tries", 0) + 1
    return upd

  with open("train.py", "w", encoding="utf-8") as f:
    f.write(state["code"] + "\n")

  eval_cmd = (
      "import json, torch, prepare, train; torch.cuda.reset_peak_memory_stats()"
      " if torch.cuda.is_available() else None; r ="
      " prepare.evaluate(train.function); r['peak_mb'] ="
      " round(torch.cuda.max_memory_allocated() / 1e6, 1) if"
      " torch.cuda.is_available() else 0; print('__RES__' + json.dumps(r))"
  )
  rc, out, err = run_cmd(eval_cmd, timeout=180)
  line = next((l for l in out.splitlines() if l.startswith("__RES__")), None)
  res = (
      json.loads(line[7:])
      if (rc == 0 and line)
      else {"valid": False, "error": (err.strip().splitlines() or ["Error"])[-1]}
  )

  if res.get("valid") and res["time_ms"] < state["best_ms"] * 0.95:
    entry = (
        f"KEEP {state['best_ms']}ms -> {res['time_ms']}ms (sim:{res['sim']},"
        f" peak:{res['peak_mb']}MB) | {summary}"
    )
    print(f"  -> {entry}")
    log_history(entry)
    return {
        "best_code": state["code"],
        "best_ms": res["time_ms"],
        "history": state["history"] + [entry],
        "alt_code": "", "alt_ms": 0.0, "alt_idea": "", "alt_fam": "",
        "alt_tries": 0,
    }

  with open("train.py", "w", encoding="utf-8") as f:
    f.write(state["best_code"] + "\n")

  reason = (
      f"{res['time_ms']}ms, sim:{res['sim']}"
      if res.get("valid")
      else res["error"][:100]
  )
  entry = f"DROP ({reason}) | {summary}"
  print(f"  -> {entry}")
  log_history(entry)
  upd = {"history": state["history"] + [entry]}
  if res.get("valid") and res.get("sim", 0) >= 0.92:
    # Accurate-but-slow: archive the CODE (not just the log line) so the next
    # step is a speed-surgery hill-climb instead of a from-scratch design.
    upd.update({
        "alt_code": state["code"], "alt_ms": res["time_ms"],
        "alt_idea": state["idea"], "alt_fam": fam,
    })
    if state.get("surgery"):
        tries = state.get("alt_tries", 0) + 1
        upd["alt_tries"] = tries
        if tries >= 2:
            upd["alt_code"] = ""  # surgery exhausted: back to re-invention
    else:
        upd["alt_tries"] = 0
  return upd


def next_after_review(state: State) -> Literal["coder", "evaluator"]:
  fb = state["feedback"]
  if fb == "OK" or state["retries"] >= 3:
    return "evaluator"
  if _is_fatal(fb):
    # One recipe-guided repair attempt: FATAL now carries fftshift/normalization
    # fix hints instead of an unconditional DROP.
    return "coder" if state["retries"] < 1 else "evaluator"
  # Attributed accuracy fault (from the two-stage diagnostic): the fault
    # recipe is already in the repair prompt, so ONE targeted retry suffices;
    # history burned 3 full coder passes per step re-writing the same broken
    # math. After that, drop the idea and let the planner re-invent.
  if fb.startswith("Low accuracy") or "rec_sim=" in fb:
    return "coder" if state["retries"] < 2 else "evaluator"
  if fb == state["prev_feedback"]:
    return "evaluator"
  return "coder"


g = StateGraph(State)
g.add_node("planner", planner)
g.add_node("coder", coder)
g.add_node("reviewer", reviewer)
g.add_node("evaluator", evaluator)
g.add_edge(START, "planner")
g.add_edge("planner", "coder")
g.add_edge("coder", "reviewer")
g.add_conditional_edges(
    "reviewer", next_after_review, {"coder": "coder", "evaluator": "evaluator"}
)
g.add_conditional_edges(
    "evaluator", lambda s: END if s["step"] >= MAX_STEPS else "planner"
)
app = g.compile()


if __name__ == "__main__":
  t0 = time.perf_counter()
  base_code = open("train.py", encoding="utf-8").read().strip()

  init_cmd = (
      "import json, prepare, train; r = prepare.evaluate(train.function);"
      " r['n'] = int(prepare.OBJECT_DATA.shape[0]); print('__RES__' +"
      " json.dumps(r))"
  )
  _, out, err = run_cmd(init_cmd, timeout=300)
  line = next((l for l in out.splitlines() if l.startswith("__RES__")), None)
  if not line:
    raise RuntimeError(f"Baseline failed:\n{err}")

  init_res = json.loads(line[7:])
  base_ms, num_points = init_res["time_ms"], init_res["n"]
  print(f"Baseline (N={num_points:,}): {base_ms}ms")

  hist = (
      [
          l.strip()[2:]
          for l in open(HISTORY_FILE, encoding="utf-8")
          if l.startswith("- ")
      ]
      if os.path.exists(HISTORY_FILE)
      else []
  )
  final = app.invoke({
      "best_code": base_code,
      "best_ms": base_ms,
      "num_points": num_points,
      "idea": "",
      "code": "",
      "prev_code": "",
      "feedback": "",
      "prev_feedback": "",
      "retries": 0,
      "history": hist,
      "ideas": [],
      "step": 0,
      "alt_code": "", "alt_ms": 0.0, "alt_idea": "", "alt_fam": "",
      "alt_tries": 0, "surgery": False,
  })
  print(f"\nDone! Best: {final['best_ms']}ms ({time.perf_counter() - t0:.1f}s)")