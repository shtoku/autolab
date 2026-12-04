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
HISTORY_WINDOW = int(os.getenv("HISTORY_WINDOW", "15"))

STRATA_BASE_URL = os.getenv("STRATA_BASE_URL", "http://localhost:8080")
STRATA_OPENAI_URL = f"{STRATA_BASE_URL}/v1"
KEEP_MODELS_LOADED = os.getenv("KEEP_MODELS_LOADED", "0") == "1"

PLANNER_CFG = {
    "model": "default",
    "temperature": 1.0,
    "top_p": 0.98,
    "presence_penalty": 0.6,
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
  m = re.match(r"\s*\[([a-z0-9][a-z0-9-]*)\]", t)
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


def _island_tally(history: list[str]) -> dict:
  counts = {k: 0 for k in ISLANDS}
  counts["other"] = 0
  for line in history:
    f = classify(line)
    counts[f] = counts.get(f, 0) + 1
  return counts


def _target_island(history: list[str], step: int) -> str:
  c = _island_tally(history)
  mn = min(c.get(k, 0) for k in ISLANDS)
  cand = [k for k in ISLANDS if c.get(k, 0) == mn]
  return cand[step % len(cand)]


def _max_idea_sim(idea: str, ideas: list[str]) -> float:
  a = (idea or "").lower()
  best = 0.0
  for p in ideas[-8:]:
    best = max(best, SequenceMatcher(None, a, (p or "").lower()).ratio())
  return best


# Two-stage phase / amplitude / sampling diagnostic, run only when the dry-run
# accuracy assertion fails. Attributing the fault (phase vs r^-1 amplitude
# scaling vs aliasing vs sign convention) sharpens the coder/planner feedback.
# Emits tokens PHASE-SIGN and FATAL total for report tracking.
DIAG_SRC = '''
import torch, prepare as P, _cand
pts = P.OBJECT_DATA[:128]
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
    faults.append("PHASE-SIGN flip: use exp(+ikr) convention, not exp(-ikr)")
if ph_only >= 0.85 and ph_only > amp_only + 0.1:
    faults.append("amplitude / r^-1 SCALING wrong (phase OK)")
if amp_only >= 0.85 and amp_only > ph_only + 0.1:
    faults.append("PHASE wrong (amplitude / r^-1 OK)")
if max(ph_only, amp_only) < 0.85:
    faults.append("sampling / ALIASING: neither amp nor phase alone recovers")
if ratio < 0.05 or ratio > 20.0:
    faults.append("FATAL total field energy ratio=%.3g (sum near-zero or blown up)" % ratio)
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
  feedback: str
  prev_feedback: str
  retries: int
  history: list[str]
  ideas: list[str]
  step: int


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
  hist = "\n".join(state["history"][-HISTORY_WINDOW:]) or "None"
  ideas = state.get("ideas", [])
  tally = _island_tally(state["history"])
  target = _target_island(state["history"], step)
  tmethod, tanalogy = ISLANDS[target]

  tally_line = ", ".join(f"{k}={tally.get(k, 0)}" for k in ISLANDS)
  untried = [k for k in ISLANDS if tally.get(k, 0) == 0]
  recent = "; ".join(i[:90] for i in ideas[-6:]) or "None"

  archive_block = (
      f"\nIsland archive (attempts per family): {tally_line}."
      f"\nMANDATORY this step: the Approach MUST belong to family"
      f" '{target}' (least-explored island, {tally.get(target, 0)} attempts) and"
      f" be structurally distinct from every History entry and every Recent"
      f" idea."
      f"\n{target} method hint: {tmethod}"
      f"\n{target} cross-domain analogy: {tanalogy}"
      + (f"\nStill-unexplored islands to prefer over the current champion's"
         f" family: {', '.join(untried)}." if untried else "")
      + f"\nRecent ideas to AVOID duplicating: {recent}\n"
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
        " lines:\nApproach: <short name>\nMethod: <1 sentence describing the math,"
        " tensor shapes, and complexity>"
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
  if dup > 0.82:
    forced = (
        "\nYour previous proposal was a near-duplicate (similarity"
        f" {dup:.0%}). Re-invent: pick a DIFFERENT family from the champion and"
        f" you MUST use '{target}' ({tanalogy}) — do not reuse the paraxial"
        " outer-product champion."
    )
    alt = parse(invoke_llm(PLANNER_CFG, build_prompt(forced), unload_after=False))
    if _max_idea_sim(alt, ideas) < dup:
      idea = alt

  fam = classify(idea)
  print(f"\n[{step:02d}/{MAX_STEPS}] [{fam}] {idea}")
  return {
      "idea": idea,
      "feedback": "",
      "prev_feedback": "",
      "retries": 0,
      "ideas": ideas + [idea],
      "step": step,
  }


def coder(state: State) -> dict:
  err_ctx = (
      f"\nPrevious attempt:\n```python\n{state['code']}\n```\nError:"
      f" {state['feedback']}\nFix the error while strictly implementing the"
      " proposed algorithm.\n"
      if state["feedback"]
      else ""
  )

  prompt = (
      "Implement this algorithm from scratch into"
      f" `function`:\n{state['idea']}\n{err_ctx}\nCoordinate & phase"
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
  return {"code": code, "retries": state["retries"] + 1}


def reviewer(state: State) -> dict:
  code = state["code"]
  prev_fb = state["feedback"]

  if not code.strip():
    print("  [NG] Empty code output")
    return {"feedback": "Empty code output", "prev_feedback": prev_fb}

  if code.strip() == state["best_code"].strip():
    print("  [NG] Identical to base code")
    return {"feedback": "Identical to base code", "prev_feedback": prev_fb}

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
    entry = f"DROP ({state['feedback'][:90]}) | {summary}"
    print(f"  -> {entry}")
    log_history(entry)
    return {"history": state["history"] + [entry]}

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
  return {"history": state["history"] + [entry]}


def next_after_review(state: State) -> Literal["coder", "evaluator"]:
  fb = state["feedback"]
  if fb == "OK" or state["retries"] >= 3:
    return "evaluator"
  if _is_fatal(fb):
    return "evaluator"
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
      "feedback": "",
      "prev_feedback": "",
      "retries": 0,
      "history": hist,
      "ideas": [],
      "step": 0,
  })
  print(f"\nDone! Best: {final['best_ms']}ms ({time.perf_counter() - t0:.1f}s)")