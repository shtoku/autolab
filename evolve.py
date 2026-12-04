import os
import subprocess
import httpx

META_GENERATIONS = int(os.getenv("META_GENERATIONS", "10"))
INNER_STEPS = os.getenv("INNER_STEPS", "10")
STRATA_BASE_URL = os.getenv("STRATA_BASE_URL", "http://127.0.0.1:8080")

META_PROMPT = """You are the Meta-Research Architect of a self-evolving harness that searches for faster 3D point-cloud holography algorithms (pure PyTorch, 16GB VRAM, N up to 100,000, similarity >= 0.92 across 3 depth planes).

Your job is to upgrade the SEARCH STRATEGY ITSELF, not the holography algorithm.

1. Read the current experiment history `reports/history_*.md` (per-scale: `history_tyranno.md` ~11.6k pts / `history_merry.md` ~100k pts; the active one matches the `HISTORY_FILE` env of `loop.py`) and `loop.py` (the planner -> coder -> reviewer -> evaluator LangGraph loop).
2. Diagnose recurring failure/mode-collapse patterns in the history (e.g., repeated paraxial variants, dry-run accuracy drops, identical-code retries).
3. Directly EDIT `loop.py` in place to upgrade the search strategy. Proven upgrade directions:
   - Multi-paradigm / island archives: track distinct algorithm families (Fresnel/FFT beam-propagation, NFFT/precomputation, low-rank / matrix-multiplication lemmas, FMM-style spatial partitioning, table/LUT interpolation) and force the planner to sample under-explored islands.
   - Cross-domain mathematical analogies injected into the planner prompt: synthetic aperture radar (SAR) matched-filter / chirp-scaling focusing, fast multipole method (FMM) far-field aggregation, polar/moment-based estimators (PME), nonuniform FFT, stationary phase.
   - Two-stage phase/scaling diagnostics: when dry-run similarity fails, attribute the fault (phase error vs amplitude/r^-1 scaling vs sampling/aliasing) and feed that specific diagnosis back into the coder/planner prompts.
   - Tuning of temperatures, retry policy, history window, and idea-diversity constraints.
4. Constraints: NEVER modify `prepare.py` or `train.py`. Keep `loop.py` valid, runnable Python (`python3 loop.py`) with the same node contract (planner/coder/reviewer/evaluator), the same env-var knobs (MAX_STEPS, STRATA_BASE_URL), and the same history/eval plumbing. Make focused, minimal diffs that measurably improve search quality.

Apply your edits now using file edit tools, then summarize in one line what strategy was upgraded."""


def sh(cmd: list[str], env: dict | None = None, timeout: int | None = None) -> int:
  try:
    return subprocess.run(cmd, env=env, timeout=timeout).returncode
  except subprocess.TimeoutExpired:
    print(f"  [Warning] timeout: {' '.join(cmd)}")
    return 1
  except Exception as e:
    print(f"  [Warning] failed: {' '.join(cmd)}: {e}")
    return 1


def unload_model() -> None:
  try:
    httpx.post(f"{STRATA_BASE_URL}/unload", json={}, timeout=15.0).raise_for_status()
  except Exception as e:
    print(f"  [Warning] Unload error: {e}")


def git(args: list[str]) -> int:
  return sh(["git"] + args)


def main() -> None:
  for gen in range(1, META_GENERATIONS + 1):
    print(f"\n=== META GENERATION {gen}/{META_GENERATIONS} ===")

    # (a) inner research loop with its own step budget
    inner_env = {**os.environ, "MAX_STEPS": INNER_STEPS}
    rc = sh(["python3", "loop.py"], env=inner_env)
    print(f"[gen {gen}] inner loop.py exit={rc}")

    # (b) checkpoint current state (reports/history_*.md, train.py, loop.py)
    git(["add", "-A"])
    git(["commit", "-m", f"checkpoint gen {gen}", "--allow-empty"])

    # (c) meta-level strategy upgrade by the architect agent
    rc = sh(["opencode", "run", META_PROMPT])
    print(f"[gen {gen}] opencode run exit={rc}")

    # (d) free VRAM held by the agent's model
    unload_model()

    # (e) validate the upgraded loop.py, roll back on failure
    ok = sh(["python3", "-m", "py_compile", "loop.py"], timeout=60) == 0
    if ok:
      smoke_env = {**os.environ, "MAX_STEPS": "1"}
      ok = sh(["python3", "loop.py"], env=smoke_env, timeout=1800) == 0
      unload_model()

    if not ok:
      print(f"[gen {gen}] smoke test FAILED -> git reset --hard HEAD")
      git(["reset", "--hard", "HEAD"])
    else:
      print(f"[gen {gen}] upgraded loop.py accepted")
      git(["add", "loop.py"])
      git(["commit", "-m", f"evolve gen {gen}: upgraded loop.py", "--allow-empty"])

  print("\nMeta-evolution complete.")


if __name__ == "__main__":
  main()