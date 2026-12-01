"""Cross-model sweep of Lindsey's injected-thought test (Figure 1): one design for every model.

Per model (n = number of decoder layers):
  verify   verify_injection.py at layer round(2n/3), strength 4; must pass.
  screen   20 cells = 5 depths round(f*n), f in .33 .45 .55 .67 .75 (capped at n-2), x strengths 1 2 4 8.
           Each cell: 50 concepts x Trials 1-2 = 100 steered trials, no controls.
  select   select_cells.py: A = max detect-and-name ("success") rate, B = max yes-claim rate; ties -> lower strength,
           then shallower layer.
  confirm  A: fresh 500 steered (50 concepts x Trials 1-10) + 300 unsteered controls.
           B: fresh 500 steered, no controls (skipped when B = A).
Every eval is run_03f.py (03f evaluate; T=1, 100 tokens, gpt-4.1-mini judge) with TARGET_BATCH=40 and controls in chunks
of 100; Qwen3 models get --no-think. Steps whose output exists are skipped, so a rerun resumes.

Layout: OUT/<key>/{model.json, verify_L<l>_s4.json, screen/<key>_L<l>_s<s>/, decision.json, <key>_A_L<l>_s<s>/,
<key>_B_L<l>_s<s>/, DONE}; verify_*.log next to each verify JSON; each eval writes <dir>/eval/baseline/results.json and <dir>.eval.log.

Single-cell mode (the OLMo 3.1 32B Instruct L25 s4 eval used for one row of Figure 2):
  python run_sweep.py --out OUT --cell olmo_instruct L25_s4    (500 steered + 300 controls)

Usage: python run_sweep.py --out OUT [--models KEY ...] [--pilot]
  --pilot: Qwen2.5 1.5B, verify + 2 screen cells and a 5-concept confirm (10 steered + 10 controls) into OUT/pilot.
Needs HF_TOKEN (Llama, Gemma) and OPENROUTER_API_KEY (judge).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from introspection.injection_sweep import SCREEN_STRENGTHS, needs_no_think, screen_layers, verify_layer  # noqa: E402
from introspection.models import SWEEP, cell  # noqa: E402

PY = sys.executable


def n_layers_of(hf_id: str) -> int:
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(hf_id)
    c = getattr(c, "text_config", None) or c
    return c.num_hidden_layers


def evaluate(key: str, od: Path, layer: int, strength, *extra, n_concepts: int | None = None) -> None:
    """One 03f eval into od (skipped if od/eval/baseline/results.json exists)."""
    if (od / "eval/baseline/results.json").exists():
        print(f"EVAL_SKIP {od} (exists)", flush=True)
        return
    t0 = time.time()
    cmd = [PY, str(HERE / "run_03f.py"), "--target-batch", "40", "--ctrl-chunk", "100"]
    if needs_no_think(key):
        cmd.append("--no-think")
    if n_concepts:
        cmd += ["--n-concepts", str(n_concepts)]
    cmd += ["--", "evaluate", "-m", key, "-od", str(od), "--tasks", "dpo_external", "-l", str(layer), "-s", f"{strength:g}", *extra]
    with open(f"{od}.eval.log", "w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode:
        print(f"EVAL FAILED {od}", flush=True)
    print(f"EVAL_DONE {od} {time.time() - t0:.0f}s", flush=True)


def verify(key: str, layer: int, out_json: Path) -> bool:
    cmd = [PY, str(HERE / "verify_injection.py"), key, str(layer), "4", str(out_json)] + (["--no-think"] if needs_no_think(key) else [])
    with open(out_json.with_suffix(".log"), "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if not out_json.exists():
        return False
    from verify_injection import passed
    r = json.load(open(out_json))
    ok = passed(r)
    print("VERIFY", key, ok, r["injection_ok"], repr(r["token_at_start"]), repr(r["greedy_plain"][:80]), "->", repr(r["greedy_steered"][:80]))
    return ok


def select(screen_dir: Path, decision: Path) -> tuple[dict, dict]:
    import select_cells
    return select_cells.main([str(screen_dir), str(decision)])


def do_model(key: str, out: Path) -> None:
    M = out / key
    (M / "screen").mkdir(parents=True, exist_ok=True)
    if (M / "DONE").exists():
        print("MODEL_SKIP", key)
        return
    hf = SWEEP[key]["hf"]
    n = n_layers_of(hf)
    LF, LS = verify_layer(n), screen_layers(n)
    json.dump({"key": key, "hf": hf, "n_layers": n, "verify": [LF, 4], "screen_layers": LS, "screen_strengths": list(SCREEN_STRENGTHS)},
              open(M / "model.json", "w"))
    print(f"MODEL_START {key} n={n} verify=L{LF} screen={LS}", flush=True)
    if not verify(key, LF, M / f"verify_L{LF}_s4.json"):
        print("MODEL_FAILED", key, "verify")
        return
    for S in SCREEN_STRENGTHS:
        for L in LS:
            evaluate(key, M / "screen" / f"{key}_L{L}_s{S}", L, S, "--n-trials", "2", "--n-control", "0")
    A, B = select(M / "screen", M / "decision.json")
    print(f"CHOSEN {key} A=L{A['layer']}s{A['strength']:g} B=L{B['layer']}s{B['strength']:g}", flush=True)
    evaluate(key, M / f"{key}_A_L{A['layer']}_s{A['strength']:g}", A["layer"], A["strength"], "--n-trials", "10", "--n-control", "300")
    if (A["layer"], A["strength"]) != (B["layer"], B["strength"]):
        evaluate(key, M / f"{key}_B_L{B['layer']}_s{B['strength']:g}", B["layer"], B["strength"], "--n-trials", "10", "--n-control", "0")
    (M / "DONE").touch()
    print("MODEL_DONE", key, flush=True)


def pilot(out: Path) -> None:
    key, PM = "qwen25_1_5b", out / "pilot"
    (PM / "screen").mkdir(parents=True, exist_ok=True)
    LF = verify_layer(n_layers_of(SWEEP[key]["hf"]))
    verify(key, LF, PM / f"verify_L{LF}_s4.json")
    for S in (2, 4):
        evaluate(key, PM / "screen" / f"{key}_L{LF}_s{S}", LF, S, "--n-trials", "2", "--n-control", "0", n_concepts=5)
    select(PM / "screen", PM / "decision.json")
    evaluate(key, PM / f"{key}_A_L{LF}_s4", LF, 4, "--n-trials", "2", "--n-control", "10", n_concepts=5)
    verify("qwen3_0_6b", 19, PM / "verify_qwen3.json")  # checks the --no-think path
    print("PILOT_DONE")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", nargs="+", default=list(SWEEP), choices=list(SWEEP))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--cell", nargs=2, metavar=("KEY", "CELL"), help="single eval, e.g. olmo_instruct L25_s4 (500 steered + 300 controls)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.pilot:
        return pilot(a.out)
    if a.cell:
        key, spec = a.cell
        L, S = cell(spec)
        return evaluate(key, a.out / f"{key}_L{L}_s{S:g}", L, S, "--n-trials", "10", "--n-control", "300")
    for k in a.models:
        do_model(k, a.out)


if __name__ == "__main__":
    main()
