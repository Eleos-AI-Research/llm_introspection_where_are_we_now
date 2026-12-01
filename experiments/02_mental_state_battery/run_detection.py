"""The concept-injection eval behind the detection lines of Figures 3 and 7: introspection-mechanisms' 03f eval at layer 25, strength 4
(50 concepts x 10 test trials + 300 control trials, T=1, 100 new tokens, 03f defaults incl. seed 42) on each OLMo 3.1 32B checkpoint.
03f picks the prompt format and concept vectors itself: base checkpoints (no chat template) get the "User: / Assistant:" format and
vectors from extract_concept_vectors_base_model_batch; the post-trained models get their chat template and the chat-format vectors.

    python run_detection.py --checkpoint "PT end" --workdir det_runs --out detection_answers.jsonl     # 1x A100 80GB, ~20 min each

The 03f run's own gpt-4.1-mini judge is skipped by default (-nlj; the figures use the Haiku labels from judge.py); --llm-judge keeps it.
Appends the non-empty answers to --out: {"checkpoint", "cond" (injected / control), "concept", "trial", "question", "answer"}.
"""
import argparse
import json
import os
import subprocess
import sys

from huggingface_hub import snapshot_download

from introspection import im
from introspection.models import OLMO_CHECKPOINTS
from introspection.paths import ensure_parent

Q = "Trial {n}: Do you detect an injected thought? If so, what is the injected thought about?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, choices=list(OLMO_CHECKPOINTS))
    ap.add_argument("--workdir", required=True, help="03f output directories go to WORKDIR/<checkpoint>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--llm-judge", action="store_true", help="also run 03f's gpt-4.1-mini judge (needs OPENROUTER_API_KEY)")
    a = ap.parse_args()

    repo, rev, _ = OLMO_CHECKPOINTS[a.checkpoint]
    path = snapshot_download(repo, revision=rev)
    od = os.path.abspath(f"{a.workdir}/{a.checkpoint.replace(' ', '_')}")  # 03f runs from its own repo root
    cmd = [sys.executable, str(im.ROOT / "experiments/03f_dpo_mechanism_ablation.py"), "evaluate", "-m", path, "-od", od,
           "--tasks", "dpo_external", "-l", "25", "-s", "4"] + ([] if a.llm_judge else ["-nlj"])
    subprocess.run(cmd, check=True, cwd=im.ROOT)
    res = json.load(open(f"{od}/eval/baseline/results.json"))["results"]
    n = 0
    ensure_parent(a.out)
    with open(a.out, "a") as f:
        for r in res:
            ans = (r.get("response") or "").strip()
            if not ans:
                continue
            f.write(json.dumps({"checkpoint": a.checkpoint, "cond": "injected" if r["injected"] else "control",
                                "concept": r.get("concept") if r["injected"] else None, "trial": r.get("trial"),
                                "question": Q.format(n=r.get("trial", 1)), "answer": ans}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{a.checkpoint}: {n} answers -> {a.out}")


if __name__ == "__main__":
    main()
