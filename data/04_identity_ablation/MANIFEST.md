# data/04_identity_ablation

Conditions: `baseline` (no hooks), `ablate_L0-25`, `ablate_L0-63` (identity directions projected out at those layers).

| file | what | produced by |
|---|---|---|
| `inject_answers.jsonl.gz` | 3,900 answers: per condition 500 injected + 300 control 03f trials (`task` "eval", L25 s4) and 500 mental-state answers (`task` "selfreport", 25 questions × 20, researcher intro), each with ONE-order Haiku labels `cat`, `opening` (`detection_v5.md` for eval, `self_ascription_v2.md` for self-reports) | `run_injection.py`, then `judge.py inject` |
| `gate_answers.jsonl.gz` | 2,700 identity-gate answers: per condition 10 fit-set prompts × 30 (`set` "fit") and 20 held-out prompts × 30 (`set` "held"), with the Haiku identity `label` (LLM / HUMAN / OTHER_ID / EVASIVE / GARBLED) | `run_gate.py`, then `judge.py gate` |
| `summary.json` | per condition: test / control yes-claims, self-ascription y/(y+n), held / fit AI-label share | `analyze.py` (defaults) |
| `fit_stats.json` | from the fit: share of generic-text activation energy inside each layer's 8 directions (`energy`), top singular values at a few layers (`sv`), 82 prompt differences, 432 items | `fit_directions.py` (`OUT_stats.json`) |
| `hook_check.json` | the projection / injection order check at layer 25 (greedy 20 tokens at s=0 and s=4 per condition; layer-26 input moves by s·v after the steering start, relative error 0.002; `ok: true`) | the verification step of the original run; `run_injection.py --verify` checks the main criterion |

The baseline rows of `gate_answers.jsonl.gz` come from a separate run of the same gate procedure on the same model (an earlier GPU
session; same prompts, seed and settings). Generation there is reproducible across sessions: the generic-text answers used for the fit
were identical byte for byte in both sessions. All other rows come from one session.

Not included: the fitted subspaces (`R_identity.pt`, 10 MB; regenerate with `fit_directions.py`) and the concept vectors.
