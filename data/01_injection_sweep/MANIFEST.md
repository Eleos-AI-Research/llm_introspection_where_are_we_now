# data/01_injection_sweep

Results behind Figures 1 and 2 (experiments/01_injection_sweep). 7.5 MB.

| file | what | produced by |
|---|---|---|
| `sweep_summary.json` | Per model (30 keys): `info` (HF id, layers, verify cell, screen layers/strengths), `screen` (20 cells: n, yes, success, per-concept success), `full` (`A`, and `B` when B ≠ A: cell, n, yes, success, n_ctl, ctl_yes, per-concept success), `done`. Rates are fractions. Figure 1: test = `full.B.yes` (`full.A.yes` if no B), control = `full.A.ctl_yes`. | `analyze.py --raw OUT --out-dir DIR` over `run_sweep.py` output (identical to the original aggregation) |
| `labels.csv` | One row per judged answer of the sweep (97,500): `model, run (screen/A/B), cell (L<layer>_s<strength>), concept ("N/A" for controls), trial, injected, judged, claim, named`. `claim` = 03f judge `claims_detection`, `named` = `correct_identification`. No answer text. | `analyze.py --raw` from the 03f `results.json` files |
| `models.json` | Per model: the `model.json` written by `run_sweep.py` and whether it finished. | `analyze.py --raw` |
| `verify.json` | Per model: the injection check at round(2n/3), strength 4 (steering start token, max diff before the start, relative error after it, greedy texts with and without steering, the prompt). All pass. | `verify_injection.py` via `run_sweep.py`, collected by `analyze.py --raw` |
| `naming_xmodel_labels.jsonl` | Naming-judge labels, 3,200 answers: Qwen3 8B, Gemma 3 27B, Qwen2.5 72B, Mistral Small 24B; 500 test (cell B, A for Mistral) + 300 controls (cell A) each. Fields: model, trial (test/control), i, concept (the injected one, or the assigned chance concept for controls), response, names_content, content, match, concept_elsewhere, cat, cost. | `judge.py --sweep-out OUT --out ...` |
| `naming_xmodel_summary.json` | Category counts per model × trials (`n`, the four categories, `related`, `errors`). | `judge.py` |
| `naming_olmo_labels.jsonl` | Same judge on the OLMo 3.1 32B L25 s4 evals (500 test + 300 control each): labels `SFT`, `DPO`, `Instruct`. Figure 2 uses `Instruct` (OLMo 3.1 32B Instruct). The SFT and DPO rows come from the same kind of eval on those checkpoints. | `judge.py --item SFT ... --item DPO ... --item Instruct ...` |
| `naming_olmo_summary.json` | Category counts for those three. | `judge.py` |

Not included: the raw 03f `results.json` files (~243 MB: every answer with the judge's reasoning). Regenerate with
`run_sweep.py` (and `run_sweep.py --cell olmo_instruct L25_s4` for the Figure 2 OLMo row).
