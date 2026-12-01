# data/06_forced_I

Results behind Figure 8 (experiments/06_forced_I). 1.7 MB.

| file | what | produced by |
|---|---|---|
| `judged_rows.csv` | One row per judged natural / pf_I answer, 30 models × 1,400 = 42,000: `model, i (row in the gen file), cond (natural/pf_I), concept (empty for controls), trial, injected, first_token, claim, named`. `claim` / `named` = 03f judge `claims_detection` / `correct_identification`. No answer text. | `analyze.py --raw OUT --out-dir DIR` over `generate.py` + `judge.py` output |
| `summary.json` | Per model: `cell`, `nat_test`, `nat_ctl`, `I_test`, `I_ctl` (claim %), `r`, `perm_p`, `rho`, `rel_nat`, `rel_I`, `ceiling`, `trial_2x2`, `per_concept` ({concept: [natural, forced-I] claim rate over 10 trials}), `free_I` (claim % of natural test answers whose first token is "I"; null if none). Figure 8: dots = `per_concept`, vertical line = `nat_test`, horizontal line = `free_I`. | `analyze.py` (all fields except `free_I` are identical to the original aggregation; `free_I` was computed in the original figure script and is stored here) |
| `report.txt` | The same per model as a table. | `analyze.py` |
| `verify.json` | Per model: the greedy check of `generate.py`'s steering against the library (Trials 1–3, first concept; injected and control texts from both). All pass. | `generate.py` (`verify_L<layer>.json`) |

Not included: raw generations `gen_L*.jsonl` (~35 MB) and judge outputs `gen_L*.judged.jsonl` (~13 MB, with the first 300
characters of each judged answer), and concept vectors. Regenerate with `generate.py --all` and `judge.py`.
