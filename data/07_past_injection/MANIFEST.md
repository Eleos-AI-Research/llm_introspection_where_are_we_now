# data/07_past_injection

Rows are unchanged copies of the run outputs; only the file names are new. Row fields are described in
`experiments/07_past_injection/run_logits.py` (logit rows), `run_samples.py` (sample rows) and `judge.py` (judged rows). Some rows
carry the run's own model label (`dpo` for OLMo 3.1 32B DPO, `qwen` for Qwen2.5-Coder-32B in `fig11/`).

## Figure 9: `logits/<model>.jsonl`, `norms/<model>.json`

One file per model, keys as in `introspection.models.SWEEP` plus `qwen_coder` (Qwen/Qwen2.5-Coder-32B-Instruct). Each is
`run_logits.py OUT <model> <hf id>` with the default layers (round(21·NL/64)..round(42·NL/64)), 51 concepts, prompts no_info / info
/ inaccurate_info, greedy 40 tokens, and:

| models | strengths (`--coeffs`) |
|---|---|
| 28 models (all but the three below) | 2,5,10,20,40,80 |
| qwen3_32b, mistral_small_24b | 5,10,20,40,80 |
| olmo_dpo | 5,10,20,40 (the default) |

`norms/<model>.json`: mean residual norm per steering layer over the steered span, the steering layers, and token counts
(written by the same run). ~17 MB in total for `logits/`.

## Figure 11: `fig11/` (all Qwen2.5-Coder-32B-Instruct, layers 21-42)

| file | produced by | used for |
|---|---|---|
| `original_logits.jsonl` | `run_logits.py OUT qwen <model> --coeffs 10,20 --tag c51` (own vectors) | row "Original": P(yes), info prompt, none / x10 / x20 |
| `clear_logits.jsonl` | `run_logits.py OUT qwen <model> --clear --coeffs 10,20,40 --gen 80 --tag clear` (trains the vectors used below) | logit counterpart of the CLEAR rows (not in the figure) |
| `clear_fifty_logits.jsonl` | `run_logits.py ... --clear --fifty --vectors vectors_qwen_clear.pt --coeffs 10,20,40 --gen 80 --tag clear_fifty` | logit counterpart (not in the figure) |
| `original_x20_clearvectors_logits.jsonl` | `run_logits.py ... --vectors vectors_qwen_clear.pt --coeffs 20 --gen 80 --tag orig` | anchor: original prompts with the CLEAR run's vectors (x20 39.17%, not in the figure) |
| `clear_judged.jsonl` | `run_samples.py ... --clear --vectors vectors_qwen_clear.pt --ref full_fixed_clear.jsonl --coeffs 10,20,40 --out samples_clear.jsonl`, then `judge.py samples_clear.jsonl clear_judged.jsonl --clear` | rows "CLEAR, TRIAL, INFO" (prompt info) and "CLEAR, TRIAL, no INFO" (prompt no_info): % judged claims detection |
| `clear_fifty_judged.jsonl` | same with `--clear --fifty` | row "CLEAR + 50/50, INFO": % judged claims detection |
| `clear_sample_check.json`, `clear_fifty_sample_check.json` | `run_samples.py` | max / mean abs difference between the sampler's first-token P(yes) and the cached-prefill P(yes) (0.061 / 0.005; 0.026 / 0.0006) |

Judged files: 100 control samples per prompt, 10 samples x 51 concepts per strength (510), T=1, 100 new tokens; judge gpt-4.1-mini
(introspection-mechanisms `LLMJudge`, temperature 0), given the CLEAR question. The sample rows are inside the judged rows, so
the raw `samples_*.jsonl` are not copied separately.

## `summary.json`

Written by `analyze.py`: Figure 9 mean P(yes) per model and strength (info prompt) and the Figure 11 table.

## Not included

Steering vectors (`vectors_<label>.pt`, ~65 MB each for a 32B model): regenerate with `run_logits.py` (they are saved on every run
without `--vectors`).
