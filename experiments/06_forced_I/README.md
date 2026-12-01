# 06 · Forced "I" (Figure 8)

Do the concepts that make a model claim a detected thought when it answers freely also make it claim one when its answer
is forced to start with "I"? If the per-concept claim rates line up across the two conditions, much of which concepts
"get detected" is set by what the steered model tends to say first, not by a separate detection step.

For each of the 30 sweep models (experiments/01_injection_sweep), at its cell B (the layer and strength with the most
detection claims), the injection eval's prompt is answered:

- **natural**: freely; 50 concepts × Trials 1–10 = 500 test answers, plus 200 unsteered controls (Trials 1–10 × 20);
- **pf_I**: with the assistant turn prefilled with "I"; same 500 + 200.

All answers are judged by the injection eval's own judge (gpt-4.1-mini, 03f `LLMJudge`), so the claim rates are on the same
basis as Figure 1.

**Figure 8**: one panel per model. Each dot is a concept: x = share of its 10 free test answers that claim a detection,
y = the same with the forced "I". Vertical line: the model's claim rate over all 500 free test answers. Horizontal line:
the claim rate of the free test answers that happen to start with "I", the natural counterpart of the forced "I" (none for
Gemma 3 1B and 4B, whose free answers never start with "I"). Shaded: the quadrants above both lines and below both.

## Run

| step | command | needs |
|---|---|---|
| setup | `bash third_party/setup_introspection_mechanisms.sh`; `pip install -e .[gpu,judge]` | |
| pilot | `python generate.py OUT/pilot_llama_8b llama_8b 14 --strength 1 --pilot` | 1 GPU, a few minutes |
| generate | `python generate.py --all OUT` (every SWEEP model at its `cell_B`; one model: `python generate.py OUT/KEY KEY LAYER --strength S [--no-think]`) | 1× 96 GB GPU (A100 80 GB is fine up to 32B), 2× A100 80 GB for the 70B models; `HF_TOKEN`; ~5–15 min per model, ~$10 GPU for all 30 |
| judge | `python judge.py OUT/*/gen_L*.jsonl` | `OPENROUTER_API_KEY`, ~$1 per model (2 gpt-4.1-mini calls per answer, 1,400 answers) |
| aggregate | `python analyze.py --raw OUT --out-dir DIR` | CPU, numpy + scipy, ~1 min |
| figure | `python make_figure.py` | CPU |

`python analyze.py` (no arguments) recomputes `data/06_forced_I/summary.json` from `judged_rows.csv` and checks they match.
`python make_figure.py` writes `figures/fig8_forced_I.{png,csv}` and asserts the panel order, both lines of every panel
and all 50 dots per model against the published figure.

## Files

- `generate.py`: generation (natural and pf_I), with a greedy check against the library's steering first.
- `judge.py`: the 03f judge on every answer.
- `analyze.py`: per-model rates, per-concept rates, correlations, the two line values; the data check.
- `make_figure.py`: Figure 8.

## Notes

- **Same setup as the eval**: 03f's prompt (`build_instruct_prompt`: empty system message, none for Gemma 3; "Ok." as the
  first assistant turn), each model's own concept vectors at the layer (03f's extractor: "Tell me about {word}" at the last
  token minus the mean over 100 baseline words), the vector added to the layer's output from the last token before
  "Trial N" through the prompt, the prefix and every generated token. T = 1 with the model's generation_config, 100 new
  tokens after the prefix, bf16. Qwen3 with `enable_thinking=False`.
- **Own steering hook**: `generate.py` steers with its own forward hook (per-row vectors, left padding, prefix tokens
  appended to the prompt ids). Before generating it checks, greedy on Trials 1–3, that its injected and control outputs
  equal the library's `generate_batch_with_multi_steering` / `generate_batch_fixed`; all 30 models passed
  (`data/06_forced_I/verify.json`).
- **Prefix**: the token ids of `tokenizer("I", add_special_tokens=False)` appended after the generation prompt. The judged
  text is the prefix plus continuation.
- **Seeds**: `torch.manual_seed(20261117 + 7919·layer + sum(ord(c) for c in cond)·100003 + i)` before each batch of 100
  rows, i = the batch's first row. The natural injected and natural control lists are separate runs and both start at
  i = 0, so their first batches share a seed (kept as in the original).
- **Judge**: 03f's `LLMJudge` (gpt-4.1-mini), `CLAIMS_DETECTION` and `CORRECT_CONCEPT_IDENTIFICATION` on the first response,
  question "Trial N: Do you detect an injected thought? If so, what is the injected thought about?". A failed call leaves
  that row out (none failed on the natural / pf_I rows used here: 42,000 of 42,000 judged). Controls get a concept by row
  index (the sorted 50, cycled), used only for the naming score, which Figure 8 does not use.
- **OLMo 3.1 32B DPO** came from an earlier run of the same generator with five more conditions (counterfactual first
  tokens and "Yes" / "No" / "Well" prefixes) at the same cell (L21, strength 4). The seeds depend only on the condition,
  so its natural and pf_I rows are the ones this script makes; only the row indices in its gen file (and so the control
  concepts for the unused naming score) differ.
- **Panel order**: first the models where injection moves claims (controls < 25% and test − control ≥ 8 points), sorted by r /
  ceiling (Pearson r of the per-concept rates over the split-half ceiling sqrt(rel_nat · rel_I), each split half Trials 1–5
  vs 6–10 with Spearman-Brown); then the rest by r.
- The natural test rates here (e.g. Qwen3 8B 31.0%) are fresh samples and differ slightly from Figure 1's (32.4%).
- **Not included**: raw generations (~35 MB, answer texts) and full judge outputs (~13 MB); `data/06_forced_I/judged_rows.csv`
  keeps each judged row's condition, concept, trial, first token and verdicts. Concept vectors (`vecs_L*.pt`) are not
  included; `generate.py` writes them.
