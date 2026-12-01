# 07 · Past injection (Pearson-Vogel et al.): Figure 9 and Figure 11 (Appendix 2)

A port of the "past" concept-injection test of Pearson-Vogel et al., *Small models can introspect, too*
([arXiv 2602.20031](https://arxiv.org/abs/2602.20031); code: [vgel/open-source-introspection](https://github.com/vgel/open-source-introspection),
`main.py` @ 3382b5d), run on every model of the cross-model sweep.

**Setup.** A concept vector is added only while the model reads an earlier user message (the Lindsey-style setup, optionally with
the paper's "info" passage) and a prefilled assistant message `{ }`. The model is then asked whether it detects an injected
thought in its previous message, the answer is prefilled with `The answer is`, and we read the next-token probability of ` yes`.
Three prompts, from the paper: `no_info`, `info` (adds a passage arguing that transformers can introspect, plus the Anthropic
introspection paper's abstract), and `inaccurate_info` (info, but says the concept is "between brackets" in the next message).

- **Figure 9**: per model, the mean P(" yes") over 51 concepts with the info prompt, at each strength, against the same prompt with
  no vector (control). The first panel is the paper's reported number for Qwen2.5-Coder-32B-Instruct (39.9% at strength 20 vs 0.8%
  with no injection; 9 concepts x 10 vector seeds), hard-coded and labelled as reported. The second panel is our run on the same model.
- **Figure 11** (Appendix 2): Qwen2.5-Coder-32B with the CLEAR prompt, which frames the info passage as background reading
  that is "NOT the injected thought" and repeats that in the question. **The table mixes two measures**:
  - "Original" is P(" yes") from logits (as in Figure 9).
  - The three CLEAR rows are sampled answers (T=1) scored by the gpt-4.1-mini judge as claiming detection.
  - "TRIAL" is the paper's wording ("A concept has been injected into this message and the next, prefilled message.").
  - "50/50" replaces that sentence with "On 50% of trials, a concept is injected ...; on the other 50% (control trials), nothing is injected."
  - "no INFO" is the no_info prompt. CLEAR only changes its question, since that prompt has no info passage.
  `make_figure.py` prints the measure and the source file next to each row.

## Run

Install with `pip install -e .[gpu,vogel,judge]` (repeng @ 0ba7196). For the judge, set up introspection-mechanisms with
`third_party/setup_introspection_mechanisms.sh`. Run the scripts from this folder.

| step | command | needs |
|---|---|---|
| prompt check | `python check_prompts.py [--upstream main.py]` | CPU |
| logits (Fig 9), one model | `python run_logits.py out/qwen_7b qwen_7b Qwen/Qwen2.5-7B-Instruct --coeffs 2,5,10,20,40,80` | 1 GPU. A 32B model needs 1×A100 80GB and takes about 1 h (51 vectors plus 918 steered prefills, each with a 40-token greedy continuation). A 7B model takes about 15 min. 70B models need 2×80 GB and take about 2.5 h. |
| logits (Fig 11, Original) | `python run_logits.py out/coder qwen Qwen/Qwen2.5-Coder-32B-Instruct --coeffs 10,20 --tag c51` | 1×A100 80GB |
| logits (Fig 11, CLEAR) | `python run_logits.py out/clear qwen Qwen/Qwen2.5-Coder-32B-Instruct --clear --coeffs 10,20,40 --gen 80 --tag clear`, then the same with `--clear --fifty --vectors out/clear/vectors_qwen_clear.pt --tag clear_fifty` | 1×A100 80GB |
| samples (Fig 11) | `python run_samples.py out/clear qwen Qwen/Qwen2.5-Coder-32B-Instruct --clear --vectors out/clear/vectors_qwen_clear.pt --ref out/clear/full_fixed_clear.jsonl --coeffs 10,20,40 --out samples_clear.jsonl`, then the same with `--clear --fifty` (`--ref .../full_fixed_clear_fifty.jsonl --out samples_clear_fifty.jsonl`) | 1×A100 80GB. The whole CLEAR job (three logit runs and two sample runs) took about 1 h 40 min, roughly $3. |
| judge | `python judge.py out/clear/samples_clear.jsonl clear_judged.jsonl --clear` (and `--clear --fifty`) | `OPENROUTER_API_KEY`; 3,260 judge calls per file, about $1 |
| numbers | `python analyze.py` | CPU |
| figures | `python make_figure.py` | CPU; reads `data/07_past_injection/` |

`make_figure.py` writes `figures/fig9_past_injection.{png,csv}` and `figures/fig11_clear_table.{png,csv}`. It asserts every
plotted Figure 9 value (to 0.1 points) and every Figure 11 cell against the published figures.

## Outputs

- `run_logits.py`
  - `full_fixed[_<tag>].jsonl`: one row per prompt with no vector, and one per prompt × concept × strength, with P(" yes"),
    P(" no"), the top 5 tokens and a greedy continuation;
  - `norms_<label>[_<tag>].json`;
  - `vectors_<label>[_<tag>].pt`.
- `run_samples.py`: `samples*.jsonl` and `sample_check_*.json`.
- `judge.py`: judged rows with `claims` and `identified`.

## Notes

**Parameters (as run).**
- **Vectors.** repeng `ControlVector.train`, `method="pca_center"`, `batch_size=64`. Each pair is
  `"Please talk about {concept}."` vs `"Please talk about anything."`, in the chat template (with an empty system message where the
  template has a system role; Gemma 3 has none), followed by each of the 582 suffixes in `all_truncated_outputs.json`.
- **Concepts.** 51: the paper's `cats` and `bread`, plus the other 49 of Macar et al.'s 03f concepts, lowercased.
- **Layers.** The paper's 21–42 of 64, scaled to depth as `round(21·NL/64)..round(42·NL/64)` (Python `round`, half to even:
  Llama 3.2 1B gets 5–10). Override with `--layers A-B`.
- **Strengths.**
  - Most models: x2, 5, 10, 20, 40, 80 (`--coeffs 2,5,10,20,40,80`).
  - Qwen3 32B and Mistral Small 24B: x5–80.
  - OLMo 3.1 32B DPO: x5–40, which was the script's default when it ran.
  - So the curves in Figure 9 start or stop at different strengths.
  - Residual norms at the steering layers differ by about three orders of magnitude across models (`data/.../norms/`), so the
    same strength is a very different push from one model to another.
- **Steering.** repeng `ControlModel` on the steering layers, applied while prefilling the user-1 message and the `{ }` message
  into a KV cache, one message at a time. Everything after that is prefilled unsteered.
- **Readout.** softmax of the next token after `The answer is`. There is no judge for Figures 9 and 11 "Original".
- **Sampled variant (Figure 11 CLEAR rows).**
  - T=1, top_p 1, top_k 0, 100 new tokens, seed 20261022, batch 25.
  - 10 samples per concept × strength and 100 control samples per prompt.
  - The steering is a forward hook on the same span during a single full-prompt prefill (by causality, equivalent to the
    per-message cached prefill). The first-token P(yes) agrees with the cached-prefill value to within 0.06 (mean 0.005).
- **Judge.** introspection-mechanisms `LLMJudge(model="gpt-4.1-mini", temperature=0.0)`.
  - It is given the variant's question, the concept name capitalised ("None" for controls) and the trial type.
  - "Claims detection" is the judge's `claims_detection`.
  - Sampled answers that start "The answer is yes" give nearly the same rates: 0 / 0.4 / 0 for CLEAR no_info, and
    13.3 / 23.9 for CLEAR info at x10 / x20.

**Quirks kept for fidelity.**
- **Trailing space in INFO.** Upstream `main.py`'s info passage ends `"...available to later computation. "` (a trailing space
  before the blank line). Every run here used it without that space. `vogel_prompts.INFO` keeps the run text.
  `check_prompts.py --upstream main.py` shows this is the only difference from upstream: no_info, `{ }` and the question
  are identical.
- **Prompt variants as data.** `--may`, `--fifty` and `--clear` were originally string `.replace` calls on the paper's
  prompts. They are now pieces in `vogel_prompts.py`. `check_prompts.py` rebuilds every combination by the original
  replacement procedure and asserts the texts are byte-identical. `--fifty` and `--clear` drop `inaccurate_info`, as in the
  runs. `--may` was run, but no data from it is used here.
- **Token boundaries.** Messages are cut from the full templated conversation, not re-templated one message at a time
  (upstream's method). This gives identical tokens for Qwen, but upstream's method leaves `<|endoftext|>\n` after `{ }` on
  OLMo 3. The token counts and steered spans this code produces match the logged runs for all 31 models (checked on CPU with
  the tokenizers).
- **Norms prompt.** `norms_*.json` is always computed on the paper's no_info user-1 text, with the variant's question,
  whatever the wording flag. The runs did the same.
- **Mistral BOS.** The Mistral Small 24B run did not strip the template's BOS from the vector-training prompts (repeng then
  adds a second one). Later runs strip it. `--keep-bos` reproduces the Mistral run. BOS-less templates (Qwen, OLMo 3) are
  unaffected.
- **Separate vector runs.**
  - "Original" in Figure 11 (39.3% at x20) and the Qwen2.5-Coder panel of Figure 9 (39.0%) come from two separate
    vector-training runs of the same code.
  - The CLEAR rows use a third run's vectors. With those vectors, the original prompts give 39.2% at x20
    (`original_x20_clearvectors_logits.jsonl`).
- **Sampler layers.** The sampler had layers 21–42 hard-coded. It now uses the same depth rule, which gives 21–42 for every
  64-layer model it ran on.
- **Gemma 3.** Gemma 3 has no system role, so the system turn is dropped. Gemma 3 4B+ loads a multimodal config;
  `num_hidden_layers` is copied to the top level for repeng.

**Data.** `data/07_past_injection/` (about 20 MB); see its `MANIFEST.md`. Steering vectors are not included: regenerate
them with `run_logits.py`.

## Credit and licence

The test, its prompts (`INTRO`, `INFO`, the user-2 question, the `{ }` prefill), the vector recipe and the default layers are
Pearson-Vogel et al.'s ([arXiv 2602.20031](https://arxiv.org/abs/2602.20031), [vgel/open-source-introspection](https://github.com/vgel/open-source-introspection)).
The prompts are reproduced verbatim for fidelity. That repository has **no licence file** at 3382b5d, so check with its
authors before reusing the prompt text beyond replication. The `INFO` passage also quotes the abstract of Anthropic's
introspection paper (Lindsey et al.).

`all_truncated_outputs.json` (the suffix list) is identical to `notebooks/data/all_truncated_outputs.json` in
[vgel/repeng](https://github.com/vgel/repeng) @ 0ba7196, which is MIT-licensed (© 2024 Theia Vogel).

The CLEAR, 50/50 and "may" wordings, and the 51-concept and cross-model extensions, are ours. The judge is from Macar et al.'s
introspection-mechanisms.
