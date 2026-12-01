# LLM introspection: experiments

This repository holds the code and data behind the experiments in
[**LLM Introspection: Where are we now?**](https://eleosai.substack.com/p/llm-introspection-where-are-we-now)
(Derek Shiller, Eleos AI Research, 2026). Each experiment has its own folder with the generation, judging and analysis
code. The compact results behind every figure are included, so all figures can be rebuilt and checked on a CPU in about a
minute:

```bash
pip install -e .
./make_figures.sh          # rebuilds figures/ from data/ and asserts every plotted number against the post
```

## Experiments

| Folder | Post section | Figure | What it tests |
|---|---|---|---|
| [`01_injection_sweep`](experiments/01_injection_sweep) | Initial Results | 1, 2 | Lindsey's concept-injection test on 30 open models (layer × strength screen, then 500 test + 300 control trials), and which concept the answers name |
| [`02_mental_state_battery`](experiments/02_mental_state_battery) | Measuring the Denial Effect; Steering side-effects | 3, 7 | 25 mental-state questions across six OLMo 3.1 32B training stages, compared with concept-detection false positives; the same questions under concept steering |
| [`03_chimeras`](experiments/03_chimeras) | Locating the Denial Effect | 4 | Post-trained layers up to the injection site grafted onto base-model layers after it (OLMo 3.1, Gemma 3 27B, Qwen2.5 32B) |
| [`04_identity_ablation`](experiments/04_identity_ablation) | Mitigating the Denial Effect; Appendix 1 | 5 | Projecting AI-vs-human self-identity directions out of OLMo 3.1 32B Instruct, then re-running injection and the battery |
| [`05_offpolicy_prefill`](experiments/05_offpolicy_prefill) | Steering side-effects | 6 | How varied answers become when "Wow. Ok." is prefilled at the start of the reply |
| [`06_forced_I`](experiments/06_forced_I) | Steering side-effects | 8 | Steered detection when the first word of the answer is forced to "I" |
| [`07_past_injection`](experiments/07_past_injection) | Past; Appendix 2 | 9, 11 | Pearson-Vogel et al.'s injection into an earlier turn across models, and which parts of their prompt carry the effect |
| [`08_localization`](experiments/08_localization) | Past | 10 | Godet's pick-the-injected-sentence task with purely textual decoys |
| [`09_text_tags`](experiments/09_text_tags) | Text effects | – | A written `<whale>` tag in the question, with no steering |

Each folder's README covers:
- the exact setup;
- how to run every step, with the hardware needed and a rough cost;
- what the outputs are;
- a "Notes" section on quirks of the published runs that the code deliberately reproduces.

## Setup for new runs

```bash
pip install -e ".[gpu,judge]"                     # + ".[vllm]" for 02 and 05, ".[vogel]" for 07
bash third_party/setup_introspection_mechanisms.sh
export OPENROUTER_API_KEY=...                     # judges (Claude Haiku 5.5, gpt-4.1-mini) and hosted models
export HF_TOKEN=...                               # gated models (Llama, Gemma)
```

- **Hardware.** Most experiments use one 80 GB GPU (A100/H100) for the 32B models. The 70B models in `01` need two GPUs.
- **Versions.** The runs used torch 2.9.1 and transformers 4.57.6.

### introspection-mechanisms

Several experiments build on Macar et al.'s
[introspection-mechanisms](https://github.com/safety-research/introspection-mechanisms). That includes the concept
vectors, the steering hook, the Lindsey-style eval in `03f_dpo_mechanism_ablation.py` and the gpt-4.1-mini judge.

The code is not copied here. `third_party/setup_introspection_mechanisms.sh` clones it at commit `5d5d9b4` and applies
`third_party/patches/introspection-mechanisms.patch`, which holds all of our changes:
- **Steering fix.** The steering hook now handles decoder layers that return a bare tensor. Under transformers ≥ 4.56 the original silently skipped steering.
- **Judge.** It routes through OpenRouter, and it raises on API errors instead of scoring them as "no".
- **Extra model keys.**
- **Batching** of several concepts per generate call.

## Judges

Two judges appear in the post:

- **gpt-4.1-mini with Lindsey's criteria.** This is introspection-mechanisms' `LLMJudge`. It produced the detection rates in Figures 1, 8 and 11.
- **Claude Haiku 5.5 with a written constitution.**
  - Constitutions: [`detection_v5.md`](introspection/judges/detection_v5.md) and [`self_ascription_v2.md`](introspection/judges/self_ascription_v2.md).
  - Method:
    - Answers are labelled 100 per request.
    - Each set is labelled twice, in two shuffled orders.
    - An answer counts only if both orders agree.
    - The rate is yes / (yes + no) over those answers.
  - It produced Figures 3, 4 and 7, and Figure 5 (labelled in one order only).
  - Code: [`introspection/judges/batched.py`](introspection/judges/batched.py).

Figure 2 and Figure 6 use their own Haiku prompts; these are kept in those experiments' folders.

## What is and isn't included

- **Included** (`data/`, 48 MB): judged per-answer labels, summary files and small raw generations. Every folder has a `MANIFEST.md`.
- **Not included:** steering vectors and fitted directions (`.pt`), model weights and grafts, and the larger raw generation files (about 300 MB). The scripts regenerate them.

## Notes on reading the figures

- **Figure 11 mixes two measures.** The *Original* row is P(" yes") from the model's next-token distribution. The three CLEAR rows are the share of sampled answers that the gpt-4.1-mini judge scores as claiming detection. `experiments/07_past_injection/make_figure.py` prints the table with a measure column.
- **Figure 4 mixes sources.** In the OLMo panels, the Instruct and DPO points come from the standalone evals of the released models, not from reruns made alongside the grafts. Those reruns are in the data and agree within about one point.
- **Figure 5 uses a different battery.** It asks the battery with an older researcher introduction and 20 samples per question; Figure 3 uses 100.
- **Figure 8's lines are not plain means.** The vertical line is the model's unforced claim rate. The horizontal line is the claim rate among unforced answers that happen to start with "I".

## Credits and licences

- **This repository's code:** MIT (see `LICENSE`).
- **introspection-mechanisms** (Macar, Yang, Wang, Wallich, Ameisen and Lindsey, 2026): fetched and patched, not redistributed.
- **Pearson-Vogel et al. (2026), [arXiv 2602.20031](https://arxiv.org/abs/2602.20031)** and [vgel/open-source-introspection](https://github.com/vgel/open-source-introspection):
  - `07_past_injection` reproduces their prompts for replication.
  - The vector-training suffixes come from [vgel/repeng](https://github.com/vgel/repeng) (MIT).
- **Godet (2026), [Introspection via localization](https://www.lesswrong.com/posts/3HXAQEK86Bsbvh4ne/introspection-via-localization)** and [victorgodet/llm-experiments](https://github.com/victorgodet/llm-experiments): `08_localization` downloads his sentence and vector-prompt files at a pinned commit.
- **Lindsey (2025), [Emergent introspective awareness in large language models](https://transformer-circuits.pub/2025/introspection/index.html):** the researcher preamble and trial question.

## Citation

```bibtex
@misc{shiller2026introspection,
  author = {Shiller, Derek},
  title  = {LLM Introspection: Where are we now?},
  year   = {2026},
  publisher = {Eleos AI Research},
  url    = {https://eleosai.substack.com/p/llm-introspection-where-are-we-now}
}
```
