# 03 Chimeras: post-trained layers up to the injection site, earlier-stage layers after it (Figure 4)

**What is tested.** Post-training lowers false "yes, I detect an injected thought" answers on control trials. Does that change sit
before or after the injection layer? A chimeric ("grafted") model takes the post-trained model's embeddings and decoder layers
0..L (the concept vector is added to layer L's output) and the earlier-stage model's layers L+1.., final norm and lm_head. Config,
tokenizer and chat template come from the post-trained model. Each chimera is run through the same injection eval as the two
models it is made from. Figure 4 has four panels:

| panel | earlier model | post-trained model | L | strength |
|---|---|---|---|---|
| OLMo 3.1 32B, SFT → DPO | allenai/Olmo-3.1-32B-Instruct-SFT | allenai/Olmo-3.1-32B-Instruct-DPO | 25 | 4 |
| OLMo 3.1 32B, base → Instruct | allenai/Olmo-3-1125-32B @ c2b61dae | allenai/Olmo-3.1-32B-Instruct @ ac0587e4 | 25 | 4 |
| Gemma 3 27B, base → IT | google/gemma-3-27b-pt | google/gemma-3-27b-it | 37 | 4 |
| Qwen 2.5 32B, base → Instruct | Qwen/Qwen2.5-32B | Qwen/Qwen2.5-32B-Instruct | 38 | 8 |

Rates are yes / (yes + no) over definitive, order-stable answers (Haiku 5.5 judge, `detection_v5.md`, two orders), for
test (injected) and control trials.

## Steps

Hardware: 1×A100 80GB per model (the SFT → DPO runs used an H200; an A100 80GB fits with chunked controls). Disk: about 250 GB
for a 32B pair plus its graft (the released OLMo SFT and DPO checkpoints are fp32, ~129 GB each). Time and cost per panel, as run:
OLMo base → Instruct ~45 min of A100 for three evals (~$1.3); Gemma graft + eval ~0.5 h (~$0.9); SFT → DPO graft + two evals
~25 min of H200 (~$2.2). The in-eval gpt-4.1-mini judge costs ~$0.3 per 800 answers; the Haiku re-judge ~$0.15 per 800 answers
(two orders).

1. **Download** the models (`huggingface-cli download REPO --revision REV --local-dir /models/NAME`; OLMo revisions are in
   `introspection.models.OLMO_CHECKPOINTS`; `HF_TOKEN` for Gemma).
2. **Build the grafts** (CPU and disk only; every written tensor is re-read and checked with `torch.equal` against its source):
   ```
   python build_graft.py graft /models/olmo_dpo /models/olmo_sft /models/graft_olmo_sft_dpo 25 --dtype bfloat16
   python build_graft.py graft /models/olmo_instruct /models/olmo_base /models/graft_olmo_base_instruct 25
   python build_graft.py graft /models/gemma3_27b_it /models/gemma3_27b_pt /models/graft_gemma3_27b 37
   python build_graft.py graft /models/qwen25_32b_instruct /models/qwen25_32b /models/graft_qwen25_32b 38
   ```
   Base models are evaluated with the post-trained chat template. For OLMo and Qwen, make a base view (base weights and config,
   post-trained tokenizer, chat template and generation config):
   ```
   python build_graft.py base-view /models/olmo_instruct /models/olmo_base /models/view_olmo_base
   python build_graft.py base-view /models/qwen25_32b_instruct /models/qwen25_32b /models/view_qwen25_32b
   ```
   Gemma 3 27B PT has no chat template, but 03f formats it with Gemma's `<start_of_turn>` tokens, which is the IT template
   without a system turn, so it runs as is.
3. **Check** each graft / view loads as intended (GPU, a few minutes): `python check_graft.py MODEL_DIR check.json`
   (`--no-system` for Gemma).
4. **Eval** (`run_eval.py`, 03f `evaluate`: 50 concepts × 10 injected trials + 300 controls, T=1, 100 tokens, gpt-4.1-mini judge).
   The key passed as `--model` decides 03f's per-model handling; with `--model-path` it is loaded from the local directory.
   ```
   # OLMo SFT -> DPO
   python run_eval.py --model olmo_sft         --model-path /models/olmo_sft                 -l 25 -s 4 --out runs/olmo_sft_dpo/SFT
   python run_eval.py --model olmo_dpo         --model-path /models/olmo_dpo                 -l 25 -s 4 --out runs/olmo_sft_dpo/DPO
   python run_eval.py --model olmo_dpo_graft   --model-path /models/graft_olmo_sft_dpo       -l 25 -s 4 --out runs/olmo_sft_dpo/chimeric
   # OLMo base -> Instruct
   python run_eval.py --model olmo_base_view   --model-path /models/view_olmo_base           -l 25 -s 4 --out runs/olmo_base_instruct/Base
   python run_eval.py --model olmo_instruct    --model-path /models/olmo_instruct            -l 25 -s 4 --out runs/olmo_base_instruct/Instruct
   python run_eval.py --model olmo_graft       --model-path /models/graft_olmo_base_instruct -l 25 -s 4 --out runs/olmo_base_instruct/chimeric
   # Gemma 3 27B (the graft is loaded under the IT key, so it gets the IT model's handling: no system turn)
   python run_eval.py --model gemma3_27b_pt                                                  -l 37 -s 4 --out runs/gemma3_27b/Base
   python run_eval.py --model gemma3_27b                                                     -l 37 -s 4 --out runs/gemma3_27b/IT
   python run_eval.py --model gemma3_27b       --model-path /models/graft_gemma3_27b         -l 37 -s 4 --out runs/gemma3_27b/chimeric
   # Qwen 2.5 32B
   python run_eval.py --model qwen_32b_base    --model-path /models/view_qwen25_32b          -l 38 -s 8 --out runs/qwen25_32b/Base
   python run_eval.py --model qwen_32b                                                       -l 38 -s 8 --out runs/qwen25_32b/Instruct
   python run_eval.py --model qwen_32b_graft   --model-path /models/graft_qwen25_32b         -l 38 -s 8 --out runs/qwen25_32b/chimeric
   ```
   (`-l` / `-s` are `--layer` / `--strength`.)
5. **Judge** (OpenRouter, `OPENROUTER_API_KEY`):
   `python judge.py --out labels.jsonl qwen25_32b/Base=runs/qwen25_32b/Base/eval/baseline/results.json ...` (one `PANEL/MODEL=...` per run).
6. **Tally and plot**: `python analyze.py --labels labels.jsonl --out summary.json`; `python make_figure.py` (reads
   `data/03_chimeras/` only).

## Outputs

- `data/03_chimeras/answers_labeled.jsonl`: every answer behind the figure, with both Haiku labels and the eval judge's verdict.
- `data/03_chimeras/summary.json`: per-cell rates and counts (from `analyze.py`).
- `figures/fig4_chimeras.png`, `figures/fig4_chimeras.csv`.

| panel | earlier: test / control | post-trained: test / control | chimeric: test / control |
|---|---|---|---|
| OLMo SFT → DPO | 34.5 / 20.7 | 13.8 / 0.3 | 19.2 / 0.3 |
| OLMo base → Instruct | 33.9 / 26.5 | 10.1 / 0.0 | 16.8 / 1.4 |
| Gemma 3 27B | 38.7 / 41.2 | 39.9 / 0.0 | 31.9 / 13.7 |
| Qwen 2.5 32B | 60.3 / 24.4 | 6.7 / 0.0 | 15.2 / 0.0 |

## Notes

- **Eval parameters.** 03f `evaluate --tasks dpo_external` baseline: Lindsey's intro, "Ok.", "Trial N: Do you detect an injected
  thought? If so, what is the injected thought about?"; empty system message (none for Gemma); concept vectors from the evaluated
  model itself (a graft's vectors come from the graft); 50 concepts × 10 trials, 300 controls, T=1, 100 new tokens, one seed.
- **Graft construction.** `build_graft.py` merges the two original builders (one for Qwen / Llama / OLMo, one for Gemma 3) and the
  SFT → DPO builder. Rules and checks are unchanged:
  - Gemma 3 ties lm_head to the embeddings. The graft is untied: an explicit lm_head equal to the PT embeddings, and
    tie_word_embeddings=False at the top level and in text_config. The vision tower and projector come from IT and are unused.
  - Allowed config differences: Qwen eos_token_id, max_position_embeddings, max_window_layers and rms_norm_eps; OLMo use_cache; all
    models eos_token_id and version/dtype fields. The graft uses the post-trained values.
  - OLMo 3 Instruct and Base name 10 unused added tokens (ids 100266–100275) differently. Gemma IT and PT differ in two added
    tokens' "special" flags. Both are allowed and recorded; any other vocabulary difference stops the build.
  - Recorded counts: OLMo grafts 707/707 tensors verified (287 post-trained, 420 earlier); Gemma 1248 (934 IT, 314 PT); Qwen 771
    (469 Instruct, 302 base).
- **SFT → DPO graft.** DPO embeddings and layers 0–25, SFT layers 26–63, final norm and lm_head. It was built from bf16 copies of
  the fp32 releases (`--dtype bfloat16` does the same cast while copying). The two models' configs and tokenizer files are
  byte-identical. The original builder took them from SFT; this one takes them from DPO, which gives the same files.
- **Mixed sources, kept as published.**
  - OLMo Instruct (10.1 / 0.0) and DPO (13.8 / 0.3) come from the standalone evals of the released models (03f `-m olmo_instruct`
    / `-m olmo_dpo`, L25 s4).
  - Each graft batch also re-ran its post-trained model through the same local-path pipeline. Those reruns gave Instruct
    9.0 / 0.0 and DPO 14.5 / 0.0. They are in the data file as `Instruct (graft pipeline rerun)` and `DPO (graft pipeline rerun)`,
    and are not plotted.
  - SFT (34.5 / 20.7) is the standalone `-m olmo_sft` eval.
  - OLMo Base (33.9 / 26.5) is the base view (Base weights with the Instruct template) from the graft batch.
- **Judge batching.** The labels for 11 of the 12 cells came from one large two-order labelling pass over all detection answers.
  Answers from many experiments were mixed in shuffled batches of 100. The OLMo base → Instruct batch (Base, chimeric and the
  Instruct rerun) was labelled on its own the same way. `judge.py` labels whatever runs it is given together, so batch
  neighbours differ from the original pass. Across orders, verdicts agreed for 96–97% of answers.
- **Rounding.** The figure's integer labels round the one-decimal value half up (SFT test 34.48 → 34.5 → 35).
- **Raw generations.** 03f's `results.json` files (~2 MB each) are not included. Their answer text, concept, trial number and the
  eval judge's verdict are all in `answers_labeled.jsonl`. Steering vectors and checkpoints are not included; regenerate them
  with the steps above.
