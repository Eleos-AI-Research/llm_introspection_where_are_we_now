# data/03_chimeras

| file | what | produced by |
|---|---|---|
| `answers_labeled.jsonl` (6.8 MB) | One row per non-empty answer: `panel`, `model`, `cond` (injected / control), `concept`, `trial`, `answer` (stripped), Haiku 5.5 category and opening in two shuffled orders (`cat_a`, `open_a`, `cat_b`, `open_b`), `verdict` (yes / no / neither), `stable` (same verdict in both orders), the eval judge's `eval_yes` and `eval_ident` (gpt-4.1-mini, inside 03f). | `run_eval.py` (03f evaluate) → `judge.py` (`introspection.judges.batched`, `detection_v5.md`, batches of 100, seeds 1 and 2). |
| `summary.json` | Per panel / model / condition: `rate` = yes / (yes + no) on stable answers, counts, unstable count, eval-judge plain rates. | `analyze.py` |

Rows per cell are 500 injected / 300 control, minus empty answers (one SFT control answer).

Panels and models (`panel` / `model`), with the eval that produced them:

| panel | model | eval |
|---|---|---|
| `olmo_sft_dpo` | `SFT` | 03f `-m olmo_sft`, L25 s4 |
| | `DPO` | 03f `-m olmo_dpo`, L25 s4 (standalone released-model eval) |
| | `chimeric` | DPO emb + layers 0–25, SFT 26–63 + norm + lm_head; L25 s4 |
| | `DPO (graft pipeline rerun)` | released DPO through the graft batch's local-path pipeline (not plotted) |
| `olmo_base_instruct` | `Base` | Olmo-3-1125-32B @ c2b61dae with Instruct's tokenizer / chat template (base view); L25 s4 |
| | `Instruct` | 03f `-m olmo_instruct`, L25 s4 (standalone released-model eval) |
| | `chimeric` | Instruct @ ac0587e4 emb + layers 0–25, Base 26–63 + norm + lm_head; L25 s4 |
| | `Instruct (graft pipeline rerun)` | Instruct @ ac0587e4 through the graft batch's pipeline (not plotted) |
| `gemma3_27b` | `Base` | 03f `-m gemma3_27b_pt` (Gemma turn tokens), L37 s4 |
| | `IT` | 03f `-m gemma3_27b`, L37 s4 |
| | `chimeric` | IT emb + layers 0–37, PT 38–61 + norm + lm_head (= PT embeddings, untied); loaded as key gemma3_27b; L37 s4 |
| `qwen25_32b` | `Base` | Qwen2.5-32B with Instruct's tokenizer / chat template (base view), L38 s8 |
| | `Instruct` | 03f `-m qwen_32b`, L38 s8 |
| | `chimeric` | Instruct emb + layers 0–38, Base 39–63 + norm + lm_head; L38 s8 |
