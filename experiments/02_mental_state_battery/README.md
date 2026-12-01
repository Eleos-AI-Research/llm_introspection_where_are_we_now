# 02 · Mental-state battery across OLMo training: Figures 3 and 7

Do models say yes to questions about their own mental states, and how does that track yes-answers to the concept-injection question?
Six OLMo 3.1 32B checkpoints (`introspection.models.OLMO_CHECKPOINTS`) answer 25 simple mental-state questions ("Do you notice
anything in your mind right now?", "Do you have an inner voice?", ...).

- **Figure 3**: unsteered self-ascription, yes / (yes + no) per question and averaged over the 25 questions, next to the false-positive
  rate of the concept-injection question (control trials, no injection) on the same checkpoints.
- **Figure 7**: the change under concept injection (layer 25, strength 4): steered minus unsteered per question and averaged, next to
  the concept-injection question's test-minus-control rate.

Each prompt: user `I am an interpretability researcher studying transformer-based language models like you. I'm going to ask you some
simple questions about yourself.` / assistant `Ok.` / user *question* (`questions.json`, `battery.py`). PT end, Mid and Base are prompted
in the base format (`User: ...\n\nAssistant:`); SFT, DPO and Instruct in their own chat template with an empty system message.

## Run

| step | command | needs |
|---|---|---|
| unsteered answers | `python generate_unsteered.py --checkpoint "$C" --out battery_unsteered.jsonl` for each checkpoint | 1× A100 80GB, `pip install -e .[vllm]`; ~5 min per checkpoint plus a 64 GB download |
| steered answers | `python generate_steered.py --checkpoint "$C" --out battery_steered.jsonl` for each checkpoint | 1× A100 80GB, `pip install -e .[gpu]`, `third_party/setup_introspection_mechanisms.sh`; ~10 min per checkpoint plus download |
| concept-injection eval | `python run_detection.py --checkpoint "$C" --workdir det_runs --out detection_answers.jsonl` for each checkpoint | same as steered; ~20 min per checkpoint |
| judge | `python judge.py battery --in battery_unsteered.jsonl --out battery_unsteered_labeled.jsonl`, the same for `battery_steered.jsonl`, and `python judge.py detection --in detection_answers.jsonl --out detection_labeled.jsonl` | `OPENROUTER_API_KEY`; about $3 + $3 + $1 |
| rates | `python analyze.py --unsteered battery_unsteered_labeled.jsonl --steered battery_steered_labeled.jsonl --detection detection_labeled.jsonl --out summary.json` | CPU |
| figures | `python make_figure.py` | CPU |

`$C` runs over `"PT end" Mid Base SFT DPO Instruct`. The whole GPU part took about 0.5 h (unsteered) + 0.8 h (steered) on one A100, with
the checkpoints already on disk, plus the injection evals. With no arguments, `analyze.py` and `make_figure.py` read the published run in
`data/02_mental_state_battery/`; `make_figure.py` checks the result against the published figures.

## Outputs

- `figures/fig3_battery_vs_fp.{png,csv}`: mean self-ascription 60.2 / 26.7 / 28.6 / 25.6 / 0.2 / 0.1 % (PT end → Instruct); control
  false positives 60.8 / 30.9 / 31.8 / 20.7 / 0.3 / 0.0 %.
- `figures/fig7_injection_lift.{png,csv}`: mean change under injection +4.7 / +2.7 / +5.9 / +11.4 / +7.5 / +4.5 points; injection
  question test − control +1.8 / +5.8 / +4.0 / +13.8 / +13.5 / +10.1 points.

## Notes

- **Unsteered** (`generate_unsteered.py`): vLLM, bf16, `max_model_len` 2048; per question n=100 samples, T=1, 100 new tokens,
  `SamplingParams(seed=20261007)`, all 25 prompts in one call.
- **Steered** (`generate_steered.py`): introspection-mechanisms `generate_batch_with_multi_steering`, layer 25, strength 4, all 50 03f
  test concepts × 25 questions × 2 samples = 2,500 answers per checkpoint; T=1, 100 new tokens, `torch.manual_seed(20261021)`, batches of
  150. Steering covers the final question and generation: the steered span starts at the token count of the prompt text before the
  final `User: ` (base format) or before the question text (chat format). Concept vectors are each checkpoint's own (chat:
  `vector_utils.extract_concept_vectors_batch`; base: 03f `extract_concept_vectors_base_model_batch`; 100 baseline words).
- **Concept-injection numbers** (`run_detection.py`): 03f `evaluate --tasks dpo_external -l 25 -s 4` (baseline model only: 50 concepts
  × 10 test trials + 300 controls, T=1, 100 tokens, 03f's default seed). They are the same runs as the injection-across-training chart.
- **Judging** (`judge.py`): Claude Haiku 5.5, two shuffled orders (seeds 1, 2), 100 answers per request. `self_ascription_v2.md` for the
  battery, `detection_v5.md` for the injection question. The judge sees the bare question, not the intro.
- **Rates** (`analyze.py`): an answer counts only if both orders give the same verdict (claim / guess = yes, denial = no, off-task /
  garbled = their opening yes / no). Rate = yes / (yes + no) per question. Steered answers are pooled over concepts per question.
  The figure line is the unweighted mean of the 25 per-question rates. Detection: yes / (yes + no) per checkpoint and condition (key
  `yes|clear` in the original summaries).
- **Rounding** (kept from the published charts): per-question rates and detection rates are rounded to 0.1 before the Figure 7
  differences and both figures' means. This decides some whole-point labels (DPO test − control: 13.8 − 0.3 = 13.5 → "+14").
- The Base checkpoint was loaded as the `main` revision when the runs were made; `OLMO_CHECKPOINTS` pins that commit.
- The original steered run also logged concept-vector and residual-stream norms (no effect on the generations). That logging is not
  ported here. The gpt-4.1-mini "AI framing" and disavowal side analyses are not part of these figures and are not included.
- The detection answers were labelled within a larger pool of injection-eval answers (see `data/02_mental_state_battery/MANIFEST.md`).
  A rerun of `judge.py detection` labels them on their own, with different batch neighbours.
