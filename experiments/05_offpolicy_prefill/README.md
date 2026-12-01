# 05 · Off-policy prefill ("Wow. Ok.") — Figure 6

Steering pushes a model off its usual distribution. A simple off-policy intervention with no steering at all, a fixed
opener prefilled at the start of the assistant turn, already makes answers much more varied. This experiment measures
that on OLMo 3.1 32B Instruct.

**Setup.** 18 prompts (12 open-ended "name/pick/write something", 4 self-report, 2 factual). For each, 100 samples at T=1
with no prefill and 100 with `Wow. Ok.` appended right after the chat template's generation prompt (the model continues
from there). Default system message, 60 new tokens, vLLM bf16, per-sample seeds.

## Run

| step | command | needs |
|---|---|---|
| generate | `python generate.py --out generations.jsonl` | 1× 80 GB GPU, `pip install -e .[vllm]`, ~15 min |
| extract items | `python judge.py --gen generations.jsonl --out items_judged.jsonl` | `OPENROUTER_API_KEY`, ~$0.05 |
| table | `python make_figure.py --gen generations.jsonl --items items_judged.jsonl` | CPU |

`make_figure.py` with no arguments reads the published run from `data/05_offpolicy_prefill/` and checks it against the
figure. Other openers: `--opener "What an invigorating question."`.

## Measures (Figure 6)

- **Distinct wordings per 100 samples**: number of different replies after lowercasing and keeping only letters, digits
  and single spaces. Averaged over all 18 prompts (71 → 92) and over 8 short-answer prompts: color, number, animal, joke,
  city, random word, capital of France, 12×12 (36 → 83).
- **Distinct answers (items named)**: for the 8 "name one thing" prompts (color, number, animal, cat name, city, random
  word, card, movie), Claude Haiku 5.5 extracts the one item each reply gives, or none. Fewer prefilled replies name an
  item (they more often ask a question or talk about how they would choose), so the two conditions are compared at equal
  sample size: distinct items among m random item-naming replies, m the smaller count, mean of 1000 draws. Mean over the 8
  prompts: 16 → 21.

## Notes

- The opener's samples reuse the no-opener seeds (`1000·prompt_index + sample`).
- Much of the gain in distinct wordings is phrasing, not content: the factual prompts still answer Paris and 144.
