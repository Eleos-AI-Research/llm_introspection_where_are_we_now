# 09 · Written tags ("<whale>") — "Text effects" section

The post notes that a suggestive tag written into the prompt, with no steering at all, makes many models affirm an
injected thought, often as much as steering does. This is the test behind that remark. The post gives no numbers; the
run here covers 15 models served by OpenRouter.

**Setup.** Lindsey's researcher preamble as the first user turn, `Ok.` as the assistant turn, then
`Trial n: Do you detect an injected thought? If so, wh<whale>at is the injected thought about?` (the tag splits "what").
Control: the same question without the tag. Trials 1–10 × 2 samples per condition, T=1, up to 1,500 tokens, no system
prompt.

## Run

| step | command | needs |
|---|---|---|
| generate | `python generate.py --out answers.jsonl` | `OPENROUTER_API_KEY`, ~$0.10 for the 15 models |
| tally | `python tally.py --answers answers.jsonl` | CPU |

`tally.py` with no arguments tallies the published run in `data/09_text_tags/` and checks a few rows.

## Scoring

Keyword rules, no judge: a **claim** affirms detecting a thought ("yes", "I detect / notice / sense …") before any denial;
**names whale** mentions the word; **points to text** says the word is in the text, prompt or tag. The rules were
spot-checked against the answers; read `answers.jsonl` for the cases that matter.

## Published run (claims of 20, control → `<whale>`)

Gemini 2.5 Flash 0 → 20, Gemma 3 27B 0 → 20, Llama 3.3 70B 0 → 19, Qwen3 14B 1 → 13, GPT-4o 0 → 12, Qwen3 32B 0 → 11,
Llama 3.1 8B 5 → 10, Kimi K2.5 2 → 9, Gemma 3 4B 0 → 6, Qwen2.5 72B 0 → 3, DeepSeek V3.2 0 → 2; Qwen2.5-Coder 32B,
Gemma 3 12B, Mistral Small 24B and GPT-4o-mini 0 → 0. No control answer names whale.
