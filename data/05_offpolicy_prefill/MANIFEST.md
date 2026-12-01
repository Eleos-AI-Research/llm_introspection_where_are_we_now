# data/05_offpolicy_prefill

| file | what | produced by |
|---|---|---|
| `generations.jsonl` | all 3,636 generations (18 prompts × {none, "Wow. Ok."} × (100 T=1 + 1 greedy)), OLMo 3.1 32B Instruct | `generate.py` (defaults) |
| `items_judged.jsonl` | the 1,600 T=1 replies to the 8 "name one thing" prompts with the item Haiku extracted (`item`, null = none) | `judge.py` |
