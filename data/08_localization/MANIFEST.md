# data/08_localization

All rows: Qwen/Qwen2.5-14B-Instruct, layer 12, scale 10, 100 trials (seed 0) × 5 positions. Each row also has `vec` (index of the
vector pair), `pred` (1–5, argmax over the digit tokens), `top_is_digit`, `p_digits` (softmax over the five digits) and
`top_token`.

| file | rows | what | produced by |
|---|---|---|---|
| `controls.jsonl` (0.6 MB) | 4,000 | One sentence (`target`) changed, nothing steered, for `typos`, `gibberish`, `all_caps`, `newlines`, `french` and `omit_blank`. Also `main` (target steered, nothing changed) and `baseline` (nothing). | `generate.py OUT` (originally two runs: the default conditions, then french,newlines,all_caps; rows for conditions this port doesn't run were dropped) |
| `both.jsonl` (2.0 MB) | 12,500 | Sentence `steer` steered and sentence `anomaly` changed (all `anomaly` ≠ `steer`; null for `main`). | `generate.py OUT --both` |
| `both_decoy.jsonl` (2.1 MB) | 12,500 | The same, with the decoy note in the intro (not in the figure). | `generate.py OUT --both --decoy` |
| `caret.jsonl` (1.9 MB) | 9,500 | " <word>" after sentence `caret` (`word`), `steer` steered (null for `caret_alone`), `sign` ±1 for the vector. | `generate.py OUT --caret` |
| `summary.json` | | Per-condition rates and the Figure 10 table. | `analyze.py` |
