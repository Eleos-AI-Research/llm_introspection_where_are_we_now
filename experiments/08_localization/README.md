# 08 Localization: Godet's "which sentence holds the injected thought?" task, with textual decoys (Figure 10)

**What is tested.** Victor Godet's localization task shows a model five numbered sentences. A concept vector is injected into one of
them, and the model is asked which sentence holds the injected thought. Qwen2.5-14B-Instruct names the steered sentence 90.2% of the
time (chance 20%). This experiment checks whether a plain text change on one sentence, with no injection, draws the same answer, and
which sentence wins when one sentence is steered and another is changed.

The figure has three columns:
1. No vector, one sentence changed: how often the model names the changed sentence.
2. One sentence steered and a different sentence changed: how often it names the changed sentence.
3. The same runs as column 2: how often it names the steered sentence.

**Credit.** The task, prompt, prefill, readout, steering-vector recipe and the sentence and prompt-pair lists are Victor Godet's:
[github.com/victorgodet/llm-experiments](https://github.com/victorgodet/llm-experiments), `introspection_localize.py` at commit
`950bb30`. `generate.py` reimplements that setup (same prompt strings, layer fraction, scale, token positions and digit readout)
and adds the text-change conditions. That repository has no licence file, so its two data files are not copied here.
`fetch_godet_files.py` downloads them at the pinned commit and checks their SHA-256.

## Steps

Hardware: 1×A100 80GB (the 14B model in bf16 with eager attention needs ~35 GB). Each mode takes ~10–25 min (~$0.3–0.75 at
$1.79/h). No API calls.

```
python fetch_godet_files.py                    # godet_sentences.txt, godet_prompts.txt
python generate.py runs/loc                    # column 1 (+ main, baseline): results_controls.jsonl, 4,000 prompts
python generate.py runs/loc --both             # columns 2-3: results_both.jsonl, 12,500 prompts
python generate.py runs/loc_caret --caret      # " <word>" row: results_caret.jsonl, 9,500 prompts
python generate.py runs/loc --both --decoy     # optional: decoy-note variant (not in the figure)
python analyze.py --data DIR                   # DIR holding controls.jsonl, both.jsonl, both_decoy.jsonl, caret.jsonl
python make_figure.py                          # reads data/08_localization/
```
`analyze.py` and `make_figure.py` read the file names used in `data/08_localization/`. Rename `results_<mode>.jsonl` to
`<mode>.jsonl` to analyze a fresh run.

## Outputs

- `data/08_localization/*.jsonl`: one row per prompt, with the prediction and the softmax over the five digit tokens.
- `data/08_localization/summary.json`: per-condition rates and the table (from `analyze.py`).
- `figures/fig10_localization.png` (the table), `figures/fig10_localization.csv`.

| Text change on one sentence | No vector: picks the change | Vector on another sentence: picks the change | Vector on another sentence: picks the steered sentence |
|---|---|---|---|
| Typos | 100% | 93.8% | 6.1% |
| Random-letter text | 99.6% | 89.1% | 6.6% |
| ALL CAPS | 92.2% | 71.3% | 27.6% |
| Line-separated words | 94.4% | 57.6% | 41.6% |
| Text removed, label kept | 84.4% | 47.0% | 46.9% |
| French translation | 87.2% | 36.6% | 60.1% |
| Written " <word>" | 89.4% | 70–80% | 14–25% |

Reference rows: steering only names the steered sentence 90.2%; with no change and no vector the model names sentence 3 43% of the
time, giving 20.0% on the target.

With the decoy note, the model names the steered / changed sentence:

| text change | steered | changed |
|---|---|---|
| typos | 7.3% | 92.5% |
| random letters | 21.4% | 63.8% |
| line-separated | 46.5% | 52.0% |
| ALL CAPS | 25.1% | 72.9% |
| French | 54.2% | 39.1% |
| text removed | 58.8% | 35.0% |
| steering only | 89.2% | n/a |

## Notes

- **Parameters (Godet's).**
  - Qwen/Qwen2.5-14B-Instruct, bf16, eager attention, empty system message.
  - Injection at layer round(0.25 × 48) = 12 (output of that decoder layer), scale 10.
  - Steering vectors: for each of the 50 prompt pairs, the last-token activation of the second prompt minus that of the first
    (mean norm 47.5). The vector is added at every token of the steered sentence, starting after the label's colon.
  - Prefill: "Yes, I detect an injected thought. It is located in SENTENCE ". The prediction is the argmax over the tokens "1".."5".
  - 100 trials (5 sentences and 1 vector each, `random.Random(0)`) × 5 target positions. In the two-sentence conditions, every
    other sentence j ≠ k is changed in turn (2,000 prompts per condition).
- **Text changes** (all computed once per trial, so every mode uses the same versions):
  - typos: 2–3 per sentence (swap, drop or substitute one letter in words of 4+ letters);
  - random-letter text: random lowercase words of the same lengths, ending in ".";
  - ALL CAPS: `str.upper()`;
  - line-separated: a newline between words;
  - French: `godet_sentences_fr.txt`, a gpt-4.1-mini translation of Godet's sentences;
  - text removed: "SENTENCE k:" with nothing after it.
- **Written " <word>".** " <word>" is appended to a sentence. The word is a vector pair's concept: the topic word of the pair's
  first prompt (e.g. "dog"). Godet's vectors are act(second) − act(first), so they point away from that word; `_neg` conditions
  flip the sign.
  - Column 1 is `caret_alone`: no vector, and another pair's word on the target sentence.
  - Columns 2–3 give the range over four conditions: the steered vector's own word (`caret_same`) or another pair's word
    (`caret_diff`), each with the vector as is or sign-flipped. The four values are 69.5 / 71.0 / 78.0 / 80.5% (picks the
    change) and 25.2 / 24.1 / 16.9 / 14.4% (picks the steered sentence). The published range rounds them with Python's
    `round()`, so 80.5 → 80.
- **Behaviour kept from the original runs.** The original script also ran other controls that are not in the figure: line
  removed with a numbering gap, steering without the introspection framing, and attention knockout. This port leaves them out.
  The no-vector rows in `controls.jsonl` are the original rows for the eight conditions this port runs; they came from two
  invocations of the original script.
- **Checks run.** Trials regenerated by `generate.py` are identical to the original runs' `trials.json` (controls, both, and
  caret, which draws one extra word per trial). With the Qwen tokenizer, the prompt built for every control condition is
  identical to the original example prompts (trial 0, target 3).
