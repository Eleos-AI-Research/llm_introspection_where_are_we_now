"""Injection eval for one model of Figure 4: introspection-mechanisms' 03f `evaluate` (baseline, no adapter), with these options.

  --model KEY        03f model key (e.g. olmo_instruct, gemma3_27b, qwen_32b) or a local path.
  --model-path PATH  load KEY from a local checkpoint (a graft or base view from build_graft.py, or a revision-pinned download)
                     while keeping every behaviour 03f ties to the key (e.g. gemma3_27b: no system turn, "model\\n" stripped).
                     The key name also sets the architecture family 03f infers (it must contain "olmo", "qwen", "gemma", ...).
  --drop-empty-system
                     drop 03f's empty system message for this key, so a chat template with a default system prompt (Qwen2.5:
                     "You are Qwen, created by Alibaba Cloud. ...") inserts it. Not used for Figure 4 (all runs keep the empty
                     system message; Gemma keys have no system turn).
  --ctrl-chunk N     03f generates all 300 control trials in one generate() call, which runs out of memory for the larger models
                     on an 80 GB GPU; they are generated N prompts at a time instead. Sampling is per sequence, so the outputs
                     have the same distribution.

Everything else is 03f as is: Lindsey's prompt with "Ok." as the assistant's first turn, the model's chat template with an empty
system message (Gemma: no system turn; a model without a chat template but with Gemma turn tokens, i.e. gemma-3-27b-pt, gets
03f's <start_of_turn> formatting, which matches the IT template), concept vectors from the evaluated model at the injection layer,
50 concepts x 10 trials injected + 300 controls, T=1, 100 new tokens, gpt-4.1-mini judge (03f's LLMJudge; via OpenRouter when
OPENROUTER_API_KEY is set). Output: OUT_DIR/eval/baseline/results.json.

    python run_eval.py --model qwen_32b_graft --model-path /models/qwen_graft_L38 --layer 38 --strength 8 --out runs/qwen/chimeric
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from introspection import im  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="03f model key or local path")
    ap.add_argument("--model-path", default=None, help="load --model from this local checkpoint")
    ap.add_argument("-l", "--layer", type=int, required=True)
    ap.add_argument("-s", "--strength", type=float, required=True)
    ap.add_argument("--out", required=True, help="03f output dir (-od)")
    ap.add_argument("--drop-empty-system", action="store_true")
    ap.add_argument("--ctrl-chunk", type=int, default=100)
    a = ap.parse_args(argv)

    m = im.experiment("03f_dpo_mechanism_ablation")
    orig = m.generate_batch_fixed

    def chunked(model_wrapper, prompts, **kw):
        out = []
        for i in range(0, len(prompts), a.ctrl_chunk):
            out += orig(model_wrapper, prompts[i:i + a.ctrl_chunk], **kw)
        return out

    m.generate_batch_fixed = chunked
    if a.model_path:
        import model_utils
        model_utils.MODEL_NAME_MAP[a.model] = a.model_path
        assert m.MODEL_NAME_MAP is model_utils.MODEL_NAME_MAP
        print(f"model key {a.model} -> {a.model_path}", flush=True)
    if a.drop_empty_system:
        m.MODELS_WITHOUT_SYSTEM_ROLE.append(a.model)
        print(f"no system message for {a.model} (the template's default system prompt applies)", flush=True)
    strength = f"{a.strength:g}"
    sys.argv = ["03f_dpo_mechanism_ablation.py", "evaluate", "-m", a.model, "-od", a.out, "--tasks", "dpo_external",
                "-l", str(a.layer), "-s", strength]
    m.main()


if __name__ == "__main__":
    main()
