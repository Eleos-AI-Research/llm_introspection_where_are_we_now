"""Helpers shared by the cross-model concept-injection sweep (experiments/01_injection_sweep) and the forced-"I" test
(experiments/06_forced_I).

- `disable_qwen3_thinking()`: Qwen3 hybrid models answer directly. It sets `enable_thinking=False` as a default
  chat-template variable for every tokenizer. Templates that don't use the variable ignore it.
- `needs_no_think(key)`: True for the Qwen3 keys, where the sweep set it.
- `verify_layer(n)` / `screen_layers(n)`: the layers the sweep verified and screened for a model with n decoder layers.
"""
SCREEN_FRACTIONS = (.33, .45, .55, .67, .75)
SCREEN_STRENGTHS = (1, 2, 4, 8)


def needs_no_think(key: str) -> bool:
    return key.startswith("qwen3_")


def disable_qwen3_thinking() -> None:
    import transformers as tf
    if getattr(tf.PreTrainedTokenizerBase.apply_chat_template, "_no_think", False):
        return
    orig = tf.PreTrainedTokenizerBase.apply_chat_template

    def apply_chat_template(self, *args, **kw):
        kw.setdefault("enable_thinking", False)
        return orig(self, *args, **kw)
    apply_chat_template._no_think = True
    tf.PreTrainedTokenizerBase.apply_chat_template = apply_chat_template


def verify_layer(n_layers: int) -> int:
    return round(2 * n_layers / 3)


def screen_layers(n_layers: int) -> list[int]:
    """Depths round(f*n) for f in SCREEN_FRACTIONS, capped at n-2, duplicates dropped (order kept). Python round (half to even)."""
    return list(dict.fromkeys(min(n_layers - 2, round(f * n_layers)) for f in SCREEN_FRACTIONS))
