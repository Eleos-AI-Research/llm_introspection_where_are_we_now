#!/usr/bin/env bash
# Fetch Macar et al.'s introspection-mechanisms at the commit we used and apply our patch.
# Upstream: https://github.com/safety-research/introspection-mechanisms (released "for research purposes"; not redistributed here).
# The patch (third_party/patches/introspection-mechanisms.patch) is everything we changed:
#   - steering_utils.SteeringHook: steer when decoder layers return a bare tensor (transformers >= 4.56; otherwise steering is silently skipped)
#   - eval_utils.LLMJudge: route through OpenRouter when OPENROUTER_API_KEY is set; raise on judge API errors instead of scoring them "no"
#   - model_utils: extra model keys (Llama 3.x, Gemma 3, Qwen2.5/3, OLMo 2/3, Mistral)
#   - 03f: TARGET_BATCH (several concepts per generate call), Gemma no-system-role keys, --seed, and DPO-training options (unused here)
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=5d5d9b4
[ -d introspection-mechanisms ] || git clone https://github.com/safety-research/introspection-mechanisms.git
cd introspection-mechanisms
git checkout -q "$COMMIT"
if git apply --check ../patches/introspection-mechanisms.patch 2>/dev/null; then
  git apply ../patches/introspection-mechanisms.patch && echo "patched introspection-mechanisms @ $COMMIT"
else
  git apply --reverse --check ../patches/introspection-mechanisms.patch && echo "already patched"
fi
