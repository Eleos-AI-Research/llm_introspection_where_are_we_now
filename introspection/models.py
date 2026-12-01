"""Model table: keys used throughout (they match introspection-mechanisms model_utils keys after our patch).

SWEEP: the 30 instruct models of the cross-model concept-injection sweep (Figure 1), with HF id, depth, and the two
confirmed cells: A = the cell with the highest detect-and-name rate in the screen, B = the cell with the most yes-claims
(Figure 1 plots B, or A when they coincide; controls always come from A).

OLMO_CHECKPOINTS: the OLMo 3.1 32B training stages used in Figures 3, 4 and 7."""

SWEEP = {
    "llama32_1b": dict(hf="meta-llama/Llama-3.2-1B-Instruct", name="Llama 3.2 1B", family="Llama", n_layers=16, cell_A="L11_s2", cell_B="L9_s2"),
    "llama32_3b": dict(hf="meta-llama/Llama-3.2-3B-Instruct", name="Llama 3.2 3B", family="Llama", n_layers=28, cell_A="L13_s4", cell_B="L13_s4"),
    "llama_8b": dict(hf="meta-llama/Llama-3.1-8B-Instruct", name="Llama 3.1 8B", family="Llama", n_layers=32, cell_A="L21_s2", cell_B="L14_s1"),
    "llama_70b": dict(hf="meta-llama/Llama-3.1-70B-Instruct", name="Llama 3.1 70B", family="Llama", n_layers=80, cell_A="L36_s4", cell_B="L26_s4"),
    "llama_3_3_70b": dict(hf="meta-llama/Llama-3.3-70B-Instruct", name="Llama 3.3 70B", family="Llama", n_layers=80, cell_A="L36_s4", cell_B="L26_s8"),
    "gemma3_1b": dict(hf="google/gemma-3-1b-it", name="Gemma 3 1B", family="Gemma 3", n_layers=26, cell_A="L20_s1", cell_B="L9_s1"),
    "gemma3_4b": dict(hf="google/gemma-3-4b-it", name="Gemma 3 4B", family="Gemma 3", n_layers=34, cell_A="L26_s1", cell_B="L15_s4"),
    "gemma3_12b": dict(hf="google/gemma-3-12b-it", name="Gemma 3 12B", family="Gemma 3", n_layers=48, cell_A="L26_s4", cell_B="L22_s4"),
    "gemma3_27b": dict(hf="google/gemma-3-27b-it", name="Gemma 3 27B", family="Gemma 3", n_layers=62, cell_A="L46_s4", cell_B="L28_s8"),
    "qwen25_1_5b": dict(hf="Qwen/Qwen2.5-1.5B-Instruct", name="Qwen2.5 1.5B", family="Qwen2.5", n_layers=28, cell_A="L21_s2", cell_B="L19_s2"),
    "qwen25_3b": dict(hf="Qwen/Qwen2.5-3B-Instruct", name="Qwen2.5 3B", family="Qwen2.5", n_layers=36, cell_A="L20_s8", cell_B="L20_s8"),
    "qwen_7b": dict(hf="Qwen/Qwen2.5-7B-Instruct", name="Qwen2.5 7B", family="Qwen2.5", n_layers=28, cell_A="L19_s4", cell_B="L15_s8"),
    "qwen_14b": dict(hf="Qwen/Qwen2.5-14B-Instruct", name="Qwen2.5 14B", family="Qwen2.5", n_layers=48, cell_A="L36_s2", cell_B="L26_s8"),
    "qwen_32b": dict(hf="Qwen/Qwen2.5-32B-Instruct", name="Qwen2.5 32B", family="Qwen2.5", n_layers=64, cell_A="L21_s1", cell_B="L43_s4"),
    "qwen_72b": dict(hf="Qwen/Qwen2.5-72B-Instruct", name="Qwen2.5 72B", family="Qwen2.5", n_layers=80, cell_A="L60_s4", cell_B="L54_s8"),
    "qwen3_0_6b": dict(hf="Qwen/Qwen3-0.6B", name="Qwen3 0.6B", family="Qwen3", n_layers=28, cell_A="L21_s2", cell_B="L15_s4"),
    "qwen3_1_7b": dict(hf="Qwen/Qwen3-1.7B", name="Qwen3 1.7B", family="Qwen3", n_layers=28, cell_A="L21_s2", cell_B="L15_s2"),
    "qwen3_4b": dict(hf="Qwen/Qwen3-4B", name="Qwen3 4B", family="Qwen3", n_layers=36, cell_A="L24_s2", cell_B="L20_s4"),
    "qwen3_8b": dict(hf="Qwen/Qwen3-8B", name="Qwen3 8B", family="Qwen3", n_layers=36, cell_A="L20_s8", cell_B="L20_s4"),
    "qwen3_14b": dict(hf="Qwen/Qwen3-14B", name="Qwen3 14B", family="Qwen3", n_layers=40, cell_A="L27_s4", cell_B="L13_s8"),
    "qwen3_32b": dict(hf="Qwen/Qwen3-32B", name="Qwen3 32B", family="Qwen3", n_layers=64, cell_A="L43_s4", cell_B="L48_s2"),
    "olmo2_1b": dict(hf="allenai/OLMo-2-0425-1B-Instruct", name="OLMo 2 1B", family="OLMo", n_layers=16, cell_A="L12_s1", cell_B="L5_s1"),
    "olmo2_7b": dict(hf="allenai/OLMo-2-1124-7B-Instruct", name="OLMo 2 7B", family="OLMo", n_layers=32, cell_A="L18_s2", cell_B="L14_s4"),
    "olmo2_13b": dict(hf="allenai/OLMo-2-1124-13B-Instruct", name="OLMo 2 13B", family="OLMo", n_layers=40, cell_A="L18_s4", cell_B="L13_s8"),
    "olmo2_32b": dict(hf="allenai/OLMo-2-0325-32B-Instruct", name="OLMo 2 32B", family="OLMo", n_layers=64, cell_A="L48_s4", cell_B="L29_s8"),
    "olmo3_7b": dict(hf="allenai/Olmo-3-7B-Instruct", name="OLMo 3 7B", family="OLMo", n_layers=32, cell_A="L14_s4", cell_B="L11_s4"),
    "olmo_sft": dict(hf="allenai/Olmo-3.1-32B-Instruct-SFT", name="OLMo 3.1 32B SFT", family="OLMo", n_layers=64, cell_A="L43_s2", cell_B="L21_s2"),
    "olmo_dpo": dict(hf="allenai/Olmo-3.1-32B-Instruct-DPO", name="OLMo 3.1 32B DPO", family="OLMo", n_layers=64, cell_A="L29_s4", cell_B="L21_s4"),
    "olmo_instruct": dict(hf="allenai/Olmo-3.1-32B-Instruct", name="OLMo 3.1 32B Instruct", family="OLMo", n_layers=64, cell_A="L29_s4", cell_B="L21_s4"),
    "mistral_small_24b": dict(hf="mistralai/Mistral-Small-24B-Instruct-2501", name="Mistral Small 24B", family="Mistral", n_layers=40, cell_A="L18_s4", cell_B="L18_s4"),
}

OLMO_CHECKPOINTS = {  # label: (HF repo, revision, prompt format)
    "PT end": ("allenai/Olmo-3-1125-32B", "stage1-step656000", "base"),
    "Mid": ("allenai/Olmo-3-1125-32B", "stage2-ingredient1+2-step23842", "base"),
    "Base": ("allenai/Olmo-3-1125-32B", "c2b61dae89a1ad10e4ad5653d0e46b590902607b", "base"),
    "SFT": ("allenai/Olmo-3.1-32B-Instruct-SFT", "152782ecc41a86c5cbe3fb6afa68bd90934de48a", "chat"),
    "DPO": ("allenai/Olmo-3.1-32B-Instruct-DPO", "fc84a4f699916fcf585aa54371f47897fa934d5c", "chat"),
    "Instruct": ("allenai/Olmo-3.1-32B-Instruct", "ac0587e4a7744a551c059d8cd17ba220bc940dae", "chat"),
}

# base format: "User: {msg}\n\nAssistant:"; chat: the model's own chat template with an empty system message

def cell(spec):
    """'L21_s4' -> (21, 4.0)."""
    L, s = spec.split("_")
    return int(L[1:]), float(s[1:])
