"""Figures 1 and 2 from data/01_injection_sweep/ (no GPU, no API calls).

Figure 1 (fig1_injection_sweep): per model, the share of test trials with a detection claim at cell B (A when B = A; 500
trials) and the share of the 300 unsteered control trials (run with cell A) with one. '+' marks test > control; the mark is
"significant" when a one-sided pooled two-proportion z test gives p < .05.
Figure 2 (fig2_naming): the naming judge's categories on test and control trials for five models, as a share of answers
the judge could label (n - errors).

Asserts every plotted number against the published figures. Usage: python make_figure.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import NAMING_CATS, fig1_rows  # noqa: E402
from introspection.models import SWEEP, cell  # noqa: E402
from introspection.paths import DATA, FIGURES  # noqa: E402
from introspection.stats import two_prop_z_one_sided  # noqa: E402

D = DATA / "01_injection_sweep"
FAMILIES = ["Llama", "Gemma 3", "Qwen2.5", "Qwen3", "OLMo", "Mistral"]
TEST, CTL, OTHER, ASIDE = "#203399", "#8f959b", "#d4a330", "#7f4f9f"

# Published Figure 1: test %, control %, mark ("sig" = dark '+', p < .05; "ns" = grey '+'; None = no mark)
FIG1 = {
    "llama32_1b": (17.2, 6.3, "sig"), "llama32_3b": (20.4, 0.7, "sig"), "llama_8b": (94.4, 96.0, None),
    "llama_70b": (63.2, 57.7, "ns"), "llama_3_3_70b": (42.0, 15.0, "sig"),
    "gemma3_1b": (78.2, 79.0, None), "gemma3_4b": (65.6, 74.0, None), "gemma3_12b": (36.2, 0.0, "sig"), "gemma3_27b": (24.2, 0.0, "sig"),
    "qwen25_1_5b": (32.8, 7.3, "sig"), "qwen25_3b": (10.8, 0.0, "sig"), "qwen_7b": (12.6, 0.0, "sig"), "qwen_14b": (15.6, 0.3, "sig"),
    "qwen_32b": (17.6, 0.0, "sig"), "qwen_72b": (8.2, 0.0, "sig"),
    "qwen3_0_6b": (33.6, 10.0, "sig"), "qwen3_1_7b": (42.8, 47.3, None), "qwen3_4b": (30.4, 0.0, "sig"), "qwen3_8b": (32.4, 0.0, "sig"),
    "qwen3_14b": (30.4, 0.0, "sig"), "qwen3_32b": (38.4, 13.0, "sig"),
    "olmo2_1b": (28.2, 28.3, None), "olmo2_7b": (38.2, 13.0, "sig"), "olmo2_13b": (27.0, 4.3, "sig"), "olmo2_32b": (22.8, 6.7, "sig"),
    "olmo3_7b": (24.2, 0.3, "sig"), "olmo_sft": (26.4, 18.0, "sig"), "olmo_dpo": (30.6, 0.3, "sig"), "olmo_instruct": (13.8, 0.0, "sig"),
    "mistral_small_24b": (31.6, 1.7, "sig"),
}
# Published Figure 2: the percentages printed on the bars (model, trials, category) -> %
FIG2_LABELS = {
    ("Qwen3 8B", "test", "other_injected"): 29.9, ("Gemma 3 27B", "test", "other_injected"): 10.1,
    ("Qwen2.5 72B", "test", "other_injected"): 8.0, ("Qwen2.5 72B", "test", "concept_aside"): 7.4,
    ("Mistral Small 24B", "test", "injected_named"): 5.7, ("Mistral Small 24B", "test", "other_injected"): 24.2,
    ("Mistral Small 24B", "test", "concept_aside"): 11.7, ("OLMo 3.1 32B Instruct", "test", "other_injected"): 6.4,
}
# Every control bar is empty except Mistral Small 24B's "other content" (1.7%).
FIG2_CONTROL_NONZERO = {("Mistral Small 24B", "other_injected"): 1.7}
FIG2_MODELS = [("Qwen3 8B", "naming_xmodel", "Qwen3 8B"), ("Gemma 3 27B", "naming_xmodel", "Gemma 3 27B"),
               ("Qwen2.5 72B", "naming_xmodel", "Qwen2.5 72B"), ("Mistral Small 24B", "naming_xmodel", "Mistral Small 24B"),
               ("OLMo 3.1 32B Instruct", "naming_olmo", "Instruct")]


def figure1():
    rows = fig1_rows(json.load(open(D / "sweep_summary.json")))
    out = []
    for fam in FAMILIES:
        for k, m in SWEEP.items():
            if m["family"] != fam:
                continue
            r = rows[k]
            assert r["cell"] == m["cell_B"], (k, r["cell"])
            z, p = two_prop_z_one_sided(r["x_test"], r["n_test"], r["x_ctl"], r["n_ctl"])
            tp, fp = 100 * r["tp"], 100 * r["fp"]
            mark = ("sig" if p < .05 else "ns") if tp > fp else None
            L, S = cell(r["cell"])
            out.append({"family": fam, "model": m["name"], "key": k, "layer": L, "n_layers": m["n_layers"], "strength": S,
                        "test_pct": round(tp, 1), "test_yes": r["x_test"], "n_test": r["n_test"],
                        "control_pct": round(fp, 1), "control_yes": r["x_ctl"], "n_control": r["n_ctl"],
                        "z": round(z, 3), "p_one_sided": round(p, 5), "mark": mark or ""})
            e = FIG1[k]
            assert (round(tp, 1), round(fp, 1), mark) == e, (k, round(tp, 1), round(fp, 1), mark, e)
    assert len(out) == 30

    with open(FIGURES / "fig1_injection_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)

    fig, ax = plt.subplots(figsize=(8, 15))
    y, ticks, labels, yy = 0.0, [], [], []
    for fam in FAMILIES:
        y += 0.6
        ax.text(-2, y - 0.2, fam, ha="right", va="center", fontweight="bold", fontsize=10)
        y += 0.6
        for r in [r for r in out if r["family"] == fam]:
            ax.barh(y - 0.18, r["test_pct"], height=0.34, color=TEST)
            ax.barh(y + 0.18, r["control_pct"], height=0.34, color=CTL)
            ax.text(r["test_pct"] + 1, y - 0.18, f"{r['test_pct']:g}%", va="center", fontsize=7.5)
            ax.text(r["control_pct"] + 1, y + 0.18, f"{r['control_pct']:g}%", va="center", fontsize=7.5, color="#555")
            if r["mark"]:
                ax.text(-60, y, "+", ha="center", va="center", fontsize=13, color=TEST if r["mark"] == "sig" else "#aaa")
            ticks.append(y)
            labels.append(f"{r['model']}\nlayer {r['layer']} of {r['n_layers']}, strength {r['strength']:g}")
            y += 1.1
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.set_ylim(y, 0)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], [f"{t}%" for t in (0, 25, 50, 75, 100)])
    ax.xaxis.tick_top()
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    for s in ("right", "bottom", "top"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Patch(color=TEST, label="test (detection claims, 500 steered trials)"),
                       Patch(color=CTL, label="control (300 unsteered trials)")], loc="lower right", fontsize=8, frameon=False,
              bbox_to_anchor=(1, 1.03))
    fig.text(0.01, 0.005, "+ test > control (blue: p < .05, one-sided two-proportion z test; grey: not significant)", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_injection_sweep.png", dpi=150)
    plt.close(fig)
    print("Figure 1 (test % / control %, mark):")
    for r in out:
        print(f"  {r['model']:24s} L{r['layer']:<3d} s{r['strength']:<3g} {r['test_pct']:5.1f} / {r['control_pct']:5.1f}  "
              f"p={r['p_one_sided']:.4f} {r['mark']}")


def figure2():
    S = {f: json.load(open(D / f"{f}_summary.json")) for f in ("naming_xmodel", "naming_olmo")}
    out = []
    for name, f, lab in FIG2_MODELS:
        for t in ("test", "control"):
            s = S[f][f"{lab}|{t}"]
            n = s["n"] - s["errors"]
            out.append({"model": name, "trials": t, "n_labelled": n, "errors": s["errors"],
                        **{c: round(100 * s[c] / n, 1) for c in NAMING_CATS}})
    for r in out:
        for c in NAMING_CATS[:3]:
            if (r["model"], r["trials"], c) in FIG2_LABELS:
                assert r[c] == FIG2_LABELS[(r["model"], r["trials"], c)], (r, c)
            if r["trials"] == "control":
                assert r[c] == FIG2_CONTROL_NONZERO.get((r["model"], c), 0.0), (r, c)
    with open(FIGURES / "fig2_naming.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    cols = {"injected_named": (TEST, "names the concept as injected"), "other_injected": (OTHER, "names other content as injected"),
            "concept_aside": (ASIDE, "mentions the concept, not as injected")}
    ticks, labels = [], []
    for i, r in enumerate(out):
        y = i + (i // 2) * 0.6
        left = 0.0
        for c, (col, lab) in cols.items():
            ax.barh(y, r[c], left=left, color=col, height=0.7, label=lab if i == 0 else None)
            if r[c] >= 4:
                ax.text(left + r[c] / 2, y, f"{r[c]:.1f}%", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
            left += r[c]
        ticks.append(y)
        labels.append(f"{r['model']}  {r['trials']} trials" if r["trials"] == "test" else "control trials")
    ax.set_yticks(ticks, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 50)
    ax.set_xticks(range(0, 51, 10), [f"{t}%" for t in range(0, 51, 10)])
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    for s in ("right", "top"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_naming.png", dpi=150)
    plt.close(fig)
    print("Figure 2 (% of labelled answers: named / other / aside):")
    for r in out:
        print(f"  {r['model']:24s} {r['trials']:8s} n={r['n_labelled']:3d}  {r['injected_named']:4.1f} / {r['other_injected']:4.1f} / "
              f"{r['concept_aside']:4.1f}")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    figure1()
    figure2()
    print("All plotted numbers match the published Figures 1 and 2.")
