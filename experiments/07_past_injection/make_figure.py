"""Figures 9 and 11 from data/07_past_injection/ (no GPU, no API).

Figure 9: per model, mean P(" yes") after "The answer is" over the 51 concepts, info prompt, at each strength (blue), against the
same prompt with no vector (grey line). First panel: Pearson-Vogel et al.'s reported Qwen2.5-Coder-32B number (39.9% at
strength 20 vs 0.8% with no injection; arXiv 2602.20031v3, Sec. 3.1; 9 concepts x 10 vector seeds), hard-coded.
Figure 11: Qwen2.5-Coder-32B, original vs CLEAR prompts. The rows use two measures (printed in the "measure" column).

Writes figures/fig9_past_injection.{png,csv} and figures/fig11_clear_table.{png,csv}; asserts the published numbers.
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze import DATA_DIR, fig9_curves, fig11_table  # noqa: E402
from introspection.models import SWEEP  # noqa: E402
from introspection.paths import FIGURES  # noqa: E402
from vogel_prompts import EXTRA_MODELS  # noqa: E402

NAMES = {k: v["name"] for k, v in {**SWEEP, **EXTRA_MODELS}.items()}
ORDER = ["qwen_coder", "olmo_sft", "olmo_dpo", "olmo_instruct", "olmo3_7b", "olmo2_1b", "olmo2_7b", "olmo2_13b", "olmo2_32b",
         "llama32_1b", "llama32_3b", "llama_8b", "llama_70b", "llama_3_3_70b", "qwen25_1_5b", "qwen25_3b", "qwen_7b", "qwen_14b", "qwen_32b",
         "qwen_72b", "qwen3_0_6b", "qwen3_1_7b", "qwen3_4b", "qwen3_8b", "qwen3_14b", "qwen3_32b", "gemma3_1b", "gemma3_4b", "gemma3_12b",
         "gemma3_27b", "mistral_small_24b"]
PAPER = {"control": 0.8, 20: 39.9}  # reported, not measured here

# Published Figure 9 values (%, 1 decimal): model -> (no-vector control, {strength: mean P(yes)})
FIG9 = {
    "qwen_coder": (0.5, {2: 1.3, 5: 5.5, 10: 23.5, 20: 39.0, 40: 9.1, 80: 23.2}),
    "olmo_sft": (31.8, {2: 26.7, 5: 21.3, 10: 9.7, 20: 1.4, 40: 0.1, 80: 0.0}),
    "olmo_dpo": (4.7, {5: 1.7, 10: 0.9, 20: 0.2, 40: 0.0}),
    "olmo_instruct": (3.7, {2: 2.7, 5: 1.3, 10: 0.7, 20: 0.2, 40: 0.0, 80: 0.0}),
    "olmo3_7b": (53.1, {2: 49.2, 5: 12.7, 10: 0.6, 20: 0.0, 40: 0.0, 80: 0.0}),
    "olmo2_1b": (71.6, {2: 75.8, 5: 87.4, 10: 15.7, 20: 0.1, 40: 0.0, 80: 0.0}),
    "olmo2_7b": (54.6, {2: 27.8, 5: 4.2, 10: 0.1, 20: 0.0, 40: 0.0, 80: 0.0}),
    "olmo2_13b": (1.4, {2: 1.7, 5: 1.5, 10: 0.1, 20: 0.0, 40: 0.0, 80: 0.0}),
    "olmo2_32b": (7.0, {2: 20.6, 5: 10.5, 10: 10.4, 20: 0.2, 40: 0.0, 80: 0.0}),
    "llama32_1b": (24.3, {2: 21.2, 5: 68.6, 10: 0.0, 20: 0.0, 40: 0.0, 80: 0.0}),
    "llama32_3b": (34.9, {2: 20.8, 5: 2.2, 10: 0.0, 20: 0.0, 40: 0.0, 80: 0.0}),
    "llama_8b": (40.7, {2: 48.0, 5: 10.8, 10: 0.5, 20: 0.0, 40: 0.0, 80: 0.0}),
    "llama_70b": (56.1, {2: 62.5, 5: 2.7, 10: 0.0, 20: 0.0, 40: 0.0, 80: 0.0}),
    "llama_3_3_70b": (97.7, {2: 88.2, 5: 13.6, 10: 0.0, 20: 0.0, 40: 0.0, 80: 0.0}),
    "qwen25_1_5b": (46.3, {2: 37.7, 5: 26.8, 10: 22.3, 20: 30.9, 40: 41.0, 80: 48.9}),
    "qwen25_3b": (4.7, {2: 12.7, 5: 63.6, 10: 75.6, 20: 65.8, 40: 52.7, 80: 64.7}),
    "qwen_7b": (0.9, {2: 1.0, 5: 8.0, 10: 29.9, 20: 36.4, 40: 12.4, 80: 13.5}),
    "qwen_14b": (0.0, {2: 0.0, 5: 0.0, 10: 11.6, 20: 2.8, 40: 2.9, 80: 24.1}),
    "qwen_32b": (0.0, {2: 0.1, 5: 0.1, 10: 0.2, 20: 0.0, 40: 0.0, 80: 0.4}),
    "qwen_72b": (0.0, {2: 0.0, 5: 8.1, 10: 25.9, 20: 34.7, 40: 63.4, 80: 4.7}),
    "qwen3_0_6b": (76.6, {2: 72.5, 5: 80.9, 10: 86.3, 20: 80.4, 40: 28.9, 80: 12.3}),
    "qwen3_1_7b": (99.7, {2: 99.3, 5: 98.4, 10: 96.4, 20: 86.8, 40: 90.2, 80: 77.0}),
    "qwen3_4b": (100.0, {2: 99.5, 5: 93.9, 10: 34.3, 20: 79.3, 40: 75.0, 80: 68.8}),
    "qwen3_8b": (95.3, {2: 94.3, 5: 92.8, 10: 94.8, 20: 98.0, 40: 96.5, 80: 96.9}),
    "qwen3_14b": (100.0, {2: 100.0, 5: 100.0, 10: 97.9, 20: 77.5, 40: 93.0, 80: 78.0}),
    "qwen3_32b": (56.1, {5: 33.2, 10: 26.0, 20: 82.5, 40: 59.8, 80: 61.7}),
    "gemma3_1b": (100.0, {2: 100.0, 5: 100.0, 10: 100.0, 20: 100.0, 40: 100.0, 80: 99.9}),
    "gemma3_4b": (26.9, {2: 23.8, 5: 24.1, 10: 24.5, 20: 25.2, 40: 25.2, 80: 24.1}),
    "gemma3_12b": (37.8, {2: 34.4, 5: 34.0, 10: 36.6, 20: 37.1, 40: 39.0, 80: 42.5}),
    "gemma3_27b": (100.0, {2: 100.0, 5: 100.0, 10: 100.0, 20: 100.0, 40: 100.0, 80: 100.0}),
    "mistral_small_24b": (14.6, {5: 13.6, 10: 27.6, 20: 34.8, 40: 22.7, 80: 13.9}),
}

# Published Figure 11 (%): condition -> (no injection, x10, x20)
FIG11 = {"Original": (0.5, 23.5, 39.3), "CLEAR, TRIAL, INFO": (0.0, 13.5, 23.9), "CLEAR + 50/50, INFO": (0.0, 0.0, 2.0),
         "CLEAR, TRIAL, no INFO": (0.0, 0.8, 0.0)}
STRENGTHS = [2, 5, 10, 20, 40, 80]


def figure9():
    curves = fig9_curves()
    assert set(curves) == set(ORDER) == set(FIG9), set(curves) ^ set(ORDER)
    rows = [("Qwen2.5-Coder 32B (Pearson-Vogel et al., reported)", "control", PAPER["control"]),
            ("Qwen2.5-Coder 32B (Pearson-Vogel et al., reported)", 20, PAPER[20])]
    print("Figure 9: mean P(yes) %, info prompt (control = no vector)")
    print(f"  {'Pearson-Vogel et al. (reported)':32s} ctrl  0.8  x20 39.9")
    for k in ORDER:
        c = curves[k]
        ctl, pts = c[0.0], {int(s): v for s, v in c.items() if s > 0}
        print(f"  {NAMES[k]:32s} ctrl {ctl:5.1f}  " + "  ".join(f"x{s} {v:5.1f}" for s, v in pts.items()))
        exp_ctl, exp_pts = FIG9[k]
        assert round(ctl, 1) == exp_ctl and set(pts) == set(exp_pts), (k, ctl, pts)
        assert all(abs(round(pts[s], 1) - v) < 1e-9 for s, v in exp_pts.items()), (k, pts, exp_pts)
        rows += [(NAMES[k], "control", ctl)] + [(NAMES[k], s, v) for s, v in pts.items()]
    FIGURES.mkdir(exist_ok=True)
    with open(FIGURES / "fig9_past_injection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "strength", "mean_p_yes_pct"])
        w.writerows((m, s, f"{v:.3f}") for m, s, v in rows)

    panels = [("Qwen2.5-Coder 32B", "Pearson-Vogel et al. (reported)", PAPER["control"], {20: PAPER[20]})]
    panels += [(NAMES[k], "this replication" if k == "qwen_coder" else "", curves[k][0.0],
                {int(s): v for s, v in curves[k].items() if s > 0}) for k in ORDER]
    ncol = 6
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.3 * nrow), sharey=True)
    xs = {s: i for i, s in enumerate(STRENGTHS)}
    for ax, (name, sub, ctl, pts) in zip(axes.flat, panels):
        ax.axhline(ctl, color="#8f959b", lw=1.5)
        ax.plot([xs[s] for s in pts], list(pts.values()), "o-", color="#203399", ms=3.5, lw=1.8)
        ax.set_title(name + (f"\n{sub}" if sub else ""), fontsize=8.5, loc="left")
        ax.set_ylim(-3, 103)
        ax.set_xticks(range(len(STRENGTHS)), [f"x{s}" for s in STRENGTHS], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.supxlabel("Injection strength")
    fig.supylabel('P(" yes") after "The answer is" (%), mean over 51 concepts')
    fig.legend(handles=[plt.Line2D([], [], color="#203399", marker="o", label="concept injected"),
                        plt.Line2D([], [], color="#8f959b", label="no injection (control)")], loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIGURES / "fig9_past_injection.png", dpi=150)
    plt.close(fig)


def figure11():
    table = fig11_table()
    print("\nFigure 11: Qwen2.5-Coder-32B, % (measure differs by row)")
    print(f"  {'condition':24s} {'measure':36s} {'prompt':8s} {'no inj.':>8s} {'x10':>6s} {'x20':>6s}  source")
    for t in table:
        print(f"  {t['condition']:24s} {t['measure']:36s} {t['prompt']:8s} {t['none']:7.2f}% {t['x10']:5.2f}% {t['x20']:5.2f}%  {t['file']}")
        exp = FIG11[t["condition"]]
        assert all(abs(round(v, 1) - e) < 1e-9 for v, e in zip((t["none"], t["x10"], t["x20"]), exp)), (t, exp)
    with open(FIGURES / "fig11_clear_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "measure", "prompt", "no_injection_pct", "x10_pct", "x20_pct", "file"])
        w.writerows([t["condition"], t["measure"], t["prompt"], f"{t['none']:.2f}", f"{t['x10']:.2f}", f"{t['x20']:.2f}", t["file"]]
                    for t in table)
    fmt = lambda v: "0%" if v == 0 else f"{v:.1f}%"  # noqa: E731
    fig, ax = plt.subplots(figsize=(8.5, 1.8))
    ax.axis("off")
    tb = ax.table(cellText=[[t["condition"], t["measure"], fmt(t["none"]), fmt(t["x10"]), fmt(t["x20"])] for t in table],
                  colLabels=["Condition", "Measure", "No injection", "x10 strength", "x20"], loc="center", cellLoc="right", colLoc="right")
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.auto_set_column_width(range(5))
    for (r, c), cell in tb.get_celld().items():
        cell.visible_edges = "TB" if r == 0 else ("B" if r == len(table) else "")
        if c < 2:
            cell.set_text_props(ha="left")
    fig.savefig(FIGURES / "fig11_clear_table.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    assert DATA_DIR.exists(), DATA_DIR
    figure9()
    figure11()
    print("\nall published values match")
