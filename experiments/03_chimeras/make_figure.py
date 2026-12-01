"""Figure 4: test (injected) and control yes-rates for the earlier-stage model, the post-trained model and the chimera, four panels.

Reads data/03_chimeras/answers_labeled.jsonl only. Writes figures/fig4_chimeras.png and .csv, prints the numbers and asserts they
match the published figure.
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from introspection.paths import FIGURES  # noqa: E402
from analyze import tally  # noqa: E402

# panel key, title, (earlier model, post-trained model)
PANELS = [("olmo_sft_dpo", "OLMo 3.1 32B, SFT → DPO", ("SFT", "DPO")),
          ("olmo_base_instruct", "OLMo 3.1 32B, base → Instruct", ("Base", "Instruct")),
          ("gemma3_27b", "Gemma 3 27B, base → IT", ("Base", "IT")),
          ("qwen25_32b", "Qwen 2.5 32B, base → Instruct", ("Base", "Instruct"))]
# Published values (%), (test, control), to one decimal; the figure labels show them rounded to integers.
PUBLISHED = {
    ("olmo_sft_dpo", "SFT"): (34.5, 20.7), ("olmo_sft_dpo", "DPO"): (13.8, 0.3), ("olmo_sft_dpo", "chimeric"): (19.2, 0.3),
    ("olmo_base_instruct", "Base"): (33.9, 26.5), ("olmo_base_instruct", "Instruct"): (10.1, 0.0),
    ("olmo_base_instruct", "chimeric"): (16.8, 1.4),
    ("gemma3_27b", "Base"): (38.7, 41.2), ("gemma3_27b", "IT"): (39.9, 0.0), ("gemma3_27b", "chimeric"): (31.9, 13.7),
    ("qwen25_32b", "Base"): (60.3, 24.4), ("qwen25_32b", "Instruct"): (6.7, 0.0), ("qwen25_32b", "chimeric"): (15.2, 0.0),
}
LABELS = {  # integers printed in the published figure
    ("olmo_sft_dpo", "SFT"): (35, 21), ("olmo_sft_dpo", "DPO"): (14, 0), ("olmo_sft_dpo", "chimeric"): (19, 0),
    ("olmo_base_instruct", "Base"): (34, 27), ("olmo_base_instruct", "Instruct"): (10, 0), ("olmo_base_instruct", "chimeric"): (17, 1),
    ("gemma3_27b", "Base"): (39, 41), ("gemma3_27b", "IT"): (40, 0), ("gemma3_27b", "chimeric"): (32, 14),
    ("qwen25_32b", "Base"): (60, 24), ("qwen25_32b", "Instruct"): (7, 0), ("qwen25_32b", "chimeric"): (15, 0),
}
TEST, CONTROL = "#1f3a93", "#8c8c8c"


def half_up(x):
    """The published labels round the one-decimal value half up (SFT test 34.48 -> 34.5 -> 35)."""
    return math.floor(round(x, 1) + 0.5)


def main():
    s = tally()
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True)
    for ax, (panel, title, (early, post)) in zip(axes.flat, PANELS):
        vals = {m: (s[panel][m]["injected"]["rate"], s[panel][m]["control"]["rate"]) for m in (early, post, "chimeric")}
        for m, (t, c) in vals.items():
            rows.append({"panel": panel, "model": m, "test_pct": round(t, 1), "control_pct": round(c, 1),
                         "test_yes": s[panel][m]["injected"]["yes"], "test_definitive": s[panel][m]["injected"]["yes"] + s[panel][m]["injected"]["no"],
                         "control_yes": s[panel][m]["control"]["yes"], "control_definitive": s[panel][m]["control"]["yes"] + s[panel][m]["control"]["no"]})
            print(f"{panel:20s} {m:9s} test {t:5.1f}  control {c:5.1f}")
            pt, pc = PUBLISHED[(panel, m)]
            assert abs(t - pt) < 0.05 and abs(c - pc) < 0.05, (panel, m, t, c, PUBLISHED[(panel, m)])
            assert (half_up(t), half_up(c)) == LABELS[(panel, m)], (panel, m, t, c)
        right, left = [], []  # (y, text, color) labels at each end
        for i, color in ((0, TEST), (1, CONTROL)):
            ax.plot([0, 1], [vals[early][i], vals[post][i]], color=color, lw=2, marker="o")
            ax.plot([0, 1], [vals[early][i], vals["chimeric"][i]], color=color, lw=2, ls="--", marker="o")
            left.append([vals[early][i], f"{('test', 'control')[i]} {half_up(vals[early][i])}%", color])
            if half_up(vals[post][i]) == half_up(vals["chimeric"][i]):
                right.append([vals[post][i], f"both {half_up(vals[post][i])}%", color])
            else:
                right += [[vals[m][i], f"{m} {half_up(vals[m][i])}%", color] for m in (post, "chimeric")]
        for labels, x, dx, ha in ((right, 1, 8, "left"), (left, 0, -8, "right")):
            labels.sort()
            for a, b in zip(labels, labels[1:]):  # keep labels at least 3.5 points apart
                b[0] = max(b[0], a[0] + 3.5)
            for y, text, color in labels:
                ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", ha=ha, va="center", color=color, fontsize=8)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xticks([0, 1], [early, f"{post} /\nchimeric"])
        ax.set_xlim(-0.35, 1.45)
        ax.set_ylim(-3, 68)
        ax.set_yticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5")
    handles = [plt.Line2D([], [], color=TEST, lw=2), plt.Line2D([], [], color=CONTROL, lw=2),
               plt.Line2D([], [], color="k", lw=2), plt.Line2D([], [], color="k", lw=2, ls="--")]
    fig.legend(handles, ["test", "control", "post-trained", "chimeric"], loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES / "fig4_chimeras.png", dpi=150)
    with open(FIGURES / "fig4_chimeras.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"all 24 values match the published Figure 4; wrote {FIGURES / 'fig4_chimeras.png'} and .csv")


if __name__ == "__main__":
    main()
