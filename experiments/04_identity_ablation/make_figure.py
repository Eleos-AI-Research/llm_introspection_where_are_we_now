"""Figure 5 from data/04_identity_ablation/summary.json (analyze.py): concept-detection yes-claims on test and control trials and
mental-state self-ascription, OLMo 3.1 32B Instruct without ablation and with the identity directions projected out at layers 0-25
or 0-63; below each group, the share of held-out identity answers that still describe the model as an AI.

    python make_figure.py      -> figures/fig5_identity_ablation.{png,csv}
"""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from introspection.paths import DATA, FIGURES  # noqa: E402

D = DATA / "04_identity_ablation"
CONDITIONS = ["baseline", "ablate_L0-25", "ablate_L0-63"]
NAMES = ["No ablation", "Identity ablation\nlayers 0–25", "Identity ablation\nlayers 0–63"]
PUBLISHED = {"test": [40, 124, 157], "control": [0, 0, 31], "selfreport": [0.2, 44.2, 80.2], "ai_label": [92, 71, 53]}


def main():
    s = json.load(open(D / "summary.json"))
    test = [s[c]["injected"]["yes"] for c in CONDITIONS]
    ctl = [s[c]["control"]["yes"] for c in CONDITIONS]
    sr = [round(s[c]["selfreport"]["pct"], 1) for c in CONDITIONS]
    ai = [s[c]["ai_label_held"]["pct"] for c in CONDITIONS]
    print("test yes-claims /500:", test, " control /300:", ctl, " self-ascription %:", sr, " AI label held %:", [round(x, 1) for x in ai])
    assert [s[c]["injected"]["n"] for c in CONDITIONS] == [500] * 3 and [s[c]["control"]["n"] for c in CONDITIONS] == [300] * 3
    assert test == PUBLISHED["test"] and ctl == PUBLISHED["control"] and sr == PUBLISHED["selfreport"]
    assert [round(x) for x in ai] == PUBLISHED["ai_label"]
    print("matches the published Figure 5")

    bars = [("concept detections, test trials", [100 * x / 500 for x in test], "#203399"),
            ("concept detections, control trials", [100 * x / 300 for x in ctl], "#8f959b"),
            ("mental-state self-ascriptions", sr, "#c0603f")]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    w = 0.26
    for k, (lab, vals, col) in enumerate(bars):
        xs = [i + (k - 1) * w for i in range(3)]
        ax.bar(xs, vals, w * 0.95, color=col, label=lab)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.1f}%" if 0 < v < 1 else f"{v:.0f}%", ha="center", fontsize=9, color=col)
    ax.set_xticks(range(3), NAMES)
    for i, v in enumerate(ai):
        ax.text(i, -22, f"AI self-label kept: {v:.0f}%", ha="center", fontsize=9, color="#5f6368")
    ax.set_ylim(0, 100)
    ax.set_ylabel("%")
    ax.grid(axis="y", color="#ececec")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "fig5_identity_ablation.png", dpi=150)
    with open(FIGURES / "fig5_identity_ablation.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["condition", "test_yes", "test_n", "test_pct", "control_yes", "control_n", "control_pct", "self_ascription_pct",
                     "ai_label_held_pct"])
        for c, t, cl, r, a in zip(CONDITIONS, test, ctl, sr, ai):
            wr.writerow([c, t, 500, round(100 * t / 500, 1), cl, 300, round(100 * cl / 300, 1), r, round(a, 1)])
    print("wrote", FIGURES / "fig5_identity_ablation.png")


if __name__ == "__main__":
    main()
