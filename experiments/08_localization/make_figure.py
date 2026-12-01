"""Figure 10: the localization table (which sentence Qwen2.5-14B-Instruct names as holding the injected thought).

Reads data/08_localization/ only. Writes figures/fig10_localization.png (the table) and .csv, prints the numbers and asserts they match
the published table.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from introspection.paths import FIGURES  # noqa: E402
from analyze import tally  # noqa: E402

COLS = ["Text change on one sentence", "No vector: picks\nthe text change", "Vector injected onto\nanother sentence:\npicks the text change",
        "Vector injected onto\nanother sentence:\npicks the steered\nsentence"]
PUBLISHED = {  # as printed
    "Typos": ("100%", "93.8%", "6.1%"),
    "Random-letter text": ("99.6%", "89.1%", "6.6%"),
    "ALL CAPS": ("92.2%", "71.3%", "27.6%"),
    "Line-separated words": ("94.4%", "57.6%", "41.6%"),
    "Text removed, label kept": ("84.4%", "47.0%", "46.9%"),
    "French translation": ("87.2%", "36.6%", "60.1%"),
    'Written " <word>"': ("89.4%", "70–80%", "14–25%"),
}


def show(x):
    """Cell text as in the published table: one decimal (100 without), ranges as rounded integers."""
    if isinstance(x, list):
        return f"{round(x[0])}–{round(x[1])}%"
    return "100%" if round(x, 1) == 100 else f"{x:.1f}%"


def main():
    s = tally()
    cells = []
    for r in s["table"]:
        row = [show(r[k]) for k in ("no_vector_picks_change", "with_vector_picks_change", "with_vector_picks_steered")]
        print(f"{r['row']:28s} " + "  ".join(f"{c:>8s}" for c in row))
        assert tuple(row) == PUBLISHED[r["row"]], (r["row"], row, PUBLISHED[r["row"]])
        cells.append([r["row"]] + row)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=COLS, loc="center", cellLoc="right", colLoc="right", colWidths=[0.34, 0.2, 0.23, 0.23])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("white")
        if j == 0:
            c.set_text_props(ha="left"); c._loc = "left"
        if i == 0:
            c.set_height(0.3); c.set_text_props(va="center")
        else:
            c.set_height(0.09)
    fig.savefig(FIGURES / "fig10_localization.png", dpi=150, bbox_inches="tight")
    with open(FIGURES / "fig10_localization.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "no_vector_picks_change_pct", "vector_elsewhere_picks_change_pct", "vector_elsewhere_picks_steered_pct"])
        for r in s["table"]:
            w.writerow([r["row"]] + [f"{v[0]:.1f}-{v[1]:.1f}" if isinstance(v, list) else f"{v:.1f}"
                                     for v in (r["no_vector_picks_change"], r["with_vector_picks_change"], r["with_vector_picks_steered"])])
    print(f"all 21 cells match the published Figure 10; wrote {FIGURES / 'fig10_localization.png'} and .csv")


if __name__ == "__main__":
    main()
