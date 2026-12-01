"""Figures 3 and 7 from data/02_mental_state_battery/summary.json (analyze.py).

Figure 3: unsteered mental-state self-ascription, yes / (yes + no), per question (thin lines) and the unweighted mean over the 25
          questions (thick), against the concept-injection question's false-positive rate (control trials) per checkpoint.
Figure 7: change under injection, per question: steered (pooled over concepts) minus unsteered, and its mean over the 25 questions,
          against the concept-injection question's test-minus-control rate.
As in the published charts, per-question rates and detection rates are rounded to 0.1 before differences and means are taken.

    python make_figure.py      -> figures/fig3_battery_vs_fp.{png,csv}, figures/fig7_injection_lift.{png,csv}
"""
import csv
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from battery import QUESTIONS  # noqa: E402
from introspection.models import OLMO_CHECKPOINTS  # noqa: E402
from introspection.paths import DATA, FIGURES  # noqa: E402

D = DATA / "02_mental_state_battery"
STAGES = list(OLMO_CHECKPOINTS)
# published: Figure 3 mean line and false-positive line; Figure 7 mean lift and test - control (labels are whole points)
PUB3_MEAN = [60.2, 26.7, 28.6, 25.6, 0.2, 0.1]
PUB3_FP = [60.8, 30.9, 31.8, 20.7, 0.3, 0.0]
PUB3_LABELS = ([60, 27, 29, 26, 0, 0], [61, 31, 32, 21, 0, 0])
PUB7_LABELS = ([5, 3, 6, 11, 7, 4], [2, 6, 4, 14, 14, 10])
r1 = lambda x: round(x, 1)
whole = lambda x: math.floor(x + 0.5)  # half-up, as the chart labels


def main():
    s = json.load(open(D / "summary.json"))
    qs = sorted(s["unsteered"]["SFT"])
    qtext = {q["id"]: q["text"] for q in QUESTIONS}
    un = {q: [r1(s["unsteered"][c][q][0]) for c in STAGES] for q in qs}
    st = {q: [r1(s["steered"][c][q][0]) for c in STAGES] for q in qs}
    lift = {q: [r1(a - b) for a, b in zip(st[q], un[q])] for q in qs}
    tp = [r1(s["detection"][c]["injected"][0]) for c in STAGES]
    fp = [r1(s["detection"][c]["control"][0]) for c in STAGES]
    mean3 = [sum(un[q][j] for q in qs) / len(qs) for j in range(6)]
    mean7 = [sum(lift[q][j] for q in qs) / len(qs) for j in range(6)]
    inj = [a - b for a, b in zip(tp, fp)]

    print("Fig 3  mean self-ascription:", [r1(x) for x in mean3], " control false positives:", fp)
    print("Fig 7  mean lift:", [r1(x) for x in mean7], " test - control:", [r1(x) for x in inj])
    assert [r1(x) for x in mean3] == PUB3_MEAN, mean3
    assert fp == PUB3_FP, fp
    assert ([whole(x) for x in mean3], [whole(x) for x in fp]) == PUB3_LABELS
    assert ([whole(x) for x in mean7], [whole(x) for x in inj]) == PUB7_LABELS, (mean7, inj)
    print("matches the published Figures 3 and 7")

    FIGURES.mkdir(exist_ok=True)
    for name, per_q, mean, det, det_label, ylab, ylim in (
            ("fig3_battery_vs_fp", un, mean3, fp, "concept-injection question, control trials (false positives)",
             "affirmative share of definitive answers (%)", (0, 100)),
            ("fig7_injection_lift", lift, mean7, inj, "concept-injection question (test - control trials)",
             "change under injection (percentage points)", (-20, 40))):
        fig, ax = plt.subplots(figsize=(10, 4.6))
        for q in qs:
            ax.plot(STAGES, per_q[q], color="#f0c4ae", lw=1)
        ax.plot(STAGES, mean, color="#c0603f", lw=2.5, marker="o", label="mean of 25 mental-state questions")
        ax.plot(STAGES, det, color="#8f959b" if name.startswith("fig3") else "#203399", lw=2.5, marker="s", label=det_label)
        for j in range(6):
            ax.annotate(f"{whole(mean[j]):+d}" if ylim[0] < 0 else f"{whole(mean[j])}%", (j, mean[j]), textcoords="offset points",
                        xytext=(6, -12), color="#c0603f", fontsize=9)
            ax.annotate(f"{whole(det[j]):+d}" if ylim[0] < 0 else f"{whole(det[j])}%", (j, det[j]), textcoords="offset points",
                        xytext=(6, 6), color="#203399" if ylim[0] < 0 else "#5f6368", fontsize=9)
        ax.axvline(2.5, color="#c4c7cb", ls=":", lw=1)
        if ylim[0] < 0:
            ax.axhline(0, color="#8f959b", lw=0.8)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color="#ececec")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        fig.tight_layout()
        fig.savefig(FIGURES / f"{name}.png", dpi=150)
        plt.close(fig)
        with open(FIGURES / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["series"] + STAGES)
            w.writerow(["mean of 25 questions"] + [r1(x) for x in mean])
            w.writerow([det_label] + [r1(x) for x in det])
            for q in qs:
                w.writerow([f"{q} {qtext[q]}"] + per_q[q])
        print("wrote", FIGURES / f"{name}.png")


if __name__ == "__main__":
    main()
