# Written with the help of Claude; checked and tested by the team.
# Figure 8, descriptive: the mirror image of H2. After a fall or a rise of a given size today, how much bigger
# tomorrow's move is with short puts and with short calls than in the same market without dealers.
# Reruns the paired runs of H1 and H2 (seeds 1-50); writes figures/fig8_mirror.png
# File purpose: Plot next-day movements under put and call hedging
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from levabm.simulation import Params, simulate  # noqa: E402

SEEDS = list(range(1, 51))
BASE = Params().but(**json.load(open(ROOT / "results" / "calibration.json"))["params"])
BOOKS = [("none", None), ("put", "put"), ("call", "call")]
EDGES = [-np.inf, -3, -1.5, 0, 1.5, 3, np.inf]          # today's return, %
LABELS = ["below −3", "−3 to −1.5", "−1.5 to 0", "0 to 1.5", "1.5 to 3", "above 3"]


# today's return and tomorrow's absolute return, in per cent, for one seed and one book
def pairs(job):
    seed, kind = job
    r = 100 * simulate(BASE.but(kind=kind), seed)["r"]
    return r[:-1], np.abs(r[1:])


def main():
    days = {}
    with ProcessPoolExecutor() as pool:
        for name, kind in BOOKS:
            runs = list(pool.map(pairs, [(seed, kind) for seed in SEEDS]))
            days[name] = (np.concatenate([x for x, _ in runs]), np.concatenate([y for _, y in runs]))

    # mean of tomorrow's move in one bin of today's return, and its standard error
    def mean_se(name, k):
        today, tomorrow = days[name]
        y = tomorrow[(today > EDGES[k]) & (today <= EDGES[k + 1])]
        return y.mean(), y.std() / np.sqrt(len(y))

    NAVY, RED, ORANGE, LINE, PAPER, BODY = "#14213D", "#C0392B", "#E08A1E", "#B9C4D4", "#FBFAF7", "#4A5568"
    plt.rcParams.update({"font.size": 16, "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY,
                         "ytick.color": NAVY, "axes.edgecolor": LINE})
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.axvspan(-0.5, 2.5, color="#F4E3E1", zorder=0)
    ax.axvspan(2.5, 5.5, color="#FBEBD6", zorder=0)
    xs = np.arange(len(LABELS))
    for name, color, label in (("put", RED, "short puts"), ("call", ORANGE, "short calls")):
        extra, half = [], []
        for k in xs:                      # extra move in % of the no-dealer move, 95% interval
            (m, se), (m0, se0) = mean_se(name, k), mean_se("none", k)
            extra.append(100 * (m - m0) / m0)
            half.append(100 * 1.96 * np.hypot(se, se0) / m0)
        ax.errorbar(xs, extra, yerr=half, fmt="o-", color=color, ms=10, lw=3, capsize=4, label=label)
        print(label, np.round(extra, 1), "+-", np.round(half, 1))
    ax.axhline(0, color=NAVY, lw=1.4)
    ax.set_xticks(xs, LABELS)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-3, 34)
    ax.text(1, 31, "today the price fell", ha="center", fontsize=16, color=BODY)
    ax.text(4, 31, "today the price rose", ha="center", fontsize=16, color=BODY)
    ax.set_xlabel("today's return, %")
    ax.set_ylabel("tomorrow's move: how much bigger\nthan without dealers, %")
    ax.legend(frameon=False, fontsize=16, loc="upper center", bbox_to_anchor=(0.5, 0.9), ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig8_mirror.png", dpi=200, facecolor=PAPER)
    print("saved figures/fig8_mirror.png")


if __name__ == "__main__":
    main()
