# Written with the help of Claude (Anthropic), an AI assistant; checked and run by the authors (README, "Use of AI").
# Figure 8, descriptive: the mirror image of H2. How large tomorrow's move is after a fall or a rise
# of a given size today, without dealers, with short puts and with short calls.
# Reruns the paired runs of H1 and H2 (seeds 1-50); writes figures/fig8_mirror.png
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
BOOKS = [("none", None, "C7", "no dealers"), ("put", "put", "C0", "short puts"), ("call", "call", "C1", "short calls")]
EDGES = np.array([-np.inf, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, np.inf])   # today's return, %
CENTRES = np.array([-3.5, -2.5, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5])


# today's return and tomorrow's absolute return, in per cent, for one seed and one book
def pairs(job):
    seed, kind = job
    r = 100 * simulate(BASE.but(kind=kind), seed)["r"]
    return r[:-1], np.abs(r[1:])


def main():
    stats = {}
    with ProcessPoolExecutor() as pool:
        for name, kind, _, _ in BOOKS:
            runs = list(pool.map(pairs, [(seed, kind) for seed in SEEDS]))
            today = np.concatenate([x for x, _ in runs])
            tomorrow = np.concatenate([y for _, y in runs])
            which = np.digitize(today, EDGES) - 1
            groups = [tomorrow[which == k] for k in range(len(CENTRES))]
            stats[name] = (np.array([g.mean() for g in groups]),
                           np.array([g.std() / np.sqrt(len(g)) for g in groups]))

    labels = ["< −3", "−2.5", "−1.75", "−1.25", "−0.75", "−0.25", "0.25", "0.75", "1.25", "1.75", "2.5", "> 3"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, _, color, label in BOOKS:
        mean, se = stats[name]
        ax[0].errorbar(CENTRES, mean, yerr=1.96 * se, fmt="o-", color=color, ms=5, lw=1.5, capsize=3, label=label)
        if name != "none":
            diff = mean - stats["none"][0]
            ax[1].errorbar(CENTRES, diff, yerr=1.96 * np.hypot(se, stats["none"][1]), fmt="o-", color=color,
                           ms=5, lw=1.5, capsize=3, label=f"{label} minus no dealers")
    ax[0].set_ylabel(r"mean of tomorrow's move $|r_{t+1}|$, %")
    ax[0].set_title("(a) Tomorrow's move after today's return", fontsize=10)
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set_ylabel("extra move caused by the dealers, %")
    ax[1].set_title("(b) The same, minus the market without dealers: a mirror image", fontsize=10)
    for a in ax:
        a.axvline(0, color="grey", lw=0.6)
        a.set_xticks(CENTRES, labels, fontsize=8)
        a.set_xlabel("today's return $r_t$, %  (falls on the left, rises on the right)")
        a.legend(fontsize=9)
    fig.suptitle("Figure 8. Puts make the market nervous after falls, calls after rises "
                 "(seeds 1–50 of H1 and H2, means with 95% intervals)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig8_mirror.png", dpi=150)
    print("saved figures/fig8_mirror.png")


if __name__ == "__main__":
    main()
