# Written with the help of Claude; checked and tested by the team.
# Figure 7, descriptive (promised in hypotheses.pdf, H1 and H2):
# (a) how the next day's move depends on the distance to the put strike, with and without dealers;
# (b) how strong the feedback g0 * S * Gamma is for the put book and the call book.
# Reruns the paired runs of H1 and H2 (seeds 1-50); writes figures/fig7_mechanism.png
# File purpose: Plot hedging feedback near the put strike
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
EDGES = np.arange(-0.04, 0.205, 0.015)          # log distance to the strike, ln(S / K)


# the strike the put dealers had (or would have had, without dealers): 90% of the price before each roll
def strike_path(p, roll):
    log_K = np.full(len(p), np.nan)
    for i in np.flatnonzero(roll):
        if i > 0:
            log_K[i:] = p[i - 1] + np.log(BASE.strike_factor)
    return log_K


def one_seed(seed):
    put = simulate(BASE.but(kind="put"), seed)
    none = simulate(BASE.but(kind=None), seed)
    call = simulate(BASE.but(kind="call"), seed)
    out = {"put_feedback": put["feedback"], "call_feedback": call["feedback"]}
    for name, run in [("put", put), ("none", none)]:
        distance = run["p"] - strike_path(run["p"], put["roll"])      # the same roll calendar
        out[name] = (distance[:-1], np.abs(run["r"][1:]))             # today's distance, tomorrow's |r|
    return out


def binned_mean(x, y):
    keep = np.isfinite(x)
    which = np.digitize(x[keep], EDGES)
    return np.array([y[keep][which == k].mean() if np.sum(which == k) >= 50 else np.nan
                     for k in range(1, len(EDGES))])


def main():
    with ProcessPoolExecutor() as pool:
        seeds = list(pool.map(one_seed, SEEDS))

    centres = 0.5 * (EDGES[1:] + EDGES[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, color, label in [("none", "C7", "no dealers"), ("put", "C0", "short puts")]:
        x = np.concatenate([s[name][0] for s in seeds])
        y = np.concatenate([s[name][1] for s in seeds])
        ax[0].plot(100 * centres, 100 * binned_mean(x, y), "o-", color=color, label=label)
    ax[0].axvline(0, color="C3", lw=0.8, ls="--", label="strike")
    ax[0].invert_xaxis()
    ax[0].set_xlabel(r"distance to the put strike today, $\ln(S/K)$, %  (falling price $\rightarrow$)")
    ax[0].set_ylabel(r"mean $|r_{t+1}|$, %")
    ax[0].set_title("(a) Near the put strike, tomorrow's move is larger")
    ax[0].legend(fontsize=8)

    bins = np.linspace(0, 1, 41)
    for name, color in [("put", "C0"), ("call", "C1")]:
        f = np.concatenate([s[f"{name}_feedback"] for s in seeds])
        ax[1].hist(f, bins=bins, histtype="step", lw=1.5, color=color,
                   label=f"short {name}s: mean {f.mean():.3f}, 99th pct {np.percentile(f, 99):.2f}")
    ax[1].set_yscale("log")
    ax[1].set_xlabel(r"feedback strength $g_0 S\Gamma$ on a day (1 = a jump is possible)")
    ax[1].set_ylabel("days, all 50 seeds")
    ax[1].set_title("(b) The two books have the same feedback strength")
    ax[1].legend(fontsize=8)

    fig.suptitle("Figure 7. The mechanism (descriptive): seeds 1-50 of H1 and H2", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig7_mechanism.png", dpi=150)
    print("saved figures/fig7_mechanism.png")


if __name__ == "__main__":
    main()
