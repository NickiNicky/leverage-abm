# Written with the help of Claude; checked and tested by the team.
# Sensitivity analysis of H1 (hypotheses.pdf, Section 7): herding rate h times 0.25, 0.5, 1, 2, 4,
# and puts 5% and 15% out of the money. 30 paired seeds per setting. Descriptive, not in Holm.
# Reads results/calibration.json, writes results/sensitivity_runs.csv, results/sensitivity.json
# and figures/fig6_sensitivity.png
# File purpose: Test sensitivity to herding and put strikes
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from levabm import stylized  # noqa: E402
from levabm.simulation import Params, simulate  # noqa: E402

SEEDS = list(range(5001, 5031))         # new seeds, so that h x 1 is also a fresh replication of H1
BASE = Params().but(**json.load(open(ROOT / "results" / "calibration.json"))["params"])
SETTINGS = {f"h x {m}": {"h": m * BASE.h} for m in [0.25, 0.5, 1, 2, 4]}
SETTINGS.update({"strike 5% OTM": {"strike_factor": 0.95}, "strike 15% OTM": {"strike_factor": 0.85}})


def one_run(job):
    setting, seed, book = job
    run = simulate(BASE.but(kind=book, **SETTINGS[setting]), seed)
    r = run["r"]
    return {"setting": setting, "seed": seed, "book": book or "none",
            "L": stylized.leverage(r, 1), "vol_ann": stylized.vol_ann(r),
            "kurtosis": stylized.kurtosis(r), "jumps": int(run["jump"].sum())}


def summarise(group):
    L = group.pivot(index="seed", columns="book", values="L")
    d = (L["put"] - L["none"]).to_numpy()
    negative = int(np.sum(d < 0))
    sign = stats.binomtest(negative, int(np.sum(d != 0)), 0.5, alternative="greater")
    rng = np.random.default_rng(0)
    medians = np.median(rng.choice(d, size=(10_000, len(d)), replace=True), axis=1)
    no_dealers = group[group["book"] == "none"]
    return {"negative": negative, "n": len(d), "sign_test_p": float(sign.pvalue),
            "holds": bool(sign.pvalue < 0.05),
            "median_d": float(np.median(d)),
            "median_d_ci95": [float(v) for v in np.percentile(medians, [2.5, 97.5])],
            "vol_ann_no_dealers": float(no_dealers["vol_ann"].median()),
            "kurtosis_no_dealers": float(no_dealers["kurtosis"].median()),
            "jumps_per_run_puts": float(group[group["book"] == "put"]["jumps"].mean())}


def main():
    t0 = time.time()
    jobs = [(s, seed, book) for s in SETTINGS for seed in SEEDS for book in [None, "put"]]
    with ProcessPoolExecutor() as pool:
        runs = pd.DataFrame(pool.map(one_run, jobs))
    runs.to_csv(ROOT / "results" / "sensitivity_runs.csv", index=False)

    out = {s: summarise(runs[runs["setting"] == s]) for s in SETTINGS}
    with open(ROOT / "results" / "sensitivity.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"{len(runs)} runs in {time.time() - t0:.0f} s")
    for s, o in out.items():
        print(f"{s:15s} {o['negative']}/{o['n']} negative, sign test p = {o['sign_test_p']:.1g}, "
              f"median d = {o['median_d']:.3f} {np.round(o['median_d_ci95'], 3)}, "
              f"jumps per run {o['jumps_per_run_puts']:.1f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(out)
    for i, s in enumerate(names):
        m, (lo, hi) = out[s]["median_d"], out[s]["median_d_ci95"]
        color = "C0" if s.startswith("h") else "C1"
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=color, capsize=4)
        ax.text(0.002, i, f"{out[s]['negative']}/{out[s]['n']} negative", va="center", fontsize=8)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlim(right=0.016)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel(r"median of $d = L^{\mathrm{put}} - L^{\mathrm{none}}$, bootstrap 95% CI")
    ax.set_title("Figure 6. Sensitivity of H1: herding rate and strike (30 paired seeds each)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig6_sensitivity.png", dpi=150)
    print("saved figures/fig6_sensitivity.png")


if __name__ == "__main__":
    main()
