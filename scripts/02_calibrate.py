# Written with the help of Claude; checked and tested by the team.
# Calibration by simulated moments (hypotheses.pdf, Section 3 and Amendment 1).
# Six parameters are chosen so that the average statistics of the model, on the
# baseline configuration (short puts, g0), match six facts of the S&P 500.
# The leverage effect is not a target. Calibration seeds are never used in experiments.
# Reads results/real_facts.json, writes results/calibration.json and results/calibration_grid.csv
# File purpose: Calibrate the market model by simulated moments
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from levabm import stylized  # noqa: E402
from levabm.simulation import Params, simulate  # noqa: E402

FREE = ["eps", "h", "T_c", "sigma_F", "b", "sigma_n"]
TARGETS = ["vol_ann", "kurtosis", "acf1", "acf_abs1", "acf_abs5", "acf_abs20"]
FIT_SEEDS = list(range(900_000, 900_008))      # the distance is averaged over these runs
SCALE_SEEDS = list(range(900_100, 900_116))    # used once, to measure the spread between runs
GRID = {
    "eps": [0.0003, 0.0006, 0.0012],
    "h": [0.6, 1.0, 1.6],
    "T_c": [0.15, 0.25, 0.35],
    "sigma_F": [0.002, 0.004, 0.006],
    "b": [0.002, 0.008, 0.02],
    "sigma_n": [0.01, 0.02, 0.03],
}
BASELINE = Params()                            # short puts at g0 = 0.07


# kurtosis is compared on a log scale: across runs it is very skewed
def run_statistics(job):
    theta, seed = job
    r = simulate(BASELINE.but(**dict(zip(FREE, theta))), seed)["r"]
    s = stylized.summary(r)
    s["kurtosis"] = np.log(s["kurtosis"])
    return [s[k] for k in TARGETS]


def model_moments(theta, pool):
    rows = list(pool.map(run_statistics, [(tuple(theta), s) for s in FIT_SEEDS]))
    return np.mean(rows, axis=0)


def distance(m, target, scale):
    return float(np.sum(((m - target) / scale) ** 2))


def main():
    t0 = time.time()
    real = json.load(open(ROOT / "results" / "real_facts.json"))
    target = np.array([np.log(real[k]) if k == "kurtosis" else real[k] for k in TARGETS])

    with ProcessPoolExecutor() as pool:
        # 1. spread of each statistic between runs, at the centre of the grid
        centre = tuple(values[1] for values in GRID.values())
        rows = np.array(list(pool.map(run_statistics, [(centre, s) for s in SCALE_SEEDS])))
        scale = rows.std(axis=0, ddof=1)
        print("spread between runs:", dict(zip(TARGETS, np.round(scale, 4))))

        # 2. coarse grid: 3 values per parameter, 729 points
        points = list(product(*GRID.values()))
        jobs = [(p, s) for p in points for s in FIT_SEEDS]
        stats = np.array(list(pool.map(run_statistics, jobs, chunksize=8)))
        means = stats.reshape(len(points), len(FIT_SEEDS), len(TARGETS)).mean(axis=1)
        dists = np.array([distance(m, target, scale) for m in means])
        best = int(np.argmin(dists))
        print(f"grid done in {time.time() - t0:.0f} s; best distance {dists[best]:.2f} at",
              dict(zip(FREE, points[best])))

        with open(ROOT / "results" / "calibration_grid.csv", "w") as f:
            f.write(",".join(FREE + TARGETS + ["distance"]) + "\n")
            for p, m, d in zip(points, means, dists):
                f.write(",".join(f"{v:.6g}" for v in (*p, *m, d)) + "\n")

        # 3. Nelder-Mead from the best grid point, in log parameters (all are positive)
        objective = lambda z: distance(model_moments(np.exp(z), pool), target, scale)
        result = minimize(objective, np.log(points[best]), method="Nelder-Mead",
                          options={"maxfev": 120, "xatol": 0.01, "fatol": 0.01})
        theta = np.exp(result.x)

        final = np.array(list(pool.map(run_statistics, [(tuple(theta), s) for s in FIT_SEEDS])))

    model_mean, model_sd = final.mean(axis=0), final.std(axis=0, ddof=1)
    unlog = lambda k, v: float(np.exp(v)) if k == "kurtosis" else float(v)
    out = {
        "params": dict(zip(FREE, map(float, theta))),
        "distance": float(result.fun),
        "grid_best_distance": float(dists[best]),
        "model": {k: unlog(k, v) for k, v in zip(TARGETS, model_mean)},
        "model_sd_between_runs": dict(zip(TARGETS, map(float, model_sd))),
        "sp500": {k: float(real[k]) for k in TARGETS},
        "scale": dict(zip(TARGETS, map(float, scale))),
        "fit_seeds": FIT_SEEDS,
        "scale_seeds": SCALE_SEEDS,
        "nelder_mead_evaluations": int(result.nfev),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    with open(ROOT / "results" / "calibration.json", "w") as f:
        json.dump(out, f, indent=2)

    print("calibrated:", {k: round(v, 5) for k, v in out["params"].items()})
    print(f"{'':12s}{'model':>10s}{'S&P 500':>10s}")
    for k in TARGETS:
        print(f"{k:12s}{out['model'][k]:10.3f}{out['sp500'][k]:10.3f}")
    print(f"total {out['minutes']} min")


if __name__ == "__main__":
    main()
