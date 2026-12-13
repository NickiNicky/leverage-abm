# Written with the help of Claude; checked and tested by the team.
# The paired runs of H1 and H2: the same 50 experiment seeds for three books
# (no dealers, short puts, short calls), so the three runs of a seed see the same shocks.
# Reads results/calibration.json, writes results/paired_runs.csv (one row per run)
# File purpose: Run matched simulations with and without dealers
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from levabm import gjr, stylized  # noqa: E402
from levabm.simulation import Params, simulate  # noqa: E402

SEEDS = list(range(1, 51))                  # experiment seeds of H1 and H2
BOOKS = {"none": None, "put": "put", "call": "call"}
BASE = Params().but(**json.load(open(ROOT / "results" / "calibration.json"))["params"])


# everything H1 and H2 need from one run, so that the analysis never reruns the model
def one_run(job):
    seed, book = job
    run = simulate(BASE.but(kind=BOOKS[book]), seed)
    r = run["r"]
    fit = gjr.fit(r)
    feedback = run["feedback"]
    return {
        "seed": seed,
        "book": book,
        "L": stylized.leverage(r, 1),
        "gamma": fit["gamma"],
        "alpha": fit["alpha"],
        "beta": fit["beta"],
        "converged": fit["converged"],
        "vol_ann": stylized.vol_ann(r),
        "kurtosis": stylized.kurtosis(r),
        "jumps": int(run["jump"].sum()),
        "feedback_mean": float(feedback.mean()),
        "feedback_p90": float(np.percentile(feedback, 90)),
        "feedback_max": float(feedback.max()),
    }


def main():
    t0 = time.time()
    jobs = [(seed, book) for seed in SEEDS for book in BOOKS]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(one_run, jobs))

    columns = list(rows[0])
    with open(ROOT / "results" / "paired_runs.csv", "w") as f:
        f.write(",".join(columns) + "\n")
        for row in rows:
            f.write(",".join(str(row[c]) for c in columns) + "\n")
    print(f"{len(rows)} runs in {time.time() - t0:.0f} s, saved results/paired_runs.csv")


if __name__ == "__main__":
    main()
