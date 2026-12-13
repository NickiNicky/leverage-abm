# Written with the help of Claude; checked and tested by the team.
# The runs of H3: short puts with five book sizes g (and g = 0 as a control),
# 30 runs each, with different seeds for each g, so that the runs are independent.
# Runs with jumps are repeated with 100 and 200 steps to check the jump dates.
# Reads results/calibration.json, writes results/h3_runs.csv and results/h3_jumps.csv
# File purpose: Simulate price jumps across dealer book sizes
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from levabm.simulation import Params, simulate  # noqa: E402

G_VALUES = [0.0, 0.02, 0.04, 0.07, 0.10, 0.13]      # 0.0 is the control, left out of the test
SEEDS = {g: list(range(3001 + 100 * k, 3031 + 100 * k)) for k, g in enumerate(G_VALUES)}
BASE = Params().but(kind="put", **json.load(open(ROOT / "results" / "calibration.json"))["params"])
LAST_WEEK = 16      # day_in_cycle 16..20 are days 17..21 of the cycle, the last five days


def jump_days(run):
    return np.flatnonzero(run["jump"])


def one_run(job):
    g, seed = job
    run = simulate(BASE.but(g=g), seed)
    days = jump_days(run)
    roll = run["roll"].astype(bool)

    # the jump dates must not depend on the number of steps used to follow the branch
    days_100 = days_200 = days
    if len(days) > 0:
        days_100 = jump_days(simulate(BASE.but(g=g, n_steps=100), seed))
        days_200 = jump_days(simulate(BASE.but(g=g, n_steps=200), seed))

    summary = {
        "g": g, "seed": seed,
        "J": len(days),
        "J_last_week": int(np.sum(run["day_in_cycle"][days] >= LAST_WEEK)),
        "same_dates_100": bool(np.array_equal(days, days_100)),
        "same_dates_200": bool(np.array_equal(days, days_200)),
        # moves on roll days are reported separately (no roll days when g = 0)
        "abs_r_roll_days": float(np.abs(run["r"][roll]).mean()) if roll.any() else float("nan"),
        "abs_r_other_days": float(np.abs(run["r"][~roll]).mean()),
    }
    # one row per jump, for the description: when it happened and what sigma_hat was just before
    jumps = [{"g": g, "seed": seed, "day": int(d),
              "day_of_cycle": int(run["day_in_cycle"][d]) + 1,
              "days_to_expiry": 21 - int(run["day_in_cycle"][d]),
              "sigma_hat_before": float(run["sigma_hat"][d - 1]) if d > 0 else float("nan"),
              "direction": int(run["jump_dir"][d]),
              "r": float(run["r"][d]),
              "also_with_100": bool(d in days_100), "also_with_200": bool(d in days_200)} for d in days]
    return summary, jumps


def write_csv(path, rows, columns):
    with open(path, "w") as f:
        f.write(",".join(columns) + "\n")
        for row in rows:
            f.write(",".join(str(row[c]) for c in columns) + "\n")


def main():
    t0 = time.time()
    jobs = [(g, seed) for g in G_VALUES for seed in SEEDS[g]]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(one_run, jobs))

    runs = [summary for summary, _ in results]
    jumps = [jump for _, run_jumps in results for jump in run_jumps]
    write_csv(ROOT / "results" / "h3_runs.csv", runs, list(runs[0]))
    write_csv(ROOT / "results" / "h3_jumps.csv", jumps,
              list(jumps[0]))
    print(f"{len(runs)} runs, {len(jumps)} jumps in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
