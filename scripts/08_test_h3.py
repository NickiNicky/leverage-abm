# Written with the help of Claude (Anthropic), an AI assistant; checked and run by the authors (README, "Use of AI").
# H3: the price jumps more often when the book is larger (a), and near expiry (b).
# The tests fixed in hypotheses.pdf, Section 6.
# Reads results/h3_runs.csv and results/h3_jumps.csv, writes results/h3.json and figures/fig5_h3.png
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
runs = pd.read_csv(ROOT / "results" / "h3_runs.csv")
jumps = pd.read_csv(ROOT / "results" / "h3_jumps.csv")
S0 = 549 / 2190            # share of eligible days in the last week of a cycle, from the calendar
N_RESAMPLES = 10_000
rng = np.random.default_rng(0)

test_runs = runs[runs["g"] > 0]                  # g = 0 is only a control on the figure
g, J = test_runs["g"].to_numpy(), test_runs["J"].to_numpy()


def spearman(x, y):
    return stats.spearmanr(x, y).statistic


# part (a): Spearman's rho between g and J, p-value by shuffling J
rho = spearman(g, J)
shuffled = np.array([spearman(g, rng.permutation(J)) for _ in range(N_RESAMPLES)])
p_a = (np.sum(shuffled >= rho) + 1) / (N_RESAMPLES + 1)
idx = rng.integers(0, len(J), size=(N_RESAMPLES, len(J)))
rho_boot = np.array([spearman(g[i], J[i]) for i in idx])


# mean of J for each g with a 95% t-interval (all zeros give a zero-width interval)
def mean_ci(x):
    if np.std(x) == 0:
        return [float(x.mean())] * 3
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    return [float(x.mean()), float(lo), float(hi)]


J_by_g = {str(value): mean_ci(group["J"].to_numpy()) for value, group in runs.groupby("g")}


# part (b): for each run with jumps, the share s_i of its jumps in the last five days
def share_test(table):
    with_jumps = table[table["J"] > 0]
    s = (with_jumps["J_last_week"] / with_jumps["J"]).to_numpy()
    if len(s) < 20:                     # fixed in advance: fewer than 20 runs, no test
        return None
    lo, hi = stats.t.interval(0.95, len(s) - 1, loc=s.mean(), scale=stats.sem(s))
    return {"n_runs": len(s), "mean_s": float(s.mean()), "ci95": [float(lo), float(hi)],
            "times_s0": float(s.mean() / S0),
            "t": float(stats.ttest_1samp(s - S0, 0.0, alternative="greater").statistic),
            "p": float(stats.ttest_1samp(s - S0, 0.0, alternative="greater").pvalue)}


part_b = share_test(test_runs)
p_b = part_b["p"] if part_b else 1.0
p_h3 = max(p_a, p_b)

# check: the same test counting only jumps that are also found with 200 steps
confirmed = jumps[(jumps["g"] > 0) & jumps["also_with_200"]]
recount = test_runs.copy()
recount["J"] = [int(((confirmed["g"] == r.g) & (confirmed["seed"] == r.seed)).sum()) for r in recount.itertuples()]
recount["J_last_week"] = [int(((confirmed["g"] == r.g) & (confirmed["seed"] == r.seed)
                              & (confirmed["days_to_expiry"] <= 5)).sum()) for r in recount.itertuples()]
part_b_200 = share_test(recount)

last_week = jumps["days_to_expiry"] <= 5
out = {
    "part_a": {"rho": float(rho), "rho_ci95": [float(v) for v in np.percentile(rho_boot, [2.5, 97.5])],
               "p": float(p_a), "mean_J_by_g": J_by_g},
    "part_b": part_b,
    "p_h3": float(p_h3),
    "s0": S0,
    "share_last_week_by_g": {str(v): float(grp["days_to_expiry"].le(5).mean())
                             for v, grp in jumps.groupby("g")},
    "jump_dates_check": {"jumps": len(jumps),
                         "same_with_100_steps": int(jumps["also_with_100"].sum()),
                         "same_with_200_steps": int(jumps["also_with_200"].sum()),
                         "part_b_with_200_steps": part_b_200},
    "description": {"downward_jumps": int((jumps["direction"] < 0).sum()),
                    "upward_jumps": int((jumps["direction"] > 0).sum()),
                    "median_sigma_hat_before": float(jumps["sigma_hat_before"].median()),
                    "median_abs_jump": float(jumps["r"].abs().median()),
                    "abs_r_roll_days_by_g": runs.groupby("g")["abs_r_roll_days"].mean().dropna().to_dict(),
                    "abs_r_other_days_by_g": runs.groupby("g")["abs_r_other_days"].mean().to_dict()},
}
with open(ROOT / "results" / "h3.json", "w") as f:
    json.dump(out, f, indent=2)

print(f"(a) Spearman rho = {rho:.3f}, 95% CI {np.round(out['part_a']['rho_ci95'], 3)}, permutation p = {p_a:.2g}")
print("    mean J by g [mean, lo, hi]:", {k: np.round(v, 2).tolist() for k, v in J_by_g.items()})
print(f"(b) {part_b}")
print(f"p_H3 = max = {p_h3:.2g}")
print("jump dates check:", out["jump_dates_check"])
print("description:", out["description"])

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, (value, group) in enumerate(runs.groupby("g")):
    color = "grey" if value == 0 else "C0"
    x = k + rng.uniform(-0.15, 0.15, len(group))
    ax[0].scatter(x, group["J"], s=8, color=color, alpha=0.5)
    m, lo, hi = J_by_g[str(value)]
    ax[0].errorbar(k + 0.3, m, yerr=[[m - lo], [hi - m]], fmt="o", color="C3", capsize=4)
ax[0].set_xticks(range(len(J_by_g)), [f"{float(v):.2f}" for v in J_by_g])
ax[0].set_xlabel("book size g (0 = control, not in the test)")
ax[0].set_ylabel("jump days J in one run")
ax[0].set_title(rf"(a) More jumps with a larger book: $\rho$ = {rho:.2f}")

days = np.arange(2, 22)
counts = [int((jumps["day_of_cycle"] == d).sum()) for d in days]
ax[1].bar(days, counts, color=["C3" if d >= 17 else "C0" for d in days])
ax[1].axhline(len(jumps) / 20, color="k", ls="--", lw=0.8, label="if jumps were on random days")
ax[1].set_xticks([2, 5, 10, 15, 17, 21])
ax[1].set_xlabel("day of the 21-day option cycle (day 1 = roll, no jumps)")
ax[1].set_ylabel("jumps, all runs")
ax[1].set_title(f"(b) {last_week.mean():.0%} of jumps in the last week (red), {S0:.0%} expected")
ax[1].legend(fontsize=8)

fig.suptitle("Figure 5. H3: price jumps of the short put book", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig5_h3.png", dpi=150)
print("saved figures/fig5_h3.png")
