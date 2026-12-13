# Written with the help of Claude; checked and tested by the team.
# H3: the price jumps more often when the book is larger (a), and near expiry (b).
# The tests fixed in hypotheses.pdf, Section 6.
# Reads results/h3_runs.csv and results/h3_jumps.csv, writes results/h3.json and figures/fig5_h3.png
# File purpose: Test price jump frequency and expiry concentration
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

NAVY, BLUE, RED, GREY, LINE, PAPER = "#14213D", "#1F4E8C", "#C0392B", "#9AA5B8", "#B9C4D4", "#FBFAF7"
plt.rcParams.update({"font.size": 14, "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY,
                     "ytick.color": NAVY, "axes.edgecolor": LINE, "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), facecolor=PAPER, gridspec_kw={"width_ratios": [1, 1.25]})
for a in ax:
    a.set_facecolor(PAPER)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)

# (a) average number of jump days per run for each book size, with its 95% interval
for k, (value, group) in enumerate(runs.groupby("g")):
    m, lo, hi = J_by_g[str(value)]
    ax[0].bar(k, m, width=0.62, color=GREY if value == 0 else BLUE)
    if hi > m:
        ax[0].errorbar(k, m, yerr=[[m - lo], [hi - m]], color=NAVY, capsize=6, lw=2)
    ax[0].text(k, max(hi, m) + 0.12, f"{int((group['J'] > 0).sum())} of {len(group)}",
               ha="center", va="bottom", fontsize=12)
ax[0].set_xticks(range(len(J_by_g)), ["0\n(no dealers)"] + [f"{float(v):.2f}" for v in list(J_by_g)[1:]])
ax[0].set_xlabel("size of the dealers' put book g")
ax[0].set_ylabel("jump days in one run (mean)")
ax[0].set_ylim(0, 4.8)
ax[0].set_title("(a) larger book, more jumps\nlabels: runs with at least one jump", fontsize=14, loc="left")

# (b) for each run with jumps, the share of its jumps on each day of the 21-day cycle, averaged over runs:
# every run counts the same, as in the test, so the red bars add up to the mean share s from part (b)
days = np.arange(2, 22)
with_jumps = test_runs[test_runs["J"] > 0]
day_share = np.zeros(len(days))
for r in with_jumps.itertuples():
    own = jumps[(jumps["g"] == r.g) & (jumps["seed"] == r.seed)]["day_of_cycle"].to_numpy()
    day_share += np.array([np.mean(own == d) for d in days]) / len(with_jumps)
ax[1].bar(days, 100 * day_share, width=0.75, color=[RED if d >= 17 else BLUE for d in days])
ax[1].axhline(100 / 20, color=NAVY, ls="--", lw=1.4)
ax[1].text(2.6, 100 / 20 + 0.9, "if jumps fell on random days", fontsize=12)
ax[1].text(19, 100 * day_share.max() + 0.6,
           f"last week: {day_share[days >= 17].sum():.0%} of a run's jumps\n(random days: {S0:.0%})",
           ha="center", va="bottom", fontsize=13, fontweight="bold", color=RED)
ax[1].set_xticks([2, 5, 10, 15, 17, 21])
ax[1].set_xlim(1.2, 21.8)
ax[1].set_ylim(0, 100 * day_share.max() * 1.35)
ax[1].set_xlabel("day of the 21-day option cycle (day 21 = expiry)")
ax[1].set_ylabel("share of a run's jumps, %")
ax[1].set_title(f"(b) jumps pile up just before expiry\nred: the last five days; {len(with_jumps)} runs with jumps",
                fontsize=14, loc="left")

fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig5_h3.png", dpi=200, facecolor=PAPER)
print("saved figures/fig5_h3.png")
