# Written with the help of Claude; checked and tested by the team.
# H2: compared with no dealers, short puts shift the asymmetry gamma of GJR-GARCH up
# and short calls shift it down. The tests fixed in hypotheses.pdf, Section 5.
# Reads results/paired_runs.csv, writes results/h2.json and figures/fig4_h2.png
# File purpose: Compare volatility asymmetry under puts and calls
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
runs = pd.read_csv(ROOT / "results" / "paired_runs.csv")

# failed fits: a seed is dropped if the fit failed for any of its three runs
ok = runs.groupby("seed")["converged"].all()
dropped = [int(s) for s in ok.index[~ok]]
runs = runs[runs["seed"].isin(ok.index[ok])]
gamma = runs.pivot(index="seed", columns="book", values="gamma")
L = runs.pivot(index="seed", columns="book", values="L")

u = (gamma["put"] - gamma["none"]).to_numpy()
v = (gamma["call"] - gamma["none"]).to_numpy()
w = (gamma["call"] - gamma["put"]).to_numpy()


# mean with a 95% t-interval and Cohen's d_z = mean / standard deviation
def effect(x):
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    return {"mean": float(x.mean()), "ci95": [float(lo), float(hi)], "d_z": float(x.mean() / x.std(ddof=1))}


# the two one-sided paired t-tests; H2 needs both (intersection-union test, Berger 1982)
test_u = stats.ttest_1samp(u, 0.0, alternative="greater")
test_v = stats.ttest_1samp(v, 0.0, alternative="less")
p_u, p_v = test_u.pvalue, test_v.pvalue
p_h2 = max(p_u, p_v)

# supporting result, outside Holm: the same comparisons for L
p_L_put = stats.ttest_1samp((L["put"] - L["none"]).to_numpy(), 0.0, alternative="less").pvalue
p_L_call = stats.ttest_1samp((L["call"] - L["none"]).to_numpy(), 0.0, alternative="greater").pvalue

# how comparable the two books were: the feedback strength g0 * S * Gamma over each run
feedback = runs[runs["book"] != "none"].groupby("book")[["feedback_mean", "feedback_p90", "feedback_max"]].median()

out = {
    "n_seeds": len(u),
    "dropped_seeds": dropped,
    "p_u": float(p_u),
    "t_u": float(test_u.statistic),
    "p_v": float(p_v),
    "t_v": float(test_v.statistic),
    "p_h2": float(p_h2),
    "shapiro_p": {"u": float(stats.shapiro(u).pvalue), "v": float(stats.shapiro(v).pvalue)},
    "u_put_minus_none": effect(u),
    "v_call_minus_none": effect(v),
    "call_minus_put": effect(w),
    "median_gamma": {book: float(gamma[book].median()) for book in ["none", "put", "call"]},
    "supporting_L": {"p_put_below_none": float(p_L_put), "p_call_above_none": float(p_L_call)},
    "feedback_median_over_runs": feedback.to_dict(orient="index"),
}
with open(ROOT / "results" / "h2.json", "w") as f:
    json.dump(out, f, indent=2)

print(f"seeds: {len(u)}, dropped after failed fits: {dropped}")
print(f"u = put - none:  p = {p_u:.2g}   {np.round(effect(u)['mean'], 4)}, d_z = {effect(u)['d_z']:.2f}")
print(f"v = call - none: p = {p_v:.2g}   {np.round(effect(v)['mean'], 4)}, d_z = {effect(v)['d_z']:.2f}")
print(f"p_H2 = max = {p_h2:.2g}")
print("Shapiro-Wilk (diagnostic only):", {k: round(x, 3) for k, x in out["shapiro_p"].items()})
print("median gamma:", {k: round(x, 4) for k, x in out["median_gamma"].items()})
print(f"supporting L: put below none p = {p_L_put:.2g}, call above none p = {p_L_call:.2g}")
print("feedback g0*S*Gamma, median over runs:\n", feedback.round(3))

# Figure 4: for each market, how much the dealers changed its asymmetry gamma (same market, same shocks):
# short puts minus no dealers (upper row) and short calls minus no dealers (lower row)
NAVY, RED, ORANGE, LINE, PAPER = "#14213D", "#C0392B", "#E08A1E", "#B9C4D4", "#FBFAF7"
plt.rcParams.update({"font.size": 15, "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY,
                     "ytick.color": NAVY, "axes.edgecolor": LINE, "mathtext.fontset": "cm"})
jitter = np.random.default_rng(0)                  # spreads the dots up and down so they do not overlap
fig, ax = plt.subplots(figsize=(12, 5.2), facecolor=PAPER)
ax.set_facecolor(PAPER)
ax.axvline(0, color=NAVY, lw=1.8)
for row, d, color, side in [(1, u, RED, "above"), (0, v, ORANGE, "below")]:
    ax.scatter(d, row + jitter.uniform(-0.18, 0.18, len(d)), s=40, color=color, alpha=0.85, zorder=3)
    e = effect(d)
    ax.errorbar(e["mean"], row, xerr=[[e["mean"] - e["ci95"][0]], [e["ci95"][1] - e["mean"]]],
                fmt="D", ms=11, color=NAVY, capsize=6, lw=2.5, zorder=4)
    count = int(np.sum(d > 0)) if side == "above" else int(np.sum(d < 0))
    ax.text(e["mean"], row + 0.3, f"mean {e['mean']:+.3f}   ({count} of {len(d)} {side} zero)".replace("-", "−"),
            ha="center", va="bottom", fontsize=15, fontweight="bold")
ax.set_yticks([0, 1], ["with short calls\nminus without dealers", "with short puts\nminus without dealers"], fontsize=15)
ax.set_ylim(-0.6, 1.75)
lim = 1.1 * max(np.abs(u).max(), np.abs(v).max())
ax.set_xlim(-lim, lim)
ax.text(-lim * 0.98, 1.62, "← more nervous after rises", fontsize=14, color="#4A5568", va="center")
ax.text(lim * 0.98, 1.62, "more nervous after falls →", fontsize=14, color="#4A5568", ha="right", va="center")
ax.set_xlabel(r"change in asymmetry $\gamma$ caused by the dealers (same market, same shocks)", fontsize=15)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig4_h2.png", dpi=200, facecolor=PAPER)
print("saved figures/fig4_h2.png")
