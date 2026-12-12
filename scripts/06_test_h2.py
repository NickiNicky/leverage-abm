# Written with the help of Claude (Anthropic), an AI assistant; checked and run by the authors (README, "Use of AI").
# H2: compared with no dealers, short puts shift the asymmetry gamma of GJR-GARCH up
# and short calls shift it down. The tests fixed in hypotheses.pdf, Section 5.
# Reads results/paired_runs.csv, writes results/h2.json and figures/fig4_h2.png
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

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].boxplot([gamma["none"], gamma["put"], gamma["call"]], showfliers=True)
ax[0].set_xticks([1, 2, 3], ["no dealers", "short puts", "short calls"])
ax[0].axhline(0, color="grey", lw=0.8)
ax[0].set_ylabel(r"$\hat\gamma$ of GJR-GARCH")
ax[0].set_title(r"Asymmetry $\hat\gamma$ by book, " + f"{len(u)} seeds")

for i, (name, x) in enumerate([("u = put - none", u), ("v = call - none", v), ("call - put", w)]):
    e = effect(x)
    ax[1].errorbar(e["mean"], i, xerr=[[e["mean"] - e["ci95"][0]], [e["ci95"][1] - e["mean"]]],
                   fmt="o", color=f"C{i}", capsize=4)
ax[1].axvline(0, color="grey", lw=0.8)
ax[1].set_yticks([0, 1, 2], ["u = put − none", "v = call − none", "call − put"])
ax[1].invert_yaxis()
ax[1].set_xlabel(r"mean paired difference of $\hat\gamma$, 95% CI")
ax[1].set_title("Paired differences (same shocks)")

fig.suptitle("Figure 4. H2: the call book turns the asymmetry around", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig4_h2.png", dpi=150)
print("saved figures/fig4_h2.png")
