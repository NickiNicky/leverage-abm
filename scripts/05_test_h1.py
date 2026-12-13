# Written with the help of Claude; checked and tested by the team.
# H1: short out-of-the-money puts make the leverage effect L = Corr(r_t, |r_{t+1}|) stronger.
# The tests fixed in hypotheses.pdf, Section 4.
# Reads results/paired_runs.csv, writes results/h1.json and figures/fig3_h1.png
# File purpose: Test the leverage effect of short put hedging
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
L = runs.pivot(index="seed", columns="book", values="L")
d = (L["put"] - L["none"]).to_numpy()      # one paired difference per seed
n = len(d)
sp500 = json.load(open(ROOT / "results" / "real_facts.json"))["leverage"]

# main test: one-sided sign test, under H0 the number of negative d is Binomial(n, 1/2)
negative = int(np.sum(d < 0))
nonzero = int(np.sum(d != 0))
sign = stats.binomtest(negative, nonzero, 0.5, alternative="greater")

# supporting test, outside Holm: Wilcoxon signed-rank, and the symmetry it needs
wilcoxon = stats.wilcoxon(d, alternative="less")
skewness = float(stats.skew(d))

# effect size: median of d with a bootstrap 95% interval, share of negative d with Clopper-Pearson
rng = np.random.default_rng(0)
medians = np.median(rng.choice(d, size=(10_000, n), replace=True), axis=1)
share_ci = sign.proportion_ci(confidence_level=0.95, method="exact")

out = {
    "n_seeds": n,
    "negative": negative,
    "sign_test_p": float(sign.pvalue),
    "wilcoxon_p": float(wilcoxon.pvalue),
    "skewness_of_d": skewness,
    "median_d": float(np.median(d)),
    "median_d_ci95": [float(v) for v in np.percentile(medians, [2.5, 97.5])],
    "share_negative": negative / nonzero,
    "share_negative_ci95": [float(share_ci.low), float(share_ci.high)],
    "mean_L": {book: float(L[book].mean()) for book in ["none", "put", "call"]},
    "median_L": {book: float(L[book].median()) for book in ["none", "put", "call"]},
    "sp500_L": sp500,
}
with open(ROOT / "results" / "h1.json", "w") as f:
    json.dump(out, f, indent=2)

print(f"negative differences: {negative} of {nonzero}, sign test p = {sign.pvalue:.2g}")
print(f"Wilcoxon p = {wilcoxon.pvalue:.2g} (supporting), skewness of d = {skewness:.2f}")
print(f"median d = {out['median_d']:.4f}, 95% CI {np.round(out['median_d_ci95'], 4)}")
print(f"share negative = {out['share_negative']:.2f}, 95% CI {np.round(out['share_negative_ci95'], 2)}")
print("median L:", {k: round(v, 4) for k, v in out["median_L"].items()}, f" S&P 500: {sp500:.4f}")

# Figure 3: one row per market, its L without dealers (blue) and with short puts (red), the same shocks
NAVY, BLUE, RED, GREY, PAPER = "#14213D", "#1F4E8C", "#C0392B", "#B9C4D4", "#FBFAF7"
plt.rcParams.update({"font.size": 15, "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY,
                     "ytick.color": NAVY, "axes.edgecolor": GREY, "mathtext.fontset": "cm"})
rows = L.sort_values("none")                       # markets ordered by L without dealers
y = np.arange(1, n + 1)
fig, ax = plt.subplots(figsize=(9, 8.6), facecolor=PAPER)
ax.set_facecolor(PAPER)
ax.axvline(0, color=NAVY, lw=1.5)
ax.axvline(sp500, color="#6B7280", lw=1.5, ls="--")
ax.text(sp500 + 0.003, n + 1.2, f"S&P 500: {sp500:.3f}".replace("-", "−"), color="#4A5568", fontsize=14, va="bottom")
ax.hlines(y, rows["none"], rows["put"], color=GREY, lw=1.5)
ax.scatter(rows["none"], y, s=46, color=BLUE, zorder=3, label="without dealers")
ax.scatter(rows["put"], y, s=46, color=RED, zorder=3, label="with dealers (short puts)")
ax.set_ylim(0, n + 3)
ax.set_yticks([1, 10, 20, 30, 40, 50])
ax.set_ylabel("market (seed); both runs get the same shocks", fontsize=14)
ax.set_xlabel(r"leverage effect  $L=\mathrm{Corr}(r_t,\,|r_{t+1}|)$", fontsize=15)
ax.legend(loc="lower right", fontsize=14, frameon=True, facecolor=PAPER, edgecolor=GREY)
ax.text(0.99, 0.12, f"red left of blue: {negative} of {nonzero}", transform=ax.transAxes, ha="right",
        fontsize=14, fontweight="bold", bbox=dict(facecolor=PAPER, edgecolor="none", pad=2))
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig3_h1.png", dpi=200, facecolor=PAPER)
print("saved figures/fig3_h1.png")
