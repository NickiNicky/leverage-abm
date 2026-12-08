# H1: short out-of-the-money puts make the leverage effect L = Corr(r_t, |r_{t+1}|) stronger.
# The tests fixed in hypotheses.pdf, Section 4.
# Reads results/paired_runs.csv, writes results/h1.json and figures/fig3_h1.png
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

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(d, bins=15, color="C0", alpha=0.7)
ax[0].axvline(0, color="k", lw=0.8)
ax[0].axvline(np.median(d), color="C3", lw=1.5, label=f"median {np.median(d):.3f}")
ax[0].set_xlabel(r"$d_i = L^{\mathrm{put}}_i - L^{\mathrm{none}}_i$")
ax[0].set_ylabel("seeds")
ax[0].set_title(f"Paired differences: {negative} of {nonzero} negative")
ax[0].legend(fontsize=8)

lim = [min(L["none"].min(), L["put"].min(), sp500) - 0.02, max(L["none"].max(), L["put"].max()) + 0.02]
ax[1].plot(lim, lim, color="grey", lw=0.8, label="no effect")
ax[1].scatter(L["none"], L["put"], s=15)
ax[1].axhline(sp500, color="C3", ls="--", lw=1, label=f"S&P 500 ({sp500:.3f})")
ax[1].set_xlim(lim)
ax[1].set_ylim(lim)
ax[1].set_xlabel(r"$L$ without dealers")
ax[1].set_ylabel(r"$L$ with short puts (same seed)")
ax[1].set_title("Each point is one seed")
ax[1].legend(fontsize=8)

fig.suptitle(r"Figure 3. H1: leverage effect $L = $Corr$(r_t, |r_{t+1}|)$, " + f"{n} paired seeds", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig3_h1.png", dpi=150)
print("saved figures/fig3_h1.png")
