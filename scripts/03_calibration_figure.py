# Written with the help of Claude; checked and tested by the team.
# Figure 2: the calibrated model next to the S&P 500 (the stylized facts it reproduces).
# Uses the calibration seeds only, never the experiment seeds.
# Reads results/calibration.json and the data, writes figures/fig2_calibration.png
# File purpose: Plot the model calibration against S&P 500 data
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from levabm import stylized  # noqa: E402
from levabm.simulation import Params, simulate  # noqa: E402

cal = json.load(open(ROOT / "results" / "calibration.json"))
params = Params().but(**cal["params"])
runs = [simulate(params, seed)["r"] for seed in cal["fit_seeds"]]

close = pd.read_csv(ROOT / "data" / "sp500_2007_2016.csv", index_col="date", parse_dates=True)["Close"]
real = np.diff(np.log(close.values))

lags = np.arange(1, 61)
acf_model = np.array([[stylized.acf_abs(r, k) for k in lags] for r in runs])
acf_real = [stylized.acf_abs(real, k) for k in lags]


# returns divided by their own standard deviation, so the two tails can be compared
def standardised(r):
    return (r - r.mean()) / r.std()


fig, ax = plt.subplots(2, 2, figsize=(12, 7))
top = 1.05 * max(np.abs(real).max(), np.abs(runs[0]).max())

ax[0, 0].plot(real, lw=0.5)
ax[0, 0].set_title("S&P 500 daily log returns")
ax[0, 1].plot(runs[0], lw=0.5, color="C1")
ax[0, 1].set_title(f"Model, one run (seed {cal['fit_seeds'][0]})")
for a in ax[0]:
    a.set_ylim(-top, top)
    a.set_xlabel("day")

ax[1, 0].fill_between(lags, *np.percentile(acf_model, [5, 95], axis=0), color="C1", alpha=0.25,
                      label="model, 5-95% of runs")
ax[1, 0].plot(lags, acf_model.mean(axis=0), "C1", label="model, mean")
ax[1, 0].plot(lags, acf_real, "C0", label="S&P 500")
ax[1, 0].axhline(0, color="grey", lw=0.6)
ax[1, 0].set_xlabel("lag k, days")
ax[1, 0].set_title(r"Volatility clustering: Corr$(|r_t|, |r_{t+k}|)$")
ax[1, 0].legend(fontsize=8)

bins = np.linspace(-8, 8, 81)
x = 0.5 * (bins[1:] + bins[:-1])
ax[1, 1].semilogy(x, np.histogram(standardised(real), bins, density=True)[0], "C0.", label="S&P 500")
pooled = np.concatenate([standardised(r) for r in runs])
ax[1, 1].semilogy(x, np.histogram(pooled, bins, density=True)[0], "C1.", label="model, all runs")
ax[1, 1].semilogy(x, norm.pdf(x), "k--", lw=0.8, label="normal")
ax[1, 1].set_ylim(1e-5, 1)
ax[1, 1].set_xlabel("return / its standard deviation")
ax[1, 1].set_title("Fat tails (log scale)")
ax[1, 1].legend(fontsize=8)

fig.suptitle(f"Figure 2. Calibrated model ({len(runs)} calibration runs) and the S&P 500", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig2_calibration.png", dpi=150)
print("saved figures/fig2_calibration.png")
