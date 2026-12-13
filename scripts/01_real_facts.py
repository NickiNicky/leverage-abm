# Written with the help of Claude; checked and tested by the team.
# Stylized facts of the S&P 500: the calibration targets and the benchmark for H1.
# Reads data/sp500_2007_2016.csv, writes results/real_facts.json and figures/fig1_real_facts.png
# File purpose: Calculate S&P 500 return statistics
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from levabm import stylized  # noqa: E402

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "figures").mkdir(exist_ok=True)

close = pd.read_csv(ROOT / "data" / "sp500_2007_2016.csv", index_col="date", parse_dates=True)["Close"]
r = np.diff(np.log(close.values))

facts = stylized.summary(r)
facts["n_returns"] = len(r)
facts["first_day"] = str(close.index[0].date())
facts["last_day"] = str(close.index[-1].date())
with open(ROOT / "results" / "real_facts.json", "w") as f:
    json.dump(facts, f, indent=2)

lecture = {"kurtosis": 12.3, "acf1": -0.105, "acf_abs1": 0.258, "acf_abs5": 0.380, "acf_abs20": 0.261,
           "leverage": -0.134, "vol_ann": 0.217}
print(f"{'':12s}{'ours':>10s}{'lecture':>10s}")
for key, value in lecture.items():
    print(f"{key:12s}{facts[key]:10.3f}{value:10.3f}")
print(f"{len(r)} returns, {facts['first_day']} to {facts['last_day']}")

lags = np.arange(1, 61)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(close.index[1:], r, lw=0.5)
ax[0].set_title("Daily log returns")
ax[1].bar(lags, [stylized.acf(r, k) for k in lags], color="C0", alpha=0.6, label=r"Corr$(r_t, r_{t+k})$")
ax[1].plot(lags, [stylized.acf_abs(r, k) for k in lags], "C1", label=r"Corr$(|r_t|, |r_{t+k}|)$")
ax[1].axhline(0, color="grey", lw=0.6)
ax[1].set_xlabel("lag k, days")
ax[1].legend(fontsize=8)
ax[1].set_title("No linear predictability, but clustering")
ax[2].bar(lags[:20], [stylized.leverage(r, k) for k in lags[:20]], color="C3")
ax[2].axhline(0, color="grey", lw=0.6)
ax[2].set_xlabel("lag k, days")
ax[2].set_title(r"Leverage: Corr$(r_t, |r_{t+k}|)$")
ax[2].xaxis.set_major_locator(MaxNLocator(integer=True))
fig.suptitle(f"Figure 1. S&P 500, daily, {facts['first_day']} to {facts['last_day']}, {len(r)} returns", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig1_real_facts.png", dpi=150)
print("saved figures/fig1_real_facts.png")
