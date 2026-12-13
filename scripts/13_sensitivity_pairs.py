# Written with the help of Claude; checked and tested by the team.
# Figure 9, descriptive: every pair of the sensitivity analysis of H1, one dot per pair of markets.
# Shows which pairs have d >= 0 (the dealers did not make the leverage effect stronger) and how close they are to zero.
# Reads results/sensitivity_runs.csv (from 10_sensitivity.py), writes figures/fig9_sensitivity_pairs.png
# File purpose: Plot all matched sensitivity runs
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
runs = pd.read_csv(ROOT / "results" / "sensitivity_runs.csv")
L = runs.pivot_table(index=["setting", "seed"], columns="book", values="L").reset_index()
L["d"] = L["put"] - L["none"]

SETTINGS = {"h x 0.25": "herding h × 0.25", "h x 0.5": "herding h × 0.5", "h x 1": "herding h × 1",
            "h x 2": "herding h × 2", "h x 4": "herding h × 4",
            "strike 5% OTM": "put strike 5% below", "strike 15% OTM": "put strike 15% below"}
NAVY, RED, LINE, PAPER = "#14213D", "#C0392B", "#B9C4D4", "#FBFAF7"
plt.rcParams.update({"font.size": 15, "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY,
                     "ytick.color": NAVY, "axes.edgecolor": LINE, "mathtext.fontset": "cm"})
jitter = np.random.default_rng(1)          # spreads the dots up and down so they do not overlap

fig, ax = plt.subplots(figsize=(13, 6.5), facecolor=PAPER)
ax.set_facecolor(PAPER)
for row, setting in enumerate(SETTINGS):
    d = L[L["setting"] == setting]["d"].to_numpy()
    y = row + jitter.uniform(-0.18, 0.18, len(d))
    below = d < 0
    ax.scatter(d[below], y[below], s=55, color=RED, alpha=0.75, zorder=3)
    ax.scatter(d[~below], y[~below], s=160, facecolor="white", edgecolor=NAVY, lw=2.5, zorder=4)
    ax.text(0.045, row, f"{int(below.sum())} of {len(d)} below zero", va="center", fontsize=14)
    print(f"{setting:15s} pairs with d >= 0: {np.round(d[~below], 4).tolist()}")
ax.axvline(0, color=NAVY, lw=2)
ax.set_yticks(range(len(SETTINGS)), list(SETTINGS.values()))
ax.set_ylim(6.6, -1.1)
ax.set_xlim(-0.12, 0.075)
n_up = int((L["d"] >= 0).sum())
ax.text(-0.118, -0.9, "red: dealers made the leverage effect stronger", color=RED, fontsize=14)
ax.text(-0.118, -0.5, f"white: the {n_up} pairs where they did not (all close to zero)", fontsize=14)
ax.set_xlabel(r"$d = L^{\mathrm{put}} - L^{\mathrm{none}}$ in one pair of markets")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig9_sensitivity_pairs.png", dpi=200, facecolor=PAPER)
print("saved figures/fig9_sensitivity_pairs.png")
