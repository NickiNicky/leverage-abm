# Written with the help of Claude; checked and tested by the team.
# The Holm correction over the three hypotheses (hypotheses.pdf, Section 3), alpha = 0.05.
# Reads results/h1.json, h2.json, h3.json, writes results/summary.json
# File purpose: Apply Holm correction across the three hypotheses
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.05


def load(name):
    return json.load(open(ROOT / "results" / f"{name}.json"))


h1, h2, h3 = load("h1"), load("h2"), load("h3")
p = {"H1": h1["sign_test_p"], "H2": h2["p_h2"], "H3": h3["p_h3"]}

# Holm: sort the p-values; the k-th smallest is compared with alpha / (3 - k), k = 0, 1, 2;
# stop at the first one that fails, and every hypothesis after it is not rejected either
order = sorted(p, key=p.get)
supported, still_testing = {}, True
for k, name in enumerate(order):
    threshold = ALPHA / (len(p) - k)
    still_testing = still_testing and p[name] <= threshold
    supported[name] = {"p": p[name], "threshold": threshold, "supported": still_testing}

summary = {
    "alpha": ALPHA,
    "holm": supported,
    "share_of_sp500_leverage_from_dealers": h1["median_d"] / h1["sp500_L"],
}
with open(ROOT / "results" / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

for name in ["H1", "H2", "H3"]:
    s = supported[name]
    print(f"{name}: p = {s['p']:.2g}, Holm threshold {s['threshold']:.4f}, supported: {s['supported']}")
print(f"dealers explain {summary['share_of_sp500_leverage_from_dealers']:.0%} of the S&P 500 leverage effect "
      "(median paired difference of L divided by L of the S&P 500; a description, not a test)")
