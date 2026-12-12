# Written with the help of Claude (Anthropic), an AI assistant; checked and run by the authors (README, "Use of AI").
# Daily closes of the S&P 500 index (^GSPC) from Yahoo Finance,
# 3 January 2007 to 31 March 2016, the sample of Lecture 11, Table 5.
# Writes data/sp500_2007_2016.csv; if the file is already there (it is in the repository), does nothing
import sys
from pathlib import Path

import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sp500_2007_2016.csv"
OUT.parent.mkdir(exist_ok=True)

# Yahoo can revise old prices, so the committed file is kept; delete it to download again
if OUT.exists():
    print(f"{OUT.relative_to(ROOT)} is already there, not downloaded again")
    sys.exit(0)

prices = yf.download("^GSPC", start="2007-01-01", end="2016-04-01", auto_adjust=False, progress=False)
if prices.columns.nlevels > 1:                        # newer yfinance versions add a ticker level
    prices.columns = prices.columns.get_level_values(0)
prices = prices[["Close"]].dropna()
prices.index.name = "date"
prices.to_csv(OUT)

print(f"{len(prices)} days, {prices.index[0].date()} to {prices.index[-1].date()} -> {OUT.relative_to(ROOT)}")
