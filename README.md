# Where Does the Leverage Effect Come From? Option Dealers in an Agent-Based Market Model

Final project of the Financial Mathematics course (HSE, December 2026).
Authors: **Nikolay Ushin** and **Alexia Foks**.

## The question

Stock prices are more volatile after they fall than after they rise: the *leverage effect*.
We ask how much of it can come from option dealers who are short out-of-the-money puts and hedge
them by delta. Near the put strike their gamma is large, so they sell into a falling market and
make it fall further (Lecture 11, Section 11.9; Frey and Stremme 1997).
We build a market of herding traders, fundamentalists, chartists, noise traders and option dealers,
calibrate it to the S&P 500 in 2007–2016 and test three hypotheses that were fixed before any
experiment: [`hypotheses/hypotheses.pdf`](hypotheses/hypotheses.pdf).

## Results

| | claim | test | p-value | Holm |
|---|---|---|---|---|
| H1 | short puts make the leverage effect stronger | sign test, 50 paired seeds: 49 of 50 negative | 4.5e-14 | supported |
| H2 | puts shift the GJR-GARCH asymmetry γ up, calls shift it down | two paired t-tests (intersection-union), 48 seeds | 9.3e-19 | supported |
| H3 | the price jumps more often with a larger book (a) and near expiry (b) | Spearman with permutations; one-sample t-test | 1e-4 | supported |

The dealers explain about 23% of the leverage effect of the S&P 500 (median paired difference of
Corr(r_t, |r_{t+1}|) is −0.032, against −0.135 for the S&P 500). H1 holds for every herding rate
and strike of the sensitivity analysis. Details and confidence intervals: `results/*.json`,
figures: `figures/`.

## The repository

```
hypotheses/   pre-registered hypotheses (LaTeX and PDF), with Amendment 1
src/levabm/   the model
  bs.py           Black–Scholes delta and gamma with r = 0 (Lecture 7)
  agents.py       herding crowd (Kirman, Lecture 11), fundamentalists, chartists, noise, dealers
  market.py       market clearing with hedging feedback; follows the branch, finds jumps
  simulation.py   one run of the market; parameters in Params
  stylized.py     stylized facts of returns
  gjr.py          GJR-GARCH(1,1) by maximum likelihood (a model outside the course)
tests/        40 tests of the model (pytest)
scripts/      every number and figure, run in order 00 to 13
data/         S&P 500 closing prices, 2007-01-03 to 2016-03-31 (Yahoo Finance)
results/      outputs of the scripts (json and csv)
figures/      figures 1–9
notebooks/    run_in_colab.ipynb: the whole pipeline in Google Colab
```

| script | what it does | time |
|---|---|---|
| `00_download_data.py` | downloads the data (only if `data/` has no file) | |
| `01_real_facts.py` | stylized facts of the S&P 500, Figure 1 | seconds |
| `02_calibrate.py` | calibration by simulated moments | ~45 min |
| `03_calibration_figure.py` | calibrated model vs the S&P 500, Figure 2 | seconds |
| `04_paired_runs.py` | runs of H1 and H2: 50 seeds × 3 books | ~1 min |
| `05_test_h1.py` | tests of H1, Figure 3 | seconds |
| `06_test_h2.py` | tests of H2, Figure 4 | seconds |
| `07_h3_runs.py` | runs of H3: 6 book sizes × 30 seeds | ~2 min |
| `08_test_h3.py` | tests of H3, Figure 5 | seconds |
| `09_holm.py` | Holm correction over H1–H3 | seconds |
| `10_sensitivity.py` | sensitivity of H1 to herding and strike, Figure 6 | ~2 min |
| `11_mechanism_figure.py` | the mechanism, Figure 7 | ~1 min |
| `12_mirror_figure.py` | extra move tomorrow with puts and with calls, by today's return, Figure 8 | ~1 min |
| `13_sensitivity_pairs.py` | every pair of the sensitivity analysis, Figure 9 | seconds |

## How to reproduce

```bash
pip install -r requirements.txt
pytest -q
python scripts/01_real_facts.py
python scripts/02_calibrate.py      # optional: its result is in results/calibration.json
python scripts/03_calibration_figure.py
# ... and so on to scripts/13_sensitivity_pairs.py
```

Or open `notebooks/run_in_colab.ipynb` in Google Colab and run all cells (about 5 minutes; the
notebook checks the calibration instead of redoing it).

All runs use fixed seeds, so the results are the same on every computer:
calibration seeds 900000+, H1 and H2 seeds 1–50, H3 seeds 3001–3530, sensitivity seeds 5001–5030.
The model is calibrated on its own seeds, never on the seeds of the experiments.

## Use of AI

The code in this repository was written with the help of an AI assistant, Claude (Anthropic).
We discussed the model, the hypotheses and the tests with it; it helped us write the first
versions of the modules, tests and scripts, and explained some of the code blocks.
We checked the code against the lectures, ran the tests and every script, and changed what we
did not agree with.

## References

The papers we use are listed in the hypotheses document and in the report.

## Folder guides

- [Input data](data/README.md)
- [Simulation figures](figures/README.md)
- [Research hypotheses](hypotheses/README.md)
- [Colab notebook](notebooks/README.md)
- [Simulation results](results/README.md)
- [Analysis scripts](scripts/README.md)
- [Market model](src/levabm/README.md)
- [Model tests](tests/README.md)
