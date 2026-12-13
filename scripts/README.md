# Analysis scripts

Numbered scripts for generating the results and figures. Run them in order as described in the main README.

<!-- folder-file-index:start -->
## Files

- [00_download_data.py](00_download_data.py) — Download daily S&P 500 prices
- [01_real_facts.py](01_real_facts.py) — Calculate S&P 500 return statistics
- [02_calibrate.py](02_calibrate.py) — Calibrate the market model by simulated moments
- [03_calibration_figure.py](03_calibration_figure.py) — Plot the model calibration against S&P 500 data
- [04_paired_runs.py](04_paired_runs.py) — Run matched simulations with and without dealers
- [05_test_h1.py](05_test_h1.py) — Test the leverage effect of short put hedging
- [06_test_h2.py](06_test_h2.py) — Compare volatility asymmetry under puts and calls
- [07_h3_runs.py](07_h3_runs.py) — Simulate price jumps across dealer book sizes
- [08_test_h3.py](08_test_h3.py) — Test price jump frequency and expiry concentration
- [09_holm.py](09_holm.py) — Apply Holm correction across the three hypotheses
- [10_sensitivity.py](10_sensitivity.py) — Test sensitivity to herding and put strikes
- [11_mechanism_figure.py](11_mechanism_figure.py) — Plot hedging feedback near the put strike
- [12_mirror_figure.py](12_mirror_figure.py) — Plot next-day movements under put and call hedging
- [13_sensitivity_pairs.py](13_sensitivity_pairs.py) — Plot all matched sensitivity runs
<!-- folder-file-index:end -->
