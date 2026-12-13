# Written with the help of Claude; checked and tested by the team.
# Statistics of a return series (Lecture 11, Section 11.6, Table 5).
# Each one turns a run into a single number, so one run is one observation.
# File purpose: Measure volatility, return tails, and leverage effects
import numpy as np

DAYS_PER_YEAR = 252


def corr(u, v):
    return float(np.corrcoef(u, v)[0, 1])


def vol_ann(r):
    return float(np.std(r) * np.sqrt(DAYS_PER_YEAR))


# Gaussian value 3, as in Table 5
def kurtosis(r):
    z = (r - r.mean()) / r.std()
    return float(np.mean(z**4))


def skewness(r):
    z = (r - r.mean()) / r.std()
    return float(np.mean(z**3))


def acf(r, lag):
    return corr(r[:-lag], r[lag:])


def acf_abs(r, lag):
    return corr(np.abs(r[:-lag]), np.abs(r[lag:]))


# Corr(r_t, |r_{t+lag}|): negative means larger moves after falls
def leverage(r, lag=1):
    return corr(r[:-lag], np.abs(r[lag:]))


# the rows of Tables 5 and 7, plus skewness
def summary(r):
    r = np.asarray(r, dtype=float)
    return {
        "vol_ann": vol_ann(r),
        "kurtosis": kurtosis(r),
        "acf1": acf(r, 1),
        "acf_abs1": acf_abs(r, 1),
        "acf_abs5": acf_abs(r, 5),
        "acf_abs20": acf_abs(r, 20),
        "leverage": leverage(r, 1),
        "skewness": skewness(r),
    }
