# Written with the help of Claude; checked and tested by the team.
# File purpose: Test return statistics and leverage measures
import numpy as np
import pytest

from levabm import stylized


# an independent Gaussian sample: the "Gaussian model" column of Table 5
def test_gaussian_returns_have_no_stylized_facts():
    r = np.random.default_rng(0).normal(0, 0.01, 200_000)
    s = stylized.summary(r)
    assert s["kurtosis"] == pytest.approx(3.0, abs=0.05)
    for key in ("acf1", "acf_abs5", "acf_abs20", "leverage", "skewness"):
        assert s[key] == pytest.approx(0.0, abs=0.02)
    assert s["vol_ann"] == pytest.approx(0.01 * np.sqrt(252), rel=0.01)


# a series where every fall is followed by a big move and every rise by a small one
def test_leverage_is_negative_when_falls_are_followed_by_big_moves():
    rng = np.random.default_rng(1)
    r = np.empty(20_000)
    r[0] = 0.01
    for t in range(1, len(r)):
        size = 0.03 if r[t - 1] < 0 else 0.01
        r[t] = size * rng.choice([-1, 1])
    assert stylized.leverage(r) < -0.5


def test_clustering_shows_in_absolute_returns_only():
    rng = np.random.default_rng(2)
    vol = np.repeat(rng.choice([0.005, 0.03], size=400), 50)      # calm and wild periods
    r = vol * rng.standard_normal(len(vol))
    assert stylized.acf_abs(r, 5) > 0.3
    assert abs(stylized.acf(r, 1)) < 0.05
