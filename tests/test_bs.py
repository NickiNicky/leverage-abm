# Written with the help of Claude (Anthropic), an AI assistant; checked and run by the authors (README, "Use of AI").
import numpy as np
import pytest

from levabm import bs


def test_put_call_parity():
    S, K, tau, sigma = 100.0, 95.0, 0.25, 0.2
    assert bs.price(S, K, tau, sigma, "call") - bs.price(S, K, tau, sigma, "put") == pytest.approx(S - K)
    assert bs.delta(S, K, tau, sigma, "call") - bs.delta(S, K, tau, sigma, "put") == pytest.approx(1.0)


def test_delta_is_the_slope_of_the_price():
    S, K, tau, sigma, h = 100.0, 90.0, 21 / 252, 0.2, 1e-4
    for kind in ("call", "put"):
        slope = (bs.price(S + h, K, tau, sigma, kind) - bs.price(S - h, K, tau, sigma, kind)) / (2 * h)
        assert bs.delta(S, K, tau, sigma, kind) == pytest.approx(slope, rel=1e-6)


def test_s_gamma_is_the_slope_of_delta_in_log_price():
    S, K, tau, sigma, h = 100.0, 90.0, 21 / 252, 0.2, 1e-5
    slope = (bs.delta(S * np.exp(h), K, tau, sigma, "put")
             - bs.delta(S * np.exp(-h), K, tau, sigma, "put")) / (2 * h)
    assert bs.s_gamma(S, K, tau, sigma) == pytest.approx(slope, rel=1e-6)


def test_max_s_gamma_is_the_maximum():
    tau, sigma = 21 / 252, 0.2
    S = np.linspace(70, 130, 20001)
    assert bs.s_gamma(S, 100.0, tau, sigma).max() == pytest.approx(bs.max_s_gamma(tau, sigma), rel=1e-6)


# Statement 11.27: with sigma = 20%, g_crit is 0.50 at one year and 0.14 at one month
def test_g_crit_matches_lecture_11():
    assert bs.g_crit(1.0, 0.2) == pytest.approx(0.50, abs=0.005)
    assert bs.g_crit(1 / 12, 0.2) == pytest.approx(0.145, abs=0.001)


# numbers quoted in hypotheses.pdf
def test_numbers_quoted_in_the_hypotheses():
    assert bs.g_crit(21 / 252, 0.10) == pytest.approx(0.072, abs=0.001)
    assert bs.g_crit(5 / 252, 0.20) == pytest.approx(0.071, abs=0.001)


def test_wrong_kind_is_refused():
    with pytest.raises(ValueError):
        bs.delta(100.0, 90.0, 0.1, 0.2, "straddle")
