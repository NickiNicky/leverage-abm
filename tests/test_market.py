# Written with the help of Claude; checked and tested by the team.
# File purpose: Test market clearing and price jumps
import numpy as np
import pytest

from levabm import bs
from levabm.market import Market, excess, stable_roots, unstable_band


# dealers with a fixed strike, time to expiry and volatility, to test the market alone
class FixedDealers:
    def __init__(self, g, kind="put", K=1.0, tau=10 / 252, sigma=0.2):
        self.g, self.kind, self.K = g, kind, K
        self._tau, self._sigma = tau, sigma

    def active(self):
        return self.g != 0

    def tau(self):
        return self._tau

    def sigma_hat(self):
        return self._sigma


def c_of(p, d):
    # p_clear at which p is an equilibrium: p_clear = p - g * Delta(e^p)
    return p - d.g * bs.delta(np.exp(p), d.K, d.tau(), d.sigma_hat(), d.kind)


def test_band_edges_are_turning_points():
    d = FixedDealers(g=2 * bs.g_crit(10 / 252, 0.2))
    p_lo, p_hi = unstable_band(d.g, d.K, d.tau(), d.sigma_hat())
    for p in (p_lo, p_hi):
        assert d.g * bs.s_gamma(np.exp(p), d.K, d.tau(), d.sigma_hat()) == pytest.approx(1.0)


def test_no_band_below_the_critical_book():
    assert unstable_band(0.9 * bs.g_crit(10 / 252, 0.2), 1.0, 10 / 252, 0.2) is None


def test_price_solves_the_clearing_equation():
    d = FixedDealers(g=0.05)
    m = Market(d)
    p, jumped, _ = m.clear(p_clear=-0.05, roll_day=True)
    assert excess(p, -0.05, d.g, d.K, d.tau(), d.sigma_hat(), d.kind) == pytest.approx(0, abs=1e-10)
    assert not jumped


# With a large book the equilibria form an S-curve. Moving p_clear down and then
# up, the price must jump exactly where each branch ends (hysteresis).
def test_jumps_happen_exactly_at_the_turning_points():
    d = FixedDealers(g=2 * bs.g_crit(10 / 252, 0.2))
    p_lo, p_hi = unstable_band(d.g, d.K, d.tau(), d.sigma_hat())
    fold_down, fold_up = c_of(p_hi, d), c_of(p_lo, d)       # upper branch ends / lower branch ends
    assert fold_down < fold_up                               # the two branches overlap

    path = np.concatenate([np.linspace(0.15, -0.15, 601), np.linspace(-0.15, 0.15, 601)])
    m = Market(d)
    m.clear(path[0], roll_day=True)
    jumps = []
    for k in range(1, len(path)):
        p, jumped, direction = m.clear(path[k], roll_day=False)
        if jumped:
            jumps.append((path[k - 1], path[k], direction))
    assert len(jumps) == 2
    (a1, b1, dir1), (a2, b2, dir2) = jumps
    assert dir1 == -1 and b1 <= fold_down <= a1              # down-jump where the upper branch ends
    assert dir2 == +1 and a2 <= fold_up <= b2                # up-jump where the lower branch ends


def test_jump_dates_do_not_depend_on_the_number_of_steps():
    rng = np.random.default_rng(0)
    path = np.cumsum(rng.normal(0, 0.02, 400))
    d = FixedDealers(g=1.5 * bs.g_crit(10 / 252, 0.2))
    dates = []
    for n in (50, 100, 200):
        m = Market(d, n_steps=n)
        m.clear(path[0], roll_day=True)
        dates.append([k for k in range(1, len(path)) if m.clear(path[k], roll_day=False)[1]])
    assert dates[0] and dates[0] == dates[1] == dates[2]


def test_long_book_never_jumps():
    d = FixedDealers(g=-0.5)
    m = Market(d)
    m.clear(0.1, roll_day=True)
    for pc in np.linspace(0.1, -0.2, 300):
        assert not m.clear(pc, roll_day=False)[1]


def test_roll_day_takes_the_nearest_stable_root():
    d = FixedDealers(g=2 * bs.g_crit(10 / 252, 0.2))
    p_lo, p_hi = unstable_band(d.g, d.K, d.tau(), d.sigma_hat())
    pc = 0.5 * (c_of(p_hi, d) + c_of(p_lo, d))               # inside the overlap: two stable roots
    roots = stable_roots(pc, d.g, d.K, d.tau(), d.sigma_hat(), d.kind)
    assert set(roots) == {"lower", "upper"}
    m = Market(d)
    m.yesterday = (pc, d.tau(), d.sigma_hat(), roots["upper"] + 0.001)
    p, jumped, _ = m.clear(pc, roll_day=True)
    assert p == pytest.approx(roots["upper"]) and not jumped


def test_without_dealers_the_price_is_p_clear():
    m = Market(FixedDealers(g=0.0))
    assert m.clear(0.123, roll_day=False) == (0.123, False, 0)
