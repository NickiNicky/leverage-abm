# Written with the help of Claude; checked and tested by the team.
# Walrasian clearing with dealers (Section 2 of hypotheses.pdf).
#
# The price solves  p = p_clear + g * Delta(e^p),  i.e.  F(p) = 0  with
#     F(p) = p - p_clear - g * Delta(e^p),     F'(p) = 1 - g * S * Gamma(p).
# Where g * S * Gamma > 1 the equation has an unstable middle branch
# (Statement 11.27). For a short book this region is one interval
# [p_lo, p_hi] around the strike, and it splits the solutions into a lower
# and an upper stable branch. F increases on each stable branch, so
#     the lower branch has a root  <=>  F(p_lo) >= 0,
#     the upper branch has a root  <=>  F(p_hi) <= 0.
# A branch disappears exactly when F at its edge changes sign; there
# F' = 0, the turning point required by H3.
# File purpose: Clear the market and track stable price branches
import numpy as np
from scipy.optimize import brentq

from . import bs

TOL = 1e-12


def excess(p, p_clear, g, K, tau, sigma, kind):
    return p - p_clear - g * bs.delta(np.exp(p), K, tau, sigma, kind)


# The interval of log prices where g * S * Gamma > 1, or None.
# g * phi(d1) / (sigma sqrt(tau)) = 1  gives  d1 = +-sqrt(2 ln(g / g_crit)).
def unstable_band(g, K, tau, sigma):
    if g <= bs.g_crit(tau, sigma):
        return None
    half_width = np.sqrt(2.0 * np.log(g / bs.g_crit(tau, sigma)))
    s = sigma * np.sqrt(tau)
    centre = np.log(K) - 0.5 * sigma**2 * tau                 # where d1 = 0
    return centre - s * half_width, centre + s * half_width


# Roots on the stable branches. Since |g * Delta| <= |g|, every root lies in
# [p_clear - |g|, p_clear + |g|].
def stable_roots(p_clear, g, K, tau, sigma, kind):
    f = lambda q: excess(q, p_clear, g, K, tau, sigma, kind)
    lo_end, hi_end = p_clear - abs(g) - 1e-9, p_clear + abs(g) + 1e-9
    band = unstable_band(g, K, tau, sigma)
    if band is None:
        return {"unique": brentq(f, lo_end, hi_end, xtol=TOL)}
    p_lo, p_hi = band
    roots = {}
    if f(p_lo) >= 0:
        roots["lower"] = brentq(f, min(lo_end, p_lo - 1e-9), p_lo, xtol=TOL)
    if f(p_hi) <= 0:
        roots["upper"] = brentq(f, p_hi, max(hi_end, p_hi + 1e-9), xtol=TOL)
    return roots


class Market:
    def __init__(self, dealers, n_steps=50):
        self.dealers = dealers
        self.n_steps = n_steps
        self.yesterday = None          # (p_clear, tau, sigma, p) of the previous day

    # Today's price. Returns (p, jumped, jump_direction), direction +1 up, -1 down, 0 none.
    def clear(self, p_clear, roll_day):
        d = self.dealers
        if not d.active():
            return p_clear, False, 0

        g, K, kind = d.g, d.K, d.kind
        tau, sigma = d.tau(), d.sigma_hat()
        if roll_day or self.yesterday is None:
            p = self._closest_stable_root(p_clear, g, K, tau, sigma, kind)
            jumped, direction = False, 0
        else:
            p, jumped, direction = self._follow_branch(p_clear, g, K, tau, sigma, kind)
        self.yesterday = (p_clear, tau, sigma, p)
        return p, jumped, direction

    # On roll days the strike changes at once: take the stable root nearest
    # to yesterday's price (or to p_clear on the first day).
    def _closest_stable_root(self, p_clear, g, K, tau, sigma, kind):
        target = p_clear if self.yesterday is None else self.yesterday[3]
        roots = list(stable_roots(p_clear, g, K, tau, sigma, kind).values())
        return min(roots, key=lambda r: abs(r - target))

    # Move the inputs from yesterday's values to today's in n_steps steps and
    # keep the market on its branch; if the branch disappears, it jumps.
    def _follow_branch(self, p_clear, g, K, tau, sigma, kind):
        pc0, tau0, sig0, p_prev = self.yesterday
        lam = np.arange(1, self.n_steps + 1) / self.n_steps
        pcs = pc0 + lam * (p_clear - pc0)
        taus = tau0 + lam * (tau - tau0)
        sigs = sig0 + lam * (sigma - sig0)

        # fast path: no unstable region anywhere on the way, so the root is unique
        if g <= 0 or np.all(g < bs.g_crit(taus, sigs)):
            return stable_roots(p_clear, g, K, tau, sigma, kind)["unique"], False, 0

        branch = self._branch_of(p_prev, g, K, tau0, sig0)
        prev = (pc0, tau0, sig0)
        jumped, direction = False, 0
        for pc_k, tau_k, sig_k in zip(pcs, taus, sigs):
            band = unstable_band(g, K, tau_k, sig_k)
            if band is None:
                branch = None
            else:
                if branch is None:                  # the band has just appeared
                    branch = self._side_of_band(band, prev, g, K, kind)
                p_lo, p_hi = band
                if branch == "lower" and excess(p_lo, pc_k, g, K, tau_k, sig_k, kind) < 0:
                    branch, jumped, direction = "upper", True, +1
                elif branch == "upper" and excess(p_hi, pc_k, g, K, tau_k, sig_k, kind) > 0:
                    branch, jumped, direction = "lower", True, -1
            prev = (pc_k, tau_k, sig_k)

        roots = stable_roots(p_clear, g, K, tau, sigma, kind)
        p = roots["unique"] if branch is None else roots[branch]
        return p, jumped, direction

    @staticmethod
    def _branch_of(p, g, K, tau, sigma):
        band = unstable_band(g, K, tau, sigma)
        if band is None:
            return None
        p_lo, p_hi = band
        return "lower" if p <= 0.5 * (p_lo + p_hi) else "upper"

    # When the band appears, the market is on the side where its root was a
    # moment before, when the root was still unique.
    @staticmethod
    def _side_of_band(band, prev, g, K, kind):
        pc, tau, sigma = prev
        q = stable_roots(pc, g, K, tau, sigma, kind)["unique"]
        return "lower" if q <= 0.5 * (band[0] + band[1]) else "upper"
