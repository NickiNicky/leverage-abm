# Written with the help of Claude; checked and tested by the team.
# The five agent types. Each type reports its total demand for the asset:
# the average position of its agents (so the number of agents sets only how
# different they are, and the scale parameter sets the weight of the type).
# File purpose: Define trader behavior and option dealer hedging
import numpy as np

from . import bs

DAYS_PER_YEAR = 252


# Kirman crowd, rule (11.6), simulated agent by agent
class HerdingTraders:
    def __init__(self, n, eps, h, T_c, rng):
        self.n, self.eps, self.h, self.T_c = n, eps, h, T_c
        # small enough steps that an agent switches with probability at most 0.1 per step
        self.substeps = max(10, int(np.ceil(10 * (eps + h))))
        self.rng = rng
        self.view = rng.choice([-1, 1], size=n)          # +1 optimist, -1 pessimist

    def step(self):
        dt = 1.0 / self.substeps
        for _ in range(self.substeps):
            n_opt = np.sum(self.view == 1)
            other_share = np.where(self.view == 1, self.n - n_opt, n_opt) / self.n
            switch = self.rng.random(self.n) < (self.eps + self.h * other_share) * dt
            self.view = np.where(switch, -self.view, self.view)

    def share_of_optimists(self):
        return np.mean(self.view == 1)

    def demand(self):
        return self.T_c * (2 * self.share_of_optimists() - 1)   # Section 11.7.1


# D_i = a_i (log F - p); log F is a random walk
class Fundamentalists:
    def __init__(self, n, sigma_F, rng, spread=0.5):
        a = rng.lognormal(mean=0.0, sigma=spread, size=n)
        self.a = a / a.mean()                               # mean strength a = 1
        self.sigma_F = sigma_F
        self.rng = rng
        self.log_F = 0.0

    def step(self):
        self.log_F += self.sigma_F * self.rng.standard_normal()

    def depth(self):
        return self.a.mean()

    def demand(self, p):
        return self.depth() * (self.log_F - p)


# D_j = b sign(p_{t-1} - p_{t-1-tau_j}), horizons log-uniform on 5..60 days
class Chartists:
    def __init__(self, n, b, rng, min_horizon=5, max_horizon=60):
        log_tau = rng.uniform(np.log(min_horizon), np.log(max_horizon), size=n)
        self.tau = np.round(np.exp(log_tau)).astype(int)
        self.b = b
        self.past_prices = [0.0]                            # log prices up to yesterday

    def demand(self):
        hist = self.past_prices
        today_minus_1 = hist[-1]
        signs = np.zeros(len(self.tau))
        ready = self.tau < len(hist)                        # enough history for this horizon
        earlier = np.array([hist[-1 - k] for k in self.tau[ready]])
        signs[ready] = np.sign(today_minus_1 - earlier)
        return self.b * signs.mean()

    def record(self, p):
        self.past_prices.append(p)


# each noise trader holds a new N(0, sigma_n^2) position every day
class NoiseTraders:
    def __init__(self, n, sigma_n, rng):
        self.n, self.sigma_n, self.rng = n, sigma_n, rng
        self.positions = np.zeros(n)

    def step(self):
        self.positions = self.sigma_n * self.rng.standard_normal(self.n)

    def demand(self):
        return self.positions.mean()


# Dealers who sold (g > 0) or bought (g < 0) one-month options and hedge them.
# Puts have K = 0.9 S, calls K = S / 0.9: the same log-distance from the price.
class OptionDealers:
    def __init__(self, n, g, kind, maturity=21, strike_factor=0.9, sigma_start=0.2, ewma_lambda=0.94):
        self.n, self.g, self.kind = n, g, kind
        self.maturity = maturity
        self.strike_factor = strike_factor
        self.ewma_lambda = ewma_lambda
        self.variance = sigma_start**2 / DAYS_PER_YEAR      # daily variance estimate
        self.K = np.nan
        self.day_in_cycle = 0

    def active(self):
        return self.g != 0 and self.kind is not None

    def sigma_hat(self):
        return np.sqrt(self.variance * DAYS_PER_YEAR)

    def tau(self):
        return (self.maturity - self.day_in_cycle) / DAYS_PER_YEAR

    # called at the start of every day; returns True on roll days
    def start_day(self, t, p):
        self.day_in_cycle = t % self.maturity
        if self.day_in_cycle == 0 and self.active():
            S = np.exp(p)
            self.K = S * self.strike_factor if self.kind == "put" else S / self.strike_factor
            return True
        return False

    def demand(self, p):
        if not self.active():
            return 0.0
        return self.g * bs.delta(np.exp(p), self.K, self.tau(), self.sigma_hat(), self.kind)

    def feedback(self, p):
        if not self.active():
            return 0.0
        return self.g * bs.s_gamma(np.exp(p), self.K, self.tau(), self.sigma_hat())

    def max_feedback(self):
        if not self.active():
            return 0.0
        return abs(self.g) * bs.max_s_gamma(self.tau(), self.sigma_hat())

    # EWMA (RiskMetrics): today's return updates tomorrow's volatility estimate
    def update_volatility(self, r):
        self.variance = self.ewma_lambda * self.variance + (1 - self.ewma_lambda) * r**2
