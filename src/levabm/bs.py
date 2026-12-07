# Black-Scholes formulas for the option dealers (Lecture 7), with r = 0.
import numpy as np
from scipy.stats import norm

PHI_0 = norm.pdf(0.0)


def d1(S, K, tau, sigma):
    return (np.log(S / K) + 0.5 * sigma**2 * tau) / (sigma * np.sqrt(tau))


# Statement 7.2: N(d1) for a call, N(d1) - 1 for a put
def delta(S, K, tau, sigma, kind):
    if kind == "call":
        return norm.cdf(d1(S, K, tau, sigma))
    if kind == "put":
        return norm.cdf(d1(S, K, tau, sigma)) - 1.0
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


# S * Gamma: the change of delta per unit of log S, the same for calls and puts
def s_gamma(S, K, tau, sigma):
    return norm.pdf(d1(S, K, tau, sigma)) / (sigma * np.sqrt(tau))


def max_s_gamma(tau, sigma):
    return PHI_0 / (sigma * np.sqrt(tau))


# (11.11): critical book size, Statement 11.27
def g_crit(tau, sigma):
    return 1.0 / max_s_gamma(tau, sigma)


# used only in the tests, not by the agents
def price(S, K, tau, sigma, kind):
    x1 = d1(S, K, tau, sigma)
    x2 = x1 - sigma * np.sqrt(tau)
    call = S * norm.cdf(x1) - K * norm.cdf(x2)
    if kind == "call":
        return call
    if kind == "put":
        return call - S + K
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
