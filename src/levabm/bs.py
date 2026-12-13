# Written with the help of Claude; checked and tested by the team.
# Black-Scholes formulas for the option dealers (Lecture 7), with r = 0.
# File purpose: Calculate Black-Scholes delta and gamma
import numpy as np
from scipy.special import ndtr

PHI_0 = 1.0 / np.sqrt(2.0 * np.pi)


# N(x), the standard normal distribution function, and phi(x), its density
def N(x):
    return ndtr(x)


def phi(x):
    return PHI_0 * np.exp(-0.5 * x**2)


def d1(S, K, tau, sigma):
    return (np.log(S / K) + 0.5 * sigma**2 * tau) / (sigma * np.sqrt(tau))


# Statement 7.2: N(d1) for a call, N(d1) - 1 for a put
def delta(S, K, tau, sigma, kind):
    if kind == "call":
        return N(d1(S, K, tau, sigma))
    if kind == "put":
        return N(d1(S, K, tau, sigma)) - 1.0
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


# S * Gamma: the change of delta per unit of log S, the same for calls and puts
def s_gamma(S, K, tau, sigma):
    return phi(d1(S, K, tau, sigma)) / (sigma * np.sqrt(tau))


def max_s_gamma(tau, sigma):
    return PHI_0 / (sigma * np.sqrt(tau))


# (11.11): critical book size, Statement 11.27
def g_crit(tau, sigma):
    return 1.0 / max_s_gamma(tau, sigma)


# used only in the tests, not by the agents
def price(S, K, tau, sigma, kind):
    x1 = d1(S, K, tau, sigma)
    x2 = x1 - sigma * np.sqrt(tau)
    call = S * N(x1) - K * N(x2)
    if kind == "call":
        return call
    if kind == "put":
        return call - S + K
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
