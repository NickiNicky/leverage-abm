# Written with the help of Claude; checked and tested by the team.
# GJR-GARCH(1,1), Glosten, Jagannathan and Runkle (1993): a model outside the course.
#   r_t = mu + e_t,   e_t = sigma_t z_t,   z_t ~ N(0, 1)
#   sigma_t^2 = omega + (alpha + gamma * 1{e_{t-1} < 0}) e_{t-1}^2 + beta sigma_{t-1}^2
# gamma > 0: a fall raises tomorrow's variance more than a rise of the same size.
# Estimated by maximum likelihood (hypotheses.pdf, H2). Written for this project.
# File purpose: Estimate GJR-GARCH volatility asymmetry
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

SCALE = 100.0  # returns in per cent, so that omega is not a tiny number


# sigma_t^2 for every day; the first day starts from the sample variance s0
def variance_path(e, omega, alpha, gamma, beta, s0):
    shock = (alpha + gamma * (e[:-1] < 0)) * e[:-1] ** 2
    # sigma2_t = (omega + shock_{t-1}) + beta * sigma2_{t-1}: lfilter runs this recursion
    rest, _ = lfilter([1.0], [1.0, -beta], omega + shock, zi=[beta * s0])
    return np.concatenate(([s0], rest))


# minus the log-likelihood of normal e_t with variance sigma_t^2
def neg_loglik(theta, e, s0):
    sig2 = variance_path(e, *theta, s0)
    if not np.all(np.isfinite(sig2)) or np.any(sig2 <= 0):
        return 1e10
    return 0.5 * np.sum(np.log(2 * np.pi * sig2) + e**2 / sig2)


def fit(r):
    x = np.asarray(r, dtype=float) * SCALE
    mu = x.mean()
    e = x - mu
    s0 = e.var()

    # the limits fixed in hypotheses.pdf: gamma in [-1, 1] and alpha + gamma >= 0
    bounds = [(1e-8, 10 * s0), (0.0, 1.0), (-1.0, 1.0), (0.0, 0.9999)]
    constraints = [
        {"type": "ineq", "fun": lambda th: th[1] + th[2]},                         # alpha + gamma >= 0
        {"type": "ineq", "fun": lambda th: 0.9999 - th[1] - 0.5 * th[2] - th[3]},  # stationary
    ]

    # three starting points; keep the best, so that one bad start does not decide
    starts = [[0.05 * s0, 0.05, 0.05, 0.85], [0.10 * s0, 0.10, 0.00, 0.80], [0.02 * s0, 0.02, 0.10, 0.90]]
    best = None
    for start in starts:
        res = minimize(neg_loglik, start, args=(e, s0), method="SLSQP", bounds=bounds,
                       constraints=constraints, options={"maxiter": 500, "ftol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res

    omega, alpha, gamma, beta = best.x
    return {"mu": mu / SCALE, "omega": omega, "alpha": alpha, "gamma": gamma, "beta": beta,
            "loglik": -best.fun, "converged": bool(best.success)}


# a GJR-GARCH path in the same units as real returns; used only in the tests
def simulate(n, omega, alpha, gamma, beta, rng):
    sig2 = omega / (1 - alpha - 0.5 * gamma - beta)
    e = np.empty(n)
    for t in range(n):
        if t > 0:
            sig2 = omega + (alpha + gamma * (e[t - 1] < 0)) * e[t - 1] ** 2 + beta * sig2
        e[t] = np.sqrt(sig2) * rng.standard_normal()
    return e / SCALE
