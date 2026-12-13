# Written with the help of Claude; checked and tested by the team.
# File purpose: Test GJR-GARCH estimation and asymmetry
import numpy as np

from levabm import gjr

TRUE = dict(omega=0.02, alpha=0.03, gamma=0.12, beta=0.88)


# the fast variance path equals the recursion written as a plain loop
def test_variance_path_matches_loop():
    rng = np.random.default_rng(0)
    e = rng.standard_normal(500)
    omega, alpha, gamma, beta, s0 = 0.1, 0.05, 0.1, 0.8, 1.3
    loop = [s0]
    for t in range(1, len(e)):
        loop.append(omega + (alpha + gamma * (e[t - 1] < 0)) * e[t - 1] ** 2 + beta * loop[-1])
    assert np.allclose(gjr.variance_path(e, omega, alpha, gamma, beta, s0), loop)


# on a long simulated path the estimates are close to the true parameters
def test_recovers_parameters():
    r = gjr.simulate(20_000, **TRUE, rng=np.random.default_rng(1))
    est = gjr.fit(r)
    assert est["converged"]
    assert abs(est["gamma"] - TRUE["gamma"]) < 0.04
    assert abs(est["alpha"] - TRUE["alpha"]) < 0.03
    assert abs(est["beta"] - TRUE["beta"]) < 0.03


# with no asymmetry in the data, gamma is close to zero
def test_symmetric_data_gives_gamma_near_zero():
    r = gjr.simulate(20_000, omega=0.02, alpha=0.09, gamma=0.0, beta=0.88, rng=np.random.default_rng(2))
    assert abs(gjr.fit(r)["gamma"]) < 0.04


# turning the series upside down turns the asymmetry around: what the calls should do
def test_mirror_flips_gamma():
    r = gjr.simulate(20_000, **TRUE, rng=np.random.default_rng(3))
    up, down = gjr.fit(r), gjr.fit(-r)
    assert up["gamma"] > 0.05 and down["gamma"] < -0.05
    assert abs(down["alpha"] - (up["alpha"] + up["gamma"])) < 0.03


# the optimiser finds at least as high a likelihood as the true parameters give
def test_estimate_beats_true_parameters():
    r = gjr.simulate(3_000, **TRUE, rng=np.random.default_rng(4))
    e = r * gjr.SCALE - (r * gjr.SCALE).mean()
    at_truth = -gjr.neg_loglik(list(TRUE.values()), e, e.var())
    assert gjr.fit(r)["loglik"] >= at_truth - 1e-6
