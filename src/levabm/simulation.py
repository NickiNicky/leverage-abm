# Written with the help of Claude; checked and tested by the team.
# One run of the model: the daily loop of Lecture 11, Section 11.2.
# File purpose: Run the daily agent-based market simulation
from dataclasses import dataclass, replace

import numpy as np

from .agents import Chartists, Fundamentalists, HerdingTraders, NoiseTraders, OptionDealers
from .market import Market


@dataclass(frozen=True)
class Params:
    # length of a run
    T: int = 2300                  # days kept for analysis
    burn: int = 500                # days thrown away at the start
    # number of agents of each type (200 in total)
    n_herd: int = 100
    n_fund: int = 40
    n_chart: int = 20
    n_noise: int = 20
    n_dealer: int = 20
    # calibrated (placeholders until scripts/02_calibrate.py is run)
    eps: float = 0.0005
    h: float = 1.0
    T_c: float = 0.27
    sigma_F: float = 0.0045
    b: float = 0.02
    # fixed
    sigma_n: float = 0.005
    a_spread: float = 0.5
    # dealers: g > 0 sold options, g < 0 bought, kind None means no dealers
    g: float = 0.07
    kind: str | None = "put"
    maturity: int = 21
    strike_factor: float = 0.9
    ewma_lambda: float = 0.94
    sigma_start: float = 0.2
    n_steps: int = 50

    def but(self, **changes):
        return replace(self, **changes)


def simulate(params, seed):
    P = params
    rng = np.random.default_rng(seed)
    # the order of creation fixes the order of random draws; dealers draw nothing,
    # so with the same seed every book sees the same shocks (paired design)
    crowd = HerdingTraders(P.n_herd, P.eps, P.h, P.T_c, rng)
    fund = Fundamentalists(P.n_fund, P.sigma_F, rng, P.a_spread)
    chart = Chartists(P.n_chart, P.b, rng)
    noise = NoiseTraders(P.n_noise, P.sigma_n, rng)
    dealers = OptionDealers(P.n_dealer, P.g, P.kind, P.maturity, P.strike_factor,
                            P.sigma_start, P.ewma_lambda)
    market = Market(dealers, P.n_steps)

    n = P.burn + P.T
    log = {name: np.zeros(n) for name in
           ("r", "p", "p_clear", "log_F", "x", "sigma_hat", "tau", "K",
            "day_in_cycle", "roll", "jump", "jump_dir", "feedback", "max_feedback")}

    p_prev = 0.0
    for t in range(n):
        crowd.step()
        fund.step()
        noise.step()
        roll = dealers.start_day(t, p_prev)

        p_clear = fund.log_F + (crowd.demand() + chart.demand() + noise.demand()) / fund.depth()
        p, jumped, direction = market.clear(p_clear, roll)
        r = p - p_prev

        log["r"][t] = r
        log["p"][t] = p
        log["p_clear"][t] = p_clear
        log["log_F"][t] = fund.log_F
        log["x"][t] = crowd.share_of_optimists()
        log["sigma_hat"][t] = dealers.sigma_hat()
        log["tau"][t] = dealers.tau()
        log["K"][t] = dealers.K
        log["day_in_cycle"][t] = dealers.day_in_cycle
        log["roll"][t] = roll
        log["jump"][t] = jumped
        log["jump_dir"][t] = direction
        log["feedback"][t] = dealers.feedback(p)
        log["max_feedback"][t] = dealers.max_feedback()

        chart.record(p)
        dealers.update_volatility(r)
        p_prev = p

    return {name: values[P.burn:] for name, values in log.items()}
