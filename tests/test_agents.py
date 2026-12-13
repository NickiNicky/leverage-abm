# Written with the help of Claude; checked and tested by the team.
# File purpose: Test trader behavior and dealer hedging
import numpy as np
import pytest

from levabm.agents import Chartists, Fundamentalists, HerdingTraders, NoiseTraders, OptionDealers


def test_crowd_demand_is_T_c_times_2x_minus_1():
    crowd = HerdingTraders(100, 0.0005, 0.8, T_c=0.3, rng=np.random.default_rng(0))
    crowd.view[:] = 1
    assert crowd.demand() == pytest.approx(0.3)
    crowd.view[:75] = -1
    assert crowd.demand() == pytest.approx(0.3 * (2 * 0.25 - 1))


# without copying (h = 0) the crowd stays split about half and half (Remark 11.22)
def test_crowd_without_herding_stays_split():
    crowd = HerdingTraders(100, 0.5, 0.0, T_c=1.0, rng=np.random.default_rng(1))
    shares = []
    for _ in range(2000):
        crowd.step()
        shares.append(crowd.share_of_optimists())
    assert np.mean(shares) == pytest.approx(0.5, abs=0.02)
    assert np.mean((np.array(shares) < 0.2) | (np.array(shares) > 0.8)) < 0.01


def test_fundamentalists_mean_strength_is_one():
    fund = Fundamentalists(40, 0.005, np.random.default_rng(2))
    assert fund.depth() == pytest.approx(1.0)
    assert fund.demand(fund.log_F - 0.1) > 0 > fund.demand(fund.log_F + 0.1)


def test_chartists_follow_the_trend():
    chart = Chartists(20, b=0.05, rng=np.random.default_rng(3))
    assert chart.demand() == 0.0                       # no history yet
    for k in range(100):
        chart.record(0.01 * k)                         # rising prices
    assert chart.demand() == pytest.approx(0.05)
    for k in range(100):
        chart.record(1.0 - 0.01 * k)                   # falling prices
    assert chart.demand() == pytest.approx(-0.05)


def test_chartist_horizons_are_between_5_and_60_days():
    chart = Chartists(1000, b=1.0, rng=np.random.default_rng(4))
    assert chart.tau.min() >= 5 and chart.tau.max() <= 60
    # log-uniform: as many horizons below sqrt(5 * 60) = 17.3 as above it
    assert np.mean(chart.tau < np.sqrt(5 * 60)) == pytest.approx(0.5, abs=0.05)


def test_noise_has_mean_zero():
    noise = NoiseTraders(20, 0.01, np.random.default_rng(5))
    days = []
    for _ in range(5000):
        noise.step()
        days.append(noise.demand())
    assert np.mean(days) == pytest.approx(0.0, abs=0.0005)
    assert np.std(days) == pytest.approx(0.01 / np.sqrt(20), rel=0.05)


def test_put_and_call_strikes_are_mirror_images():
    puts = OptionDealers(20, 0.07, "put")
    calls = OptionDealers(20, 0.07, "call")
    assert puts.start_day(0, 0.0) and calls.start_day(0, 0.0)          # day 0 is a roll day
    assert puts.K == pytest.approx(0.9)
    assert np.log(calls.K) == pytest.approx(-np.log(puts.K))


def test_time_to_expiry_runs_from_21_to_1_day():
    dealers = OptionDealers(20, 0.07, "put")
    taus = []
    for t in range(21):
        dealers.start_day(t, 0.0)
        taus.append(dealers.tau() * 252)
    assert taus[0] == pytest.approx(21) and taus[-1] == pytest.approx(1)
    assert not dealers.start_day(20, 0.0) and dealers.start_day(21, 0.0)


# a short book is positive feedback: the hedge position rises with the price
def test_short_book_buys_when_price_rises_long_book_sells():
    short = OptionDealers(20, 0.07, "put")
    long_ = OptionDealers(20, -0.07, "put")
    for d in (short, long_):
        d.start_day(0, 0.0)
    p = np.log(0.9)
    assert short.demand(p + 0.01) > short.demand(p) and short.feedback(p) > 0
    assert long_.demand(p + 0.01) < long_.demand(p) and long_.feedback(p) < 0


def test_no_dealers_means_no_demand():
    dealers = OptionDealers(20, 0.0, "put")
    dealers.start_day(0, 0.0)
    assert dealers.demand(0.0) == 0.0 and dealers.max_feedback() == 0.0


def test_ewma_volatility():
    dealers = OptionDealers(20, 0.07, "put")
    assert dealers.sigma_hat() == pytest.approx(0.2)
    for _ in range(500):
        dealers.update_volatility(0.01)                 # 1% a day, every day
    assert dealers.sigma_hat() == pytest.approx(0.01 * np.sqrt(252), rel=1e-6)
