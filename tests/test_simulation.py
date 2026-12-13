# Written with the help of Claude; checked and tested by the team.
# File purpose: Test simulation output and matched shocks
import numpy as np

from levabm.simulation import Params, simulate

SHORT = Params(T=400, burn=100)


def test_same_seed_gives_the_same_run():
    a, b = simulate(SHORT, seed=3), simulate(SHORT, seed=3)
    assert np.array_equal(a["r"], b["r"])


# paired design: every book sees the same sentiment and the same news
def test_books_with_the_same_seed_share_their_shocks():
    runs = [simulate(SHORT.but(kind=k), seed=7) for k in (None, "put", "call")]
    for run in runs[1:]:
        assert np.array_equal(run["x"], runs[0]["x"])
        assert np.array_equal(run["log_F"], runs[0]["log_F"])


def test_without_dealers_the_price_is_p_clear_and_never_jumps():
    run = simulate(SHORT.but(kind=None), seed=1)
    assert np.allclose(run["p"], run["p_clear"])
    assert run["jump"].sum() == 0


def test_log_has_one_row_per_kept_day():
    run = simulate(SHORT, seed=2)
    assert all(len(v) == SHORT.T for v in run.values())


def test_options_are_rolled_every_21_days():
    run = simulate(SHORT, seed=2)
    rolls = np.flatnonzero(run["roll"])
    assert np.all(np.diff(rolls) == 21)
    assert np.all(run["day_in_cycle"][rolls] == 0)


def test_no_jumps_on_roll_days():
    run = simulate(SHORT.but(g=0.13), seed=4)
    assert not np.any(run["jump"][run["roll"] == 1])
