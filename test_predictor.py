"""Run: python test_predictor.py"""
import numpy as np

import predictor as p
from sample_data import create


def test_series_maths():
    assert abs(p.series_chance([0.5] * 3) - 0.5) < 1e-9
    assert abs(p.series_chance([0.6] * 3) - 0.648) < 1e-9
    assert np.allclose(p.choose_maps([0.9, 0.1, 0.5, 0.7], 3), [0.9, 0.1, 0.6])
    assert len(p.choose_maps([0.6, 0.4], 5)) == 5  # small map pool


def test_elo_and_tiers():
    state, vec = p.State({1}), np.ones(len(p.STATS))
    state.record_map(1, 2, p.Map("Ascent", 0, {1: [(10, vec)], 2: [(20, vec)]}))
    assert state.elo[1] < 1500 and state.elo[2] > 1300
    assert abs(state.elo[1] + state.elo[2] - 2800) < 1e-9
    assert state.tier_share(2, [10]) == 1  # tier follows the player to a new team
    assert state.tier_share(2, [10, 99]) == 0.5  # unseen players take their team's tier


def test_no_future_information():
    db = create(":memory:", matches=120)
    matches = p.load_matches(db)
    full, cut = p.replay(matches, {1, 2, 3}), p.replay(matches[:60], {1, 2, 3})
    assert np.array_equal(full.X[:len(cut.X)], cut.X)
    assert all(np.array_equal(a, b) for a, b in zip(full.pool_rows, cut.pool_rows))


def test_swapping_teams_flips_the_answer():
    db = create(":memory:", matches=200)
    past = p.replay(p.load_matches(db), set(range(1, 17)))
    model = p.fit(past.X, past.y)
    ab, ba = p.matchup(model, past.state, 1, 2)[0], p.matchup(model, past.state, 2, 1)[0]
    assert all(abs(ab[m] + ba[m] - 1) < 1e-9 for m in ab)


def test_title_odds():
    teams = [1, 2, 3, 4, 5, 6]
    even = {(a, b): 0.5 for a in teams for b in teams}
    odds = p.title_odds(teams, even, even, runs=6000)
    assert abs(sum(odds.values()) - 1) < 1e-9 and all(abs(v - 1 / 6) < 0.03 for v in odds.values())


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
