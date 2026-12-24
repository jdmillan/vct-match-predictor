"""Run: python test_predictor.py"""
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

import grid
import predictor as p
from collect import build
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


def test_hand_typed_data():
    def load(maps, players=""):
        with tempfile.TemporaryDirectory() as folder:
            for name, text in (("teams", "team,tier1\nReds,1\nBlues,0\n"),
                               ("maps", "match,date,best_of,map,team_a,team_b,rounds_a,rounds_b,source\n" + maps),
                               ("players", "match,map,team,player,kills,deaths\n" + players)):
                Path(folder, name + ".csv").write_text(text)
            db = sqlite3.connect(":memory:")
            return build(folder, db), db

    good = "1,2030-01-01,3,Bind,Reds,Blues,13,5,vod\n1,2030-01-01,3,Haven,reds,Blues,14,12,vod\n"
    stats = "".join(f"1,Bind,Reds,p{i},20,10\n" for i in range(5))
    for players in ("", stats):  # player stats are optional
        problems, db = load(good, players)
        assert problems == []
        past = p.replay(p.load_matches(db), {1})
        assert p.matchup(p.fit(past.X, past.y), past.state, 1, 2)[1] > 0.5
    for old, new in (("13,5", "13,12"), ("13,5", "5,13"), ("Blues", "Bluse"), ("2030-01-01", "1/1/2030"),
                     ("Haven", "Bind"), ("12,vod", "12,")):
        assert load(good.replace(old, new, 1))[0], f"missed {old} -> {new}"
    assert load(good, stats.replace("p4", "p3"))[0] and load(good, stats[:-15])[0]
    assert load("")[0]


def test_grid_results():
    def player(i, kills, deaths, assists=0, **more):
        return {"id": str(i), "kills": kills, "deaths": deaths, "killAssistsGiven": assists, **more}

    game = {"sequenceNumber": 1, "finished": True, "map": {"name": "bind"},
            "teams": [{"id": "8", "score": 1, "players": [player(2, 0, 2, headshots=0, damageDealt=0),
                                                       player(3, 0, 0, headshots=0, damageDealt=0)]},
                      {"id": "7", "score": 2, "players": [player(1, 2, 0, headshots=3, damageDealt=300)]}],
            "segments": [{"type": "round", "teams": [{"players": [player(1, k, 0, firstKill=k > 0)]},
                                                     {"players": [player(2, 0, k, firstKill=False)]}]} for k in (1, 1, 0)]}
    state = {"finished": True, "valid": True, "format": "best-of-3", "games": [game],
             "teams": [{"id": "7", "score": 2}, {"id": "8", "score": 0}]}
    series = {"id": "5", "startTimeScheduled": "2030-01-01T10:00:00Z",
              "teams": [{"baseInfo": {"id": "7", "name": "Reds (1)"}}, {"baseInfo": {"id": "8", "name": "Blues"}}]}
    match, maps = grid.rows(series, state)
    assert match == (5, "2030-01-01T10:00:00Z", 3, 7, 8, 2, 0)
    assert maps[0][0] == (1, "Bind", 2, 1)  # rounds follow the match's team order, not the map's
    stats = {row[0]: row[1:] for row in maps[0][1]}
    assert set(stats) == {1, 2}  # the substitute who did not play is left out
    assert stats[1] == (7, None, None, 100, 100, 1, 2, 0, 0, 2, None)
    assert abs(stats[2][3] - 100 / 3) < 1e-9 and stats[2][5] is None  # no damage: hs unknown
    db = sqlite3.connect(":memory:")
    db.executescript(p.SCHEMA)
    grid.save(db, series, match, maps)
    assert db.execute("select name from teams order by id").fetchall() == [("Reds",), ("Blues",)]
    assert p.load_matches(db)[0].a_won == 1
    assert isinstance(grid.rows(series, {**state, "finished": False}), str)

    real, asked = grid.query, []
    profiles = {"p1": {"nickname": "Kai_archived_2026_12_16"}, "p2": None}
    grid.query = lambda path, text, key: asked.append(text) or {k: v for k, v in profiles.items() if k + ":" in text}
    try:
        grid.name_players(db, "key")
        assert db.execute("select * from players").fetchall() == [(1, "Kai", None)]
        grid.name_players(db, "key")
        assert 'id: "1"' in asked[0] and 'id: "1"' not in asked[1]  # known players are not looked up again
    finally:
        grid.query = real


def test_linking_players():
    db = sqlite3.connect(":memory:")
    db.executescript(p.SCHEMA + "create table players(id integer primary key, name text, person int);")
    for player, name, team, played in ((1, "Kai", 7, 1), (2, "TS Kai1", 7, 2), (3, "kai", 7, 2),
                                       (4, "Kai", 8, 3), (5, "Knight", 7, 1), (6, "Knightt", 7, 2)):
        db.execute("insert into players values(?,?,null)", (player, name))
        db.execute("insert into player_maps(map_id, player_id, team_id) values(?,?,?)", (played, player, team))
    grid.link_players(db)
    # 2 is player 1 again. 3 shared a map with 2, and 4 never shared a team, so they are other people.
    assert dict(db.execute("select id, person from players")) == {1: 1, 2: 1, 3: 3, 4: 4, 5: 5, 6: 5}
    db.execute("insert into teams values(7,'A',1),(8,'B',1)")
    db.execute("insert into matches values(1,'2030-01-01',1,7,8,1,0)")
    db.executemany("insert into maps values(?,1,?,'Bind',13,5)", [(1, 1), (2, 2), (3, 3)])
    assert [i for i, _ in p.load_matches(db)[0].maps[1].players[7]] == [1, 3, 5]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
