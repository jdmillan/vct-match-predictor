"""Predict VALORANT matches and events from team ratings and individual player stats.

  python sample_data.py                              # make sample.db (invented teams)
  python predictor.py match "Amber Foxes" "Cobalt Owls"
  python predictor.py event                          # title odds for every tier-1 team

How it works
  1. Replay every past match in date order, keeping an Elo rating, form, map record,
     head-to-head and player history for each team.
  2. Before each match, record the difference between the two teams. Only earlier
     matches are used, so a result can never leak into its own prediction.
  3. Logistic regression turns those differences into a win chance for one map.
  4. Map chances are combined into a best-of-3 or best-of-5 chance.
  5. Events are simulated thousands of times to get title odds.
"""
import argparse
import sqlite3
import sys
from collections import Counter, defaultdict, deque
from itertools import combinations
from typing import NamedTuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TIER1_ELO, TIER2_ELO = 1500.0, 1300.0
ELO_K = 24
PLAYER_MAPS = 30  # player form = average of their last 30 maps
STATS = ["rating", "acs", "kast", "adr", "hs", "kd", "assists_per_death", "first_kills_per_round"]
FEATURES = ["elo", "map_winrate", "form", "head_to_head", "new_players", "tier1"] + STATS

SCHEMA = """
create table teams(id integer primary key, name text, tier1 int);
create table matches(id integer primary key, date text, best_of int,
  team_a int, team_b int, score_a int, score_b int);
create table maps(id integer primary key, match_id int, position int, map text,
  rounds_a int, rounds_b int);
create table player_maps(map_id int, player_id int, team_id int, rating real, acs real,
  kast real, adr real, hs real, kills real, deaths real, assists real,
  first_kills real, first_deaths real, primary key(map_id, player_id));
"""


class Map(NamedTuple):
    name: str
    a_won: int
    players: dict  # team id -> [(player id, stat vector)]


class Match(NamedTuple):
    id: int
    best_of: int
    a: int
    b: int
    a_won: int
    maps: list


def load_matches(db):
    """All finished matches, oldest first."""
    played = db.execute("select id, match_id, map, rounds_a, rounds_b from maps order by match_id, position").fetchall()
    rounds = {map_id: ra + rb for map_id, _, _, ra, rb in played}
    # grid.py notes which player ids belong to the same person; other databases have no such table.
    linked = db.execute("select 1 from sqlite_master where name='players'").fetchone()
    person = dict(db.execute("select id, person from players")) if linked else {}
    players = defaultdict(lambda: defaultdict(list))
    for row in db.execute("select map_id, player_id, team_id, rating, acs, kast, adr, hs, "
                          "kills, deaths, assists, first_kills from player_maps"):
        map_id, player, team = row[:3]
        rating, acs, kast, adr, hs, k, d, a, fk = (np.nan if v is None else v for v in row[3:])
        # Raw counts grow with the number of rounds, so use ratios.
        vec = np.array([rating, acs, kast, adr, hs, k / max(d, 1), a / max(d, 1), fk / rounds[map_id]])
        players[map_id][team].append((person.get(player) or player, vec))
    maps = defaultdict(list)
    for map_id, match_id, name, ra, rb in played:
        maps[match_id].append(Map(name, int(ra > rb), players[map_id]))
    return [Match(i, bo, a, b, int(sa > sb), maps[i]) for i, bo, a, b, sa, sb in db.execute(
        "select id, best_of, team_a, team_b, score_a, score_b from matches order by date, id")
        if maps[i] and sa != sb]


class State:
    """Everything known about teams and players at one moment in time."""

    def __init__(self, tier1):
        self.tier1 = tier1
        self.elo = defaultdict(lambda: TIER2_ELO, {t: TIER1_ELO for t in tier1})
        self.map_record = defaultdict(lambda: [0, 0])  # (team, map) -> [wins, played]
        self.form = defaultdict(lambda: deque(maxlen=10))
        self.head_to_head = defaultdict(lambda: [0, 0])  # (a, b) -> [a's wins, played]
        self.lineup = {}  # team -> players in its latest match
        self.history = defaultdict(lambda: deque(maxlen=PLAYER_MAPS))
        self.player_tier = defaultdict(lambda: deque(maxlen=PLAYER_MAPS))  # 1 = map played for a tier-1 team
        self.recent_maps = deque(maxlen=400)
        self.stat_sum, self.stat_n = np.zeros(len(STATS)), np.zeros(len(STATS))

    def map_pool(self):
        return [m for m, _ in Counter(self.recent_maps).most_common(7)]

    def player_stats(self, lineup):
        """Average form of a lineup; unseen players get the average of everyone so far."""
        average = self.stat_sum / np.maximum(self.stat_n, 1)
        rows = [average]
        if lineup:
            rows = [np.mean([np.where(np.isnan(v), average, v) for v in self.history[p]], axis=0)
                    if self.history[p] else average for p in lineup]
        return np.mean(rows, axis=0)

    def tier_share(self, team, lineup):
        """How much of a lineup's recent play was for tier-1 teams (0 to 1).

        Stats earned against weak teams look inflated. This follows players rather than
        teams, so a new team that signs tier-1 players is treated as tier 1."""
        own = float(team in self.tier1)
        if not lineup:
            return own
        return np.mean([np.mean(self.player_tier[p]) if self.player_tier[p] else own for p in lineup])

    def features(self, a, b, map_name, lineup_a, lineup_b):
        """Team a minus team b, in the order of FEATURES."""
        def winrate(t):
            wins, played = self.map_record[t, map_name]
            return (wins + 2) / (played + 4)  # pulled toward 50% when few maps were played

        def form(t):
            return np.mean(self.form[t]) if self.form[t] else 0.5

        def new_players(t, lineup):
            return len(set(lineup) - self.lineup[t]) if t in self.lineup else 0

        wins, played = self.head_to_head[a, b]
        team = [(self.elo[a] - self.elo[b]) / 100, winrate(a) - winrate(b), form(a) - form(b),
                (wins + 1) / (played + 2) - 0.5, new_players(a, lineup_a) - new_players(b, lineup_b),
                self.tier_share(a, lineup_a) - self.tier_share(b, lineup_b)]
        return np.concatenate([team, self.player_stats(lineup_a) - self.player_stats(lineup_b)])

    def record_map(self, a, b, m):
        expected = 1 / (1 + 10 ** ((self.elo[b] - self.elo[a]) / 400))
        change = ELO_K * (m.a_won - expected)
        self.elo[a] += change
        self.elo[b] -= change
        for team, rival, won in ((a, b, m.a_won), (b, a, 1 - m.a_won)):
            self.map_record[team, m.name][0] += won
            self.map_record[team, m.name][1] += 1
            self.head_to_head[team, rival][0] += won
            self.head_to_head[team, rival][1] += 1
            self.form[team].append(won)
            for player, vec in m.players.get(team, []):
                self.history[player].append(vec)
                self.player_tier[player].append(team in self.tier1)
                self.stat_sum += np.nan_to_num(vec)
                self.stat_n += ~np.isnan(vec)
        self.recent_maps.append(m.name)


class Replay(NamedTuple):
    state: State
    X: np.ndarray  # one row per map played
    y: np.ndarray
    owner: np.ndarray  # which match each row belongs to
    pool_rows: list  # per match: one row for every map in the pool at that time


def replay(matches, tier1):
    state, X, y, owner, pool_rows = State(tier1), [], [], [], []
    for i, m in enumerate(matches):
        la, lb = ([p for p, _ in m.maps[0].players.get(t, [])] for t in (m.a, m.b))
        pool = state.map_pool() or [m.maps[0].name]
        pool_rows.append(np.array([state.features(m.a, m.b, name, la, lb) for name in pool]))
        # All rows are built before any map of this match is recorded.
        X += [state.features(m.a, m.b, played.name, la, lb) for played in m.maps]
        y += [played.a_won for played in m.maps]
        owner += [i] * len(m.maps)
        for played in m.maps:
            state.record_map(m.a, m.b, played)
        for team, lineup in ((m.a, la), (m.b, lb)):
            if lineup:
                state.lineup[team] = set(lineup)
    return Replay(state, np.array(X), np.array(y), np.array(owner), pool_rows)


def fit(X, y, classifier=None):
    """Every map is shown from both sides, so team order cannot matter."""
    model = make_pipeline(StandardScaler(), classifier or LogisticRegression(max_iter=2000))
    return model.fit(np.vstack([X, -X]), np.concatenate([y, 1 - y]))


def win_chance(model, rows):
    return (model.predict_proba(rows)[:, 1] + 1 - model.predict_proba(-rows)[:, 1]) / 2


def choose_maps(chances, best_of):
    """Teams take turns picking their best map; the decider is the average of what is left."""
    left = sorted(chances)
    picks = []
    for i in range(best_of - 1):
        if len(left) > 1:
            picks.append(left.pop(-1 if i % 2 == 0 else 0))
    return picks + [float(np.mean(left))] * (best_of - len(picks))


def series_chance(map_chances):
    """Chance of winning most of the maps."""
    dist = np.array([1.0])
    for p in map_chances:
        dist = np.convolve(dist, [1 - p, p])
    return float(dist[(len(map_chances) + 1) // 2:].sum())


def title_odds(teams, bo3, bo5, runs=20000, seed=0):
    """Random-seeded single elimination: best of 3, with a best-of-5 final."""
    rng, titles = np.random.default_rng(seed), Counter()
    for _ in range(runs):
        field = [teams[i] for i in rng.permutation(len(teams))]
        while len(field) > 1:
            odds = bo5 if len(field) == 2 else bo3
            extra = len(field) - 2 ** int(np.log2(len(field)))
            playing = field[:2 * extra] if extra else field  # play-ins for uneven fields
            waiting = field[2 * extra:] if extra else []
            field = waiting + [a if rng.random() < odds[a, b] else b
                               for a, b in zip(playing[::2], playing[1::2])]
        titles[field[0]] += 1
    return {t: titles[t] / runs for t in teams}


def matchup(model, state, a, b):
    """-> ({map: chance a wins}, best-of-3 chance, best-of-5 chance) using the latest lineups."""
    la, lb = (sorted(state.lineup.get(t, [])) for t in (a, b))
    pool = state.map_pool()
    chances = win_chance(model, np.array([state.features(a, b, name, la, lb) for name in pool]))
    return (dict(zip(pool, chances)), series_chance(choose_maps(chances, 3)),
            series_chance(choose_maps(chances, 5)))


def main():
    ap = argparse.ArgumentParser(description="Predict matches and events")
    ap.add_argument("--db", default="sample.db")
    sub = ap.add_subparsers(dest="command", required=True)
    one = sub.add_parser("match", help="chance of one team beating another")
    one.add_argument("a")
    one.add_argument("b")
    many = sub.add_parser("event", help="title odds")
    many.add_argument("teams", nargs="*", help="default: every tier-1 team")
    args = ap.parse_args()

    try:
        db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
        rows = db.execute("select id, name, tier1 from teams").fetchall()
    except sqlite3.OperationalError:
        sys.exit(f"Cannot read {args.db}. Run: python sample_data.py")
    names = {i: n for i, n, _ in rows}
    ids = {n.lower(): i for i, n, _ in rows}
    tier1 = {i for i, _, t in rows if t}

    def find(name):
        return ids.get(name.lower()) or sys.exit(f"Unknown team {name!r}. Teams: {', '.join(sorted(names.values()))}")

    chosen = [find(n) for n in ([args.a, args.b] if args.command == "match" else args.teams)] or sorted(tier1)
    if len(set(chosen)) != len(chosen) or len(chosen) < 2:
        sys.exit("Choose at least two different teams.")
    past = replay(load_matches(db), tier1)
    model = fit(past.X, past.y)

    if args.command == "match":
        a, b = chosen
        per_map, p3, p5 = matchup(model, past.state, a, b)
        print(f"{names[a]} vs {names[b]}   Elo {past.state.elo[a]:.0f} vs {past.state.elo[b]:.0f}")
        print(f"{names[a]} wins: best of 3 {p3:.1%}, best of 5 {p5:.1%}")
        print("Per map:", ", ".join(f"{m} {p:.0%}" for m, p in sorted(per_map.items(), key=lambda x: -x[1])))
        return
    bo3, bo5 = {}, {}
    for a, b in combinations(chosen, 2):
        _, p3, p5 = matchup(model, past.state, a, b)
        bo3[a, b], bo3[b, a], bo5[a, b], bo5[b, a] = p3, 1 - p3, p5, 1 - p5
    odds = title_odds(chosen, bo3, bo5)
    for t in sorted(odds, key=lambda t: -odds[t]):
        print(f"{names[t]:22s} {odds[t]:6.1%}   Elo {past.state.elo[t]:.0f}")


if __name__ == "__main__":
    main()
