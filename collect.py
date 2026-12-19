"""Turn hand-typed results in data/ into my.db, checking for typing mistakes.

  python collect.py
  python predictor.py --db my.db match "Team A" "Team B"

data/teams.csv    one row per team. tier1 is 1 for top-league teams, otherwise 0
data/maps.csv     one row per map, in the order played. source says where you saw the result
data/players.csv  optional: one row per player per map. Leave a stat blank if you did not see it
"""
import csv
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from predictor import SCHEMA

STATS = ["rating", "acs", "kast", "adr", "hs", "kills", "deaths", "assists", "first_kills", "first_deaths"]


def read(path):
    """-> [(where, row)], with spaces trimmed. where is used in error messages."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [(f"{Path(path).name} line {n}", {k: (v or "").strip() for k, v in row.items() if k})
                for n, row in enumerate(csv.DictReader(f), 2)]


def build(folder, db):
    """Fill db from the CSV files. -> list of problems; only use db if it is empty."""
    folder, problems = Path(folder), []
    db.executescript(SCHEMA)
    teams = {}
    for where, r in read(folder / "teams.csv"):
        if not r["team"] or r["team"].lower() in teams or r["tier1"] not in ("0", "1"):
            problems.append(f"{where}: needs a new team name, and tier1 as 0 or 1")
            continue
        teams[r["team"].lower()] = len(teams) + 1
        db.execute("insert into teams values(?,?,?)", (len(teams), r["team"], int(r["tier1"])))

    matches, map_ids = defaultdict(list), {}
    for where, r in read(folder / "maps.csv"):
        try:
            date.fromisoformat(r["date"])
            a, b = teams[r["team_a"].lower()], teams[r["team_b"].lower()]
            row = (int(r["match"]), r["date"], int(r["best_of"]), a, b, int(r["rounds_a"]), int(r["rounds_b"]))
        except KeyError as e:
            problems.append(f"{where}: {e} is not in teams.csv (or a column is missing)")
            continue
        except ValueError as e:
            problems.append(f"{where}: {e}")
            continue
        low, high = sorted(row[5:])
        name, key = r["map"].title(), (row[0], r["map"].lower())
        if a == b:
            problems.append(f"{where}: a team cannot play itself")
        if not (high == 13 and 0 <= low <= 11 or high > 13 and high - low == 2):
            problems.append(f"{where}: {row[5]}-{row[6]} is not a finished map score")
        if not name or key in map_ids:
            problems.append(f"{where}: map is blank or already entered for this match")
            continue
        if not r["source"]:
            problems.append(f"{where}: say where you saw this result in source")
        map_ids[key] = (len(map_ids) + 1, {a, b})
        matches[row[0]].append(row)
        db.execute("insert into maps values(?,?,?,?,?,?)",
                   (len(map_ids), row[0], len(matches[row[0]]), name, row[5], row[6]))

    for match, rows in matches.items():
        if len({r[1:5] for r in rows}) > 1:
            problems.append(f"match {match}: date, best_of and teams must be the same on every row")
            continue
        _, day, best_of, a, b = rows[0][:5]
        wins = [sum(r[5] > r[6] for r in rows), sum(r[5] < r[6] for r in rows)]
        if best_of not in (1, 3, 5) or max(wins) != best_of // 2 + 1:
            problems.append(f"match {match}: {wins[0]}-{wins[1]} is not a finished best of {best_of}")
        db.execute("insert into matches values(?,?,?,?,?,?,?)", (match, day, best_of, a, b, *wins))

    players, lineups, seen = {}, Counter(), set()
    stats_file = folder / "players.csv"
    for where, r in read(stats_file) if stats_file.exists() else []:
        try:
            map_id, playing = map_ids[int(r["match"]), r["map"].lower()]
            team = teams[r["team"].lower()]
            stats = [float(r[s]) if r.get(s) else None for s in STATS]
        except KeyError as e:
            problems.append(f"{where}: {e} is not in maps.csv or teams.csv (or a column is missing)")
            continue
        except ValueError as e:
            problems.append(f"{where}: {e}")
            continue
        player = players.setdefault(r["player"].lower(), len(players) + 1)
        if team not in playing or not r["player"] or (map_id, player) in seen:
            problems.append(f"{where}: wrong team for this map, or player is blank or entered twice")
            continue
        seen.add((map_id, player))
        lineups[map_id, team, f"match {r['match']} {r['map']}, {r['team']}".lower()] += 1
        db.execute(f"insert into player_maps(map_id, player_id, team_id, {', '.join(STATS)}) "
                   f"values({','.join('?' * 13)})", (map_id, player, team, *stats))
    problems += [f"{label}: has {n} players, needs 5" for (_, _, label), n in lineups.items() if n != 5]
    return problems or ([] if matches else ["No matches in maps.csv yet"])


def main():
    db = sqlite3.connect(":memory:")
    problems = build(Path(__file__).parent / "data", db)
    if problems:
        sys.exit("my.db was not changed. Fix these first:\n  " + "\n  ".join(problems))
    with sqlite3.connect("my.db") as out:
        db.commit()
        db.backup(out)  # replaces whatever my.db held
    count = [db.execute(f"select count(*) from {t}").fetchone()[0] for t in ("matches", "maps", "player_maps")]
    print("Wrote my.db: {} matches, {} maps, {} player rows".format(*count))


if __name__ == "__main__":
    main()
