"""Create sample.db: a season of matches between invented teams.

Nothing here is real. Each player gets a hidden skill, and results and stats are drawn
from it at random, so the model has something true to find.
"""
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from predictor import SCHEMA

COLOURS = ["Amber", "Cobalt", "Crimson", "Ivory", "Jade", "Onyx", "Scarlet", "Silver"]
ANIMALS = ["Foxes", "Owls", "Wolves"]
MAPS = ["Ascent", "Bind", "Haven", "Icebox", "Lotus", "Split", "Sunset"]


def create(path, matches=600, seed=1):
    rng = np.random.default_rng(seed)
    names = [f"{c} {a}" for a in ANIMALS for c in COLOURS]
    n, tier1 = len(names), 16
    team_skill = rng.normal(0, 0.45, n) + np.where(np.arange(n) < tier1, 0.5, -0.5)
    skill = team_skill[:, None] + rng.normal(0, 0.35, (n, 5))
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.executemany("insert into teams values(?,?,?)", [(i + 1, t, int(i < tier1)) for i, t in enumerate(names)])
    map_id = 0
    for match_id in range(1, matches + 1):
        tier = rng.random()  # mostly tier against its own tier, sometimes mixed
        group = np.arange(tier1) if tier < 0.55 else np.arange(tier1, n) if tier < 0.85 else np.arange(n)
        a, b = rng.choice(group, 2, replace=False)
        edge, wins, position = skill[a].mean() - skill[b].mean(), [0, 0], 0
        while max(wins) < 2:
            map_id, position = map_id + 1, position + 1
            a_won = rng.random() < 1 / (1 + np.exp(-1.6 * edge))
            wins[0 if a_won else 1] += 1
            lost = int(rng.integers(3, 12))
            db.execute("insert into maps values(?,?,?,?,?,?)", (map_id, match_id, position, str(rng.choice(MAPS)),
                                                               13 if a_won else lost, lost if a_won else 13))
            for team, rival, won in ((a, b, a_won), (b, a, not a_won)):
                for slot in range(5):
                    form = skill[team, slot] - skill[rival].mean() + (0.3 if won else -0.3) + rng.normal(0, 0.6)
                    kills, deaths = max(1, round(15 + 3 * form)), max(1, round(15 - 2 * form))
                    fk, fd = rng.poisson(max(0.2, 2 + 0.4 * form)), rng.poisson(max(0.2, 2 - 0.4 * form))
                    db.execute("insert into player_maps values(?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                        map_id, int(team * 5 + slot + 1), int(team + 1), round(1 + 0.18 * form, 2),
                        round(200 + 30 * form), round(min(100, 72 + 5 * form)), round(130 + 18 * form),
                        round(float(np.clip(rng.normal(27, 6), 5, 60))), kills, deaths,
                        int(rng.poisson(6)), int(fk), int(fd)))
        day = date(2030, 1, 1) + timedelta(days=match_id * 300 // matches)
        db.execute("insert into matches values(?,?,?,?,?,?,?)", (match_id, str(day), 3, int(a + 1), int(b + 1), *wins))
    db.commit()
    return db


if __name__ == "__main__":
    out = Path("sample.db")
    if out.exists():
        sys.exit("sample.db already exists. Delete it first to make a new one.")
    create(out)
    print("Created sample.db with invented teams and results.")
