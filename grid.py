"""Load official VCT results from GRID (Riot Open Access) into grid.db.

  python grid.py                         # everything since 2024, then only new matches
  python grid.py --since 2026-08-01      # start from another date
  python grid.py --limit 5               # stop after 5 matches
  python predictor.py --db grid.db event

GRID limits how many matches can be read per minute, so the first run takes hours. It can be
stopped at any time: finished matches are kept and the next run carries on. Results from
before mid-2024 have fewer player stats.

You need your own key. It is read from the GRID_API_KEY environment variable or, on a Mac,
from the Keychain. Never put it, or grid.db, in this project's repository.
"""
import argparse
import http.client
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from predictor import SCHEMA

HOST = "api-op.grid.gg"
CENTRAL, STATE = "/central-data/graphql", "/live-data-feed/series-state/graphql"
TOP_LEAGUE = re.compile(r"(VCT (Americas|EMEA|Pacific|CN|Masters) - |VALORANT Masters - |Champions - )")

TOURNAMENTS = """query($name: String!, $title: ID!, $after: String) {
  page: tournaments(first: 50, after: $after, filter: {name: {contains: $name}, titleId: $title}) {
    pageInfo { hasNextPage endCursor } edges { node { id name } } } }"""

SERIES = """query($filter: SeriesFilter, $after: String) {
  page: allSeries(first: 50, after: $after, filter: $filter, orderBy: StartTimeScheduled, orderDirection: ASC) {
    pageInfo { hasNextPage endCursor }
    edges { node { id startTimeScheduled recreatedAs teams { baseInfo { id name } } } } } }"""

RESULT = """query($id: ID!) { seriesState(id: $id) { finished valid format teams { id score }
  games { sequenceNumber finished map { name }
    teams { id score players { id kills deaths killAssistsGiven
      ... on GamePlayerStateValorant { headshots damageDealt } } }
    segments { type teams { players { id kills deaths killAssistsGiven firstKill } } } } } }"""


# Older results lack these fields, and GRID then refuses the whole query. Version -> field.
NEWER_FIELDS = {"3.10": "firstKill", "3.29": "... on GamePlayerStateValorant { headshots damageDealt }"}


# Other spellings of one player's name, checked by hand against GRID's match line-ups.
SPELLINGS = {"a4rt": "art", "knightt": "knight"}


class GridError(Exception):
    """GRID answered, but with an error."""


def api_key():
    key = os.environ.get("GRID_API_KEY", "").strip()
    if not key and sys.platform == "darwin":
        key = subprocess.run(["security", "find-generic-password", "-s", "grid-api-key", "-w"],
                             capture_output=True, text=True).stdout.strip()
    return key or sys.exit("No API key found. Set GRID_API_KEY, or save it in the Mac Keychain as grid-api-key.")


def send(path, payload, key):
    # http.client does not follow redirects, so the key can only ever go to HOST.
    link = http.client.HTTPSConnection(HOST, timeout=60)
    try:
        link.request("POST", path, json.dumps(payload), {"Content-Type": "application/json", "x-api-key": key})
        reply = link.getresponse()
        return reply.status, reply.headers, reply.read().decode(errors="replace")
    finally:
        link.close()


def query(path, text, key, **variables):
    """Run one GraphQL query, waiting whenever GRID says the limit is used up."""
    for attempt in range(4):
        try:
            status, headers, body = send(path, {"query": text, "variables": variables}, key)
        except (OSError, http.client.HTTPException):
            if attempt == 3:
                raise
            time.sleep(5)
            continue
        wait = int(headers.get("x-ratelimit-reset") or 60) + 1
        limited = status == 429 or "ENHANCE_YOUR_CALM" in body
        if limited or headers.get("x-ratelimit-remaining") == "0":
            time.sleep(wait)
        if not limited:
            break
    try:
        answer = json.loads(body)
    except ValueError:
        answer = {}
    errors = sorted({e.get("message", "unknown error") for e in answer.get("errors") or []})
    if status != 200 or errors or not answer.get("data"):
        raise GridError(f"GRID answered {status}: {'; '.join(errors) or body[:200]}")
    return answer["data"]


def result(series_id, key):
    try:
        return query(STATE, RESULT, key, id=series_id)["seriesState"]
    except GridError as e:
        missing = [field for version, field in NEWER_FIELDS.items() if f"from version {version}" in str(e)]
        if not missing:
            raise
    text = RESULT
    for field in missing:
        text = text.replace(field, "")
    return query(STATE, text, key, id=series_id)["seriesState"]


def pages(text, key, **variables):
    after = None
    while True:
        page = query(CENTRAL, text, key, after=after, **variables)["page"]
        yield from (e["node"] for e in page["edges"])
        if not page["pageInfo"]["hasNextPage"]:
            return
        after = page["pageInfo"]["endCursor"]


def list_series(key, since):
    title = next(t["id"] for t in query(CENTRAL, "{ titles { id name } }", key)["titles"]
                 if t["name"].lower() == "valorant")
    events = {t["id"] for word in ("VCT", "Masters", "Champions")
              for t in pages(TOURNAMENTS, key, name=word, title=title) if TOP_LEAGUE.match(t["name"])}
    until = datetime.now(timezone.utc) - timedelta(hours=12)
    wanted = {"titleIds": {"in": [title]}, "types": ["ESPORTS"], "tournament": {"id": {"in": sorted(events)}},
              "startTimeScheduled": {"gte": f"{since}T00:00:00Z", "lte": until.strftime("%Y-%m-%dT%H:%M:%SZ")}}
    return [s for s in pages(SERIES, key, filter=wanted) if not s.get("recreatedAs")]


def rows(series, state):
    """-> (match row, [(map row, [player rows])]) without map ids, or a string saying why not."""
    if not state or not state["finished"] or not state["valid"]:
        return "no finished, valid result"
    if len(state["teams"]) != 2:
        return "does not have two teams"
    (a, score_a), (b, score_b) = ((int(t["id"]), t["score"]) for t in state["teams"])
    maps = []
    for g in sorted(state["games"], key=lambda g: g["sequenceNumber"]):
        teams = {int(t["id"]): t for t in g["teams"]}
        if not g["finished"] or set(teams) != {a, b} or teams[a]["score"] == teams[b]["score"]:
            continue
        ra, rb = teams[a]["score"], teams[b]["score"]
        first, useful = {}, {}
        for segment in g["segments"]:
            for p in (p for t in segment["teams"] for p in t["players"] if segment["type"] == "round"):
                if "firstKill" in p:
                    first[p["id"]] = first.get(p["id"], 0) + p["firstKill"]
                helped = p["kills"] > 0 or p["killAssistsGiven"] > 0 or p["deaths"] == 0
                useful[p["id"]] = useful.get(p["id"], 0) + helped
        players = []
        for team, t in teams.items():
            for p in t["players"]:
                damage = p.get("damageDealt")
                if not (p["kills"] or p["deaths"] or p["killAssistsGiven"] or damage):  # a substitute who did not play
                    continue
                # GRID has no rating or ACS. Two columns differ from the usual definition:
                # kast leaves out traded deaths, and hs is headshots per 100 damage.
                adr = damage / (ra + rb) if damage is not None else None
                headshots = 100 * p["headshots"] / damage if damage else None
                kast = 100 * useful[p["id"]] / (ra + rb) if useful else None
                players.append((int(p["id"]), team, None, None, kast, adr, headshots, p["kills"], p["deaths"],
                                p["killAssistsGiven"], first[p["id"]] if first else None, None))
        maps.append(((len(maps) + 1, g["map"]["name"].title(), ra, rb), players))
    if not maps or score_a == score_b:
        return "no usable maps"
    best_of = int(state["format"].rsplit("-", 1)[-1])
    return (int(series["id"]), series["startTimeScheduled"], best_of, a, b, score_a, score_b), maps


def save(db, series, match, maps):
    with db:  # a match is stored completely or not at all
        for t in series["teams"]:
            name = re.sub(r" \(\d+\)$", "", t["baseInfo"]["name"])  # GRID writes "LOUD (1)"
            if db.execute("select 1 from teams where name=? and id<>?", (name, int(t["baseInfo"]["id"]))).fetchone():
                name = t["baseInfo"]["name"]
            # Only top-league events are loaded, so every team here is tier 1.
            db.execute("insert or replace into teams values(?,?,1)", (int(t["baseInfo"]["id"]), name))
        db.execute("insert into matches values(?,?,?,?,?,?,?)", match)
        for row, players in maps:
            map_id = db.execute("insert into maps values(null,?,?,?,?,?)", (match[0], *row)).lastrowid
            db.executemany(f"insert into player_maps values({','.join('?' * 13)})", [(map_id, *p) for p in players])


def name_players(db, key):
    """Look up the name of every player who does not have one yet."""
    db.execute("create table if not exists players(id integer primary key, name text, person int)")
    ids = [i for i, in db.execute("select distinct player_id from player_maps except select id from players")]
    for n in range(0, len(ids), 50):  # 50 players per request, because GRID limits requests
        wanted = " ".join(f'p{i}: player(id: "{i}") {{ nickname }}' for i in ids[n:n + 50])
        found = query(CENTRAL, "{ " + wanted + " }", key)
        with db:  # GRID renames old profiles to "Kai_archived_2026_12_16"
            db.executemany("insert into players(id, name) values(?,?)", [
                (int(alias[1:]), re.sub(r"_archived_[\d_]+$", "", p["nickname"]).strip())
                for alias, p in found.items() if p])


def link_players(db):
    """GRID gives some players several ids. Set person to the lowest id of the same player.

    Two ids are one person if the names match, they share a team and never played the same map."""
    teams, maps, people = defaultdict(set), defaultdict(set), defaultdict(list)
    for player, team, map_id in db.execute("select player_id, team_id, map_id from player_maps"):
        teams[player].add(team)
        maps[player].add(map_id)
    with db:
        for player, name in db.execute("select id, name from players order by id").fetchall():
            name = re.sub(r"^[A-Z0-9]{2,4} ", "", name).lower().rstrip("1")  # "TS JessieVash1" -> "jessievash"
            same = people[SPELLINGS.get(name, name)]
            person = next((p for p in same if teams[p] & teams[player] and not maps[p] & maps[player]), player)
            if person == player:
                same.append(player)
            else:
                teams[person] |= teams[player]
                maps[person] |= maps[player]
            db.execute("update players set person=? where id=?", (person, player))


def update(db, key, since=None, limit=None):
    if not db.execute("select 1 from sqlite_master where name='matches'").fetchone():
        db.executescript(SCHEMA + "create table skipped(id integer primary key, reason text);")
    latest = db.execute("select max(date) from matches").fetchone()[0]
    if not since:  # look back two weeks for results that arrived late
        since = str(datetime.fromisoformat(latest).date() - timedelta(days=14)) if latest else "2024-01-01"
    done = {i for i, in db.execute("select id from matches union select id from skipped")}
    todo = [s for s in list_series(key, since) if int(s["id"]) not in done][:limit]
    print(f"{len(todo)} matches to load since {since}", flush=True)
    settled = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
    for n, s in enumerate(todo, 1):
        label = f"{n}/{len(todo)} {s['startTimeScheduled'][:10]} {' vs '.join(t['baseInfo']['name'] for t in s['teams'])}"
        try:
            found = rows(s, result(s["id"], key))
        except GridError as e:
            if "authorized" in str(e):  # the key itself is the problem
                raise
            found = str(e)
        if isinstance(found, str):
            print(f"{label}: skipped, {found}", flush=True)
            if s["startTimeScheduled"] < settled:  # old enough that the answer will not change
                with db:
                    db.execute("insert into skipped values(?,?)", (int(s["id"]), found))
            continue
        save(db, s, *found)
        print(f"{label}: {found[0][5]}-{found[0][6]}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Load official VCT results from GRID")
    ap.add_argument("--db", default="grid.db")
    ap.add_argument("--since", type=lambda s: str(datetime.strptime(s, "%Y-%m-%d").date()), help="YYYY-MM-DD")
    ap.add_argument("--limit", type=int, help="load at most this many matches")
    args = ap.parse_args()
    db = sqlite3.connect(args.db)
    try:
        key = api_key()
        update(db, key, args.since, args.limit)
        name_players(db, key)
        link_players(db)
    except KeyboardInterrupt:
        print("\nStopped. Run it again to carry on.")
    except (GridError, OSError, http.client.HTTPException) as e:
        sys.exit(f"{e}\nMatches loaded so far are kept.")
    counts = [db.execute(f"select count(*) from {t}").fetchone()[0] for t in ("matches", "maps", "player_maps")]
    print("{}: {} matches, {} maps, {} player rows".format(args.db, *counts))


if __name__ == "__main__":
    main()
