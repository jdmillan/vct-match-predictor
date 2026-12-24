# VALORANT Match Predictor

Loads professional VALORANT match data into a database and predicts who wins matches and
tournaments, using team ratings and each player's individual stats.

**Status:** the data loader works on official match data. The models are shown here on
invented data only, because GRID, the data provider, requires written approval before its
data is used to train or test machine learning models. An earlier version of this page
reported results on real matches. I removed them when I noticed that rule, and will only
report them again if GRID approves.

## Try it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python sample_data.py
python predictor.py match "Amber Foxes" "Cobalt Owls"
python predictor.py event
```

`sample_data.py` invents the teams, players and results, so you can run everything
without any real match data.

## How it works

1. **Replay the past.** Matches are read in date order. After each map, every team's
   [Elo rating](https://en.wikipedia.org/wiki/Elo_rating_system), form, map record and
   player history is updated.
2. **Compare the two teams** just before each match: rating, win rate on the map, last 10
   maps, head-to-head record, new players, and the lineup's average stats.
3. **Predict one map** with logistic regression.
4. **Predict the series.** Each team picks its best maps in turn, and the map chances are
   combined into a best-of-3 or best-of-5 chance.
5. **Predict the event** by simulating the bracket 20,000 times.

## Results on invented data

These numbers show that the code works. **They say nothing about real matches**, because
`sample_data.py` invented the teams, players and results.

Each model was trained on older matches and tested on the next batch, in five rounds
(600 invented matches, 299 series tested).

| Model | Series right | Log loss (lower is better) | Right on its own training maps |
|---|---|---|---|
| Elo only | 74.6% | 0.546 | 59.2% |
| **Logistic regression (used here)** | **74.2%** | 0.545 | 63.7% |
| Neural net (8) | 74.2% | 0.543 | 63.7% |
| Neural net (32, 16) | 73.5% | 0.544 | 64.6% |
| Neural net (128, 64) | 73.6% | 0.548 | 65.4% |
| Neural net (128, 64), unregularized | 64.5% | 0.751 | 85.4% |

To get this table yourself, run `python compare_models.py` after `python sample_data.py`.

## What I learned

- **Read the data terms first.** I had to replace my first data source, and then remove
  results, because I checked the rules too late.
- **Memorizing is not learning.** The unregularized net got 85% of its training maps right,
  but did much worse than the others on new series.
- **A bigger model is not automatically better.** The three regularized nets did about as
  well as logistic regression, whose weights are easier to read.
- **Official data still needs cleaning.** GRID gives some players more than one ID, so I
  linked 11 extra IDs to the right player. Two IDs are linked only if the names match, they
  share a team and never played the same map.

## Limitations

- Tournament brackets use random seeding and single elimination.
- Map bans are not modelled; teams are assumed to pick their best maps.
- Players with no history are given average stats.

## The data

My first version used match data I pulled from a stats website. I later found that its
terms do not allow that, so I stopped collecting from it and rebuilt the project on an
official source. No match data is included in this repository.

**Official results from [GRID](https://grid.gg/riot-open-access/)**, Riot's data partner.
`python grid.py` loads top-league matches since 2024 into `grid.db`, using your own free key.
The first run takes several hours because of GRID's request limit. About 4% of matches were
skipped, mostly because GRID marks them invalid or unfinished, and 2024 matches have fewer
player stats.

Before running the models on `grid.db`, check
[GRID's terms](https://cdn.grid.gg/gridgg/terms_and_conditions.pdf) (clause 8.3 covers
machine learning). Never share the data itself or your key.

**Results typed in by hand** from match broadcasts, with `collect.py`:

1. Add each team to `data/teams.csv`, and each map to `data/maps.csv` with a note of where
   you saw the result. Player stats in `data/players.csv` are optional.
2. Run `python collect.py`. It checks for typing mistakes, then writes `my.db`.
3. Run `python predictor.py --db my.db event`.

## Files

| File | What it does |
|---|---|
| `predictor.py` | Ratings, features, model, series and event predictions |
| `compare_models.py` | Tests Elo, logistic regression and neural nets on unseen matches |
| `grid.py` | Loads official match results from GRID into a database |
| `collect.py` | Checks hand-typed results in `data/` and turns them into a database |
| `sample_data.py` | Creates the invented sample data |
| `test_predictor.py` | Checks the maths, and that no future results leak into predictions |

This project is not endorsed or sponsored by Riot Games or GRID.
