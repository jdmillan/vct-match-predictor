# VALORANT Match Predictor

Predicts who wins professional VALORANT matches and tournaments, using team ratings and
each player's individual stats.

On 587 professional series it had not seen, it picked the winner **67%** of the time.
A coin flip gets 50%, and an Elo rating alone gets 63.5%.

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

## Results

Each model was trained on older matches and tested on the next batch, in five rounds
(1,184 matches from December 2025 to December 2026, 587 series tested).

| Model | Series right | Log loss (lower is better) | Right on its own training maps |
|---|---|---|---|
| Elo only | 63.5% | 0.644 | 56.4% |
| Logistic regression without the tier feature | 65.6% | 0.638 | 58.0% |
| **Logistic regression (used here)** | **67.1%** | 0.637 | 58.2% |
| Neural net (8) | 67.3% | 0.631 | 58.4% |
| Neural net (32, 16) | 67.5% | 0.628 | 59.1% |
| Neural net (128, 64) | 67.2% | 0.633 | 60.1% |
| Neural net (128, 64), unregularized | 54.6% | 1.369 | 90.7% |

`compare_models.py` runs this comparison. On the sample data the numbers will differ,
because those matches are invented.

## What I learned

- **A bigger model did not help.** The three regularized neural nets are within half a point
  of logistic regression, well inside what luck could explain. I kept the simpler model
  because its weights can be read.
- **Memorizing is not learning.** The unregularized net got 91% of its training maps right
  and only 55% of new series.
- **Stats depend on the opponent.** Teams from lower leagues looked too strong because their
  players' stats came from weaker opponents. The `tier1` feature measures how much of a
  lineup's recent play was for top-league teams. It follows players rather than teams, so a
  new team that signs experienced players is judged fairly. It added 1.5 points, which is
  encouraging but not conclusive (95% range: -0.3 to +3.4).
- **One test period can mislead.** An early version scored 70% on the newest matches alone.
  Testing over five periods brought that down to about 65%.

## Limitations

- Tournament brackets use random seeding and single elimination.
- Map bans are not modelled; teams are assumed to pick their best maps.
- Players with no history are given average stats.
- It can miss badly. An earlier version picked only 13 of 25 series at one event.

## The data

The results above come from match data I first pulled from a stats website. I later found
that its terms do not allow that, so I stopped collecting from it and the data is **not
included** here.

`collect.py` is for replacing it with results typed in by hand from match broadcasts:

1. Add each team to `data/teams.csv`, and each map to `data/maps.csv` with a note of where
   you saw the result. Player stats in `data/players.csv` are optional.
2. Run `python collect.py`. It checks for typing mistakes, then writes `my.db`.
3. Run `python predictor.py --db my.db event`.

## Files

| File | What it does |
|---|---|
| `predictor.py` | Ratings, features, model, series and event predictions |
| `compare_models.py` | Tests Elo, logistic regression and neural nets on unseen matches |
| `collect.py` | Checks hand-typed results in `data/` and turns them into a database |
| `sample_data.py` | Creates the invented sample data |
| `test_predictor.py` | Checks the maths, and that no future results leak into predictions |

Not affiliated with or endorsed by Riot Games.
