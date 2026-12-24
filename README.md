# VALORANT Match Predictor

Predicts who wins professional VALORANT matches and tournaments, using team ratings and
each player's individual stats.

On 687 top-league series it had not seen, it picked the winner **59%** of the time.
A coin flip gets 50%, and an Elo rating alone gets 58%. Top-league teams are closely
matched, so most series are hard to call.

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
(1,373 top-league matches from February 2024 to October 2026, 687 series tested). The
matches are official results from GRID.

| Model | Series right | Log loss (lower is better) | Right on its own training maps |
|---|---|---|---|
| Elo only | 58.2% | 0.676 | 56.5% |
| **Logistic regression (used here)** | **58.8%** | 0.669 | 57.1% |
| Neural net (8) | 58.8% | 0.668 | 57.5% |
| Neural net (32, 16) | 59.4% | 0.667 | 57.5% |
| Neural net (128, 64) | 59.4% | 0.667 | 57.5% |
| Neural net (128, 64), unregularized | 53.9% | 1.163 | 88.3% |

`compare_models.py` runs this comparison. On the sample data the numbers will differ,
because those matches are invented.

## What I learned

- **The easy matches were flattering the score.** On my first dataset, which included lower
  leagues, the model got 67% right. Split up, that was 62% when two top-league teams met
  and 74% in the other matches. On top-league matches alone, from a new source, it is 59%.
- **Player stats have not proved their worth yet.** Logistic regression beat Elo alone by
  0.6 points, which could be luck (95% range: -1.9 to +3.1).
- **A bigger model did not help.** The best regularized neural nets are 0.6 points ahead of
  logistic regression, which could also be luck. I kept the simpler model because its
  weights can be read.
- **Memorizing is not learning.** The unregularized net got 88% of its training maps right
  and only 54% of new series.
- **One test period can mislead.** The five rounds ranged from 53% to 64% right.
- **Clean data does not always raise the score.** GRID gives some players more than one ID,
  so the model saw them as strangers. Linking 11 extra IDs to the right player changed 12
  picks and moved accuracy from 59.1% to 58.8%, two series fewer. That is too small to mean
  anything, and I kept the fix because it is correct.

## Limitations

- Tournament brackets use random seeding and single elimination.
- Map bans are not modelled; teams are assumed to pick their best maps.
- Players with no history are given average stats.
- It can miss badly. An earlier version picked only 13 of 25 series at one event.
- The `tier1` feature has no effect on the GRID data, where every team is in a top league.

## The data

My first version used match data I pulled from a stats website. I later found that its
terms do not allow that, so I stopped collecting from it and rebuilt the project on an
official source. No match data is included in this repository.

**Official results from [GRID](https://grid.gg/riot-open-access/)**, Riot's data partner.
`python grid.py` loads top-league matches since 2024 into `grid.db`, using your own free key.
The first run takes several hours because of GRID's request limit. About 4% of matches were
skipped, mostly because GRID marks them invalid or unfinished, and 2024 matches have fewer
player stats.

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

Not affiliated with or endorsed by Riot Games.
