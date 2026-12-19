"""Compare Elo alone, logistic regression and neural nets on matches they have not seen.

  python compare_models.py [database]        (default sample.db, about a minute)

Five rounds: train on the first 50% of matches and test on the next 10%, then 60%, and so on.
"""
import os
import sqlite3
import sys

os.environ["PYTHONWARNINGS"] = "ignore"  # the unregularized net stops before it settles, on purpose

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from predictor import FEATURES, choose_maps, fit, load_matches, replay, series_chance, win_chance

SEEDS = range(5)  # neural nets start from random weights, so average five of them
FOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
REFERENCE = "Logistic regression"


def net(layers, alpha):
    return lambda seed: MLPClassifier(layers, alpha=alpha, max_iter=300, random_state=seed)


ALL = list(range(len(FEATURES)))
NO_TIER = [i for i in ALL if FEATURES[i] != "tier1"]
MODELS = {  # name -> (features used, how to build it, seeds)
    "Elo only": ([0], lambda seed: LogisticRegression(), [0]),
    "Logistic regression, no tier1": (NO_TIER, lambda seed: LogisticRegression(max_iter=2000), [0]),
    REFERENCE: (ALL, lambda seed: LogisticRegression(max_iter=2000), [0]),
    "Neural net (8)": (ALL, net((8,), 1.0), SEEDS),
    "Neural net (32, 16)": (ALL, net((32, 16), 1.0), SEEDS),
    "Neural net (128, 64)": (ALL, net((128, 64), 1.0), SEEDS),
    "Neural net (128, 64), unregularized": (ALL, net((128, 64), 0.0001), SEEDS),
}


def evaluate(name, seed, start, data, best_of):
    cols, build, _ = MODELS[name]
    lo, hi = int(start * len(best_of)), int((start + 0.1) * len(best_of))
    train = data.owner < lo
    X, y = data.X[train][:, cols], data.y[train]
    model = fit(X, y, build(seed))
    series = [series_chance(choose_maps(win_chance(model, data.pool_rows[i][:, cols]), best_of[i]))
              for i in range(lo, hi)]
    return series, np.mean((win_chance(model, X) > 0.5) == y)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "sample.db"
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        tier1 = {i for i, in db.execute("select id from teams where tier1")}
    except sqlite3.OperationalError:
        sys.exit(f"Cannot read {path}. Run: python sample_data.py")
    matches = load_matches(db)
    data = replay(matches, tier1)._replace(state=None)
    best_of = [m.best_of for m in matches]
    won = np.concatenate([[m.a_won for m in matches[int(f * len(matches)):int((f + 0.1) * len(matches))]] for f in FOLDS])

    jobs = [(n, s, f) for n, (_, _, seeds) in MODELS.items() for s in seeds for f in FOLDS]
    results = dict(zip(jobs, Parallel(n_jobs=4)(delayed(evaluate)(*j, data, best_of) for j in jobs)))
    hits, losses = {}, {}
    print(f"{len(won)} test series\n\n{'model':36s} {'series right':>12s} {'log loss':>9s} {'training maps right':>20s}")
    for n, (_, _, seeds) in MODELS.items():
        p = np.array([np.concatenate([results[n, s, f][0] for f in FOLDS]) for s in seeds])
        hits[n] = ((p > 0.5) == won).mean(axis=0)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        losses[n] = -np.where(won == 1, np.log(p), np.log(1 - p)).mean(axis=0)
        trained = np.mean([results[n, s, f][1] for s in seeds for f in FOLDS])
        print(f"{n:36s} {hits[n].mean():12.1%} {losses[n].mean():9.3f} {trained:20.1%}")

    # Redraw the test series 5,000 times to see which gaps could be luck.
    draws = np.random.default_rng(0).integers(0, len(won), (5000, len(won)))
    print(f"\nAccuracy compared with {REFERENCE.lower()} (95% range):")
    for n in MODELS:
        if n != REFERENCE:
            gap = (hits[n] - hits[REFERENCE]) * 100
            low, high = np.percentile(gap[draws].mean(axis=1), [2.5, 97.5])
            print(f"  {n:36s} {gap.mean():+5.1f} points ({low:+.1f} to {high:+.1f})")


if __name__ == "__main__":
    main()
