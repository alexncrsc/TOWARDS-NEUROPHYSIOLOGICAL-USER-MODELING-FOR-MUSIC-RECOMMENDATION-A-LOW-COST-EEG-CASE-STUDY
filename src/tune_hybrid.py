"""Nested hyperparameter selection for the hybrid CNN-Transformer (track-grouped).

Outer loop: StratifiedGroupKFold(5) by track (identical folds to run_cv.py 'track').
Inner loop: within each outer training set, a track-grouped 3-fold split; every config is scored by
mean inner-validation accuracy; the best config is retrained on the full outer training set (with a
track-grouped 20% early-stopping split) and evaluated once on the untouched outer test fold.
Output: results/oof_track_hybrid_tuned.csv and results/tune_hybrid.json (chosen config per fold).
"""
import os, json, itertools, sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from common import load_s1, window_features
from models import train_model

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
GRID = [dict(lr=lr, logc=lc, blocks=b, conv_drop=cd)
        for lr, lc, b, cd in itertools.product([5e-4, 1e-3], [False, True], [1, 3], [0.5, 0.7])]


def main(seeds):
    meta, X = load_s1(); y = meta.label.values; W = window_features(X); g = meta.track_id.values
    rows, chosen = [], []
    for seed in seeds:
        for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42 + seed).split(W, y, g)):
            t0 = time.time()
            inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(tr, y[tr], g[tr]))
            scores = []
            for hp in GRID:
                accs = []
                for a, b in inner:
                    a, b = tr[a], tr[b]
                    p = train_model('hybrid', W[a], y[a], W[b], y[b], seed=seed, hp=hp)(W[b])
                    accs.append(((p >= .5) == y[b]).mean())
                scores.append(np.mean(accs))
            best = GRID[int(np.argmax(scores))]
            a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(tr, y[tr], g[tr]))
            p = train_model('hybrid', W[tr[a]], y[tr[a]], W[tr[b]], y[tr[b]], seed=seed, hp=best)(W[te])
            acc = ((p >= .5) == y[te]).mean()
            chosen.append(dict(seed=seed, fold=k, hp=best, inner_acc=float(max(scores)), test_acc=float(acc)))
            print(f'seed{seed} fold{k}: best={best} inner={max(scores):.3f} test={acc:.3f} ({time.time() - t0:.0f}s)', flush=True)
            rows += [dict(idx=int(i), fold=k, seed=seed, prob=float(q)) for i, q in zip(te, p)]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'oof_track_hybrid_tuned.csv'), index=False)
        json.dump(chosen, open(os.path.join(OUT, 'tune_hybrid.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main([int(s) for s in sys.argv[1:]] or [0, 1, 2])
