"""Fig. 4 replacement: accuracy vs. minutes of calibration data, with a TRACK-disjoint 80/20 split.
For each duration, 5 random subsets of the training tracks' trials; fixed held-out test set.
"""
import os, json, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from common import load_s1, trial_features, window_features
from run_cv import classical

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
MINUTES = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 204]   # 204 min = the whole training pool (790 trials)
if os.environ.get('LC_MINUTES'):
    MINUTES = [int(m) for m in os.environ['LC_MINUTES'].split(',')]
TRIAL_MIN = 15.5 / 60


def main(models):
    meta, X = load_s1(); y = meta.label.values
    Ftr, Fwin = trial_features(X), window_features(X)
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=7).split(X, y, meta.track_id))
    assert not set(meta.track_id[tr]) & set(meta.track_id[te])
    info = dict(train_trials=len(tr), test_trials=len(te), train_tracks=int(meta.track_id[tr].nunique()),
                test_tracks=int(meta.track_id[te].nunique()))
    print(info, flush=True)
    path = os.path.join(OUT, 'learning_curve.json')
    res = json.load(open(path)) if os.path.exists(path) else {}
    res['split'] = info
    from models import train_model, MODEL_CFG
    for model in models:
        for mins in MINUTES:
            n = min(int(round(mins / TRIAL_MIN)), len(tr))
            accs = []
            for rep in range(5):
                rng = np.random.default_rng(100 * rep + mins)
                # stratified subsample of the training trials
                if n >= len(tr):   # whole training pool: no subsampling (reps differ only in training randomness)
                    sub = tr.copy()
                else:
                    sub = np.concatenate([rng.choice(tr[y[tr] == c], n // 2 + (c == 1) * (n % 2), replace=False)
                                          for c in (0, 1)])
                if model in ('svm', 'knn', 'xgb'):
                    if n < 6:
                        accs.append(float('nan')); continue
                    clf = classical(model, rep)
                    if model == 'knn':
                        clf.set_params(kneighborsclassifier__n_neighbors=min(5, len(sub) - 1))
                    if n < 20:   # PCA(0.95) unstable on tiny sets
                        clf.set_params(pca__n_components=min(len(sub) - 1, 10))
                    p = clf.fit(Ftr[sub], y[sub]).predict_proba(Ftr[te])[:, 1]
                else:
                    D = Fwin if MODEL_CFG[model]['input'] == 'win' else X
                    if len(sub) >= 20:
                        a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=rep).split(sub, y[sub], meta.track_id.values[sub]))
                        a, b = sub[a], sub[b]
                        if len(set(y[b])) < 2 or len(set(y[a])) < 2:
                            a, b = sub, sub
                    else:
                        a, b = sub, sub
                    p = train_model(model, D[a], y[a], D[b], y[b], seed=rep)(D[te])
                accs.append(float(((p >= .5) == y[te]).mean()))
            res.setdefault(model, {})[str(mins)] = accs
            print(f'{model} {mins}min n={n}: {np.nanmean(accs):.3f} ± {np.nanstd(accs):.3f}', flush=True)
            json.dump(res, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:] or ['svm', 'knn', 'xgb', 'eegnet', 'hybrid', 'conformer'])
