"""Tuned classical models (nested, track-grouped) on the two remaining protocols, so every table uses the
same model definitions as Table 2:
  - pop_holdout: inner GridSearchCV on non-pop trials only, tested on all pop trials
                 -> results/oof_pop_holdout_{m}_tuned.csv
  - transfer:    inner GridSearchCV on the 946 S1 trials that exclude playlist tracks, tested on the
                 16-excerpt playlist of S1/S2/S3 -> merged into results/transfer.json as '{m}_tuned'
"""
import os, json, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from common import load_s1, trial_features, load_dir_pair, binom_ci
from tune_classical import SPACES
import transfer as T

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')


def fit(name, F, y, g, seed):
    est, grid = SPACES[name]
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(F, y, g))
    return GridSearchCV(est, grid, cv=inner, scoring='accuracy', n_jobs=6).fit(F, y)


def main(models=('svm', 'xgb', 'logreg'), seeds=(0, 1, 2)):
    meta, X = load_s1(); F = trial_features(X); y = meta.label.values; g = meta.track_id.values
    # ---- pop hold-out
    pop = (meta.family == 'pop').values
    tr, te = np.where(~pop)[0], np.where(pop)[0]
    for name in models:
        rows = []
        for seed in seeds:
            gs = fit(name, F[tr], y[tr], g[tr], seed)
            p = gs.predict_proba(F[te])[:, 1]
            print(f'pop_holdout {name}_tuned seed{seed}: acc={((p >= .5) == y[te]).mean():.3f} best={gs.best_params_}', flush=True)
            rows += [dict(idx=int(i), fold=0, seed=seed, prob=float(q)) for i, q in zip(te, p)]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f'oof_pop_holdout_{name}_tuned.csv'), index=False)
    # ---- transfer
    ext = {}
    for s, d in T.SUBJ.items():
        Xe, ye, names = load_dir_pair(d + '/liked', d + '/disliked')
        tracks = [T.track_of(n)[0] for n in names]
        ext[s] = dict(F=trial_features(Xe[:, :, :X.shape[2]]), y=ye, track=tracks)
    playlist = set(ext['S1']['track'])
    excl = meta.track_id.apply(lambda t: any(t == q or t.replace('feat ', '') == q.replace('feat ', '') for q in playlist))
    tri = np.where(~excl.values)[0]
    s1_lab = dict(zip(ext['S1']['track'], ext['S1']['y']))
    J = json.load(open(os.path.join(OUT, 'transfer.json')))
    for name in models:
        P = {s: [] for s in ext}
        for seed in seeds:
            gs = fit(name, F[tri], y[tri], g[tri], seed)
            for s, e in ext.items():
                P[s].append(gs.predict_proba(e['F'])[:, 1])
        for s, e in ext.items():
            p = np.mean(P[s], 0); yhat = (p >= .5).astype(int)
            k = int((yhat == e['y']).sum()); lo, hi, pv = binom_ci(k, 16)
            k1 = int((yhat == np.array([s1_lab[t] for t in e['track']])).sum())
            J['results'][f'{name}_tuned/{s}'] = dict(correct=k, n=16, acc=k / 16 * 100, ci=[lo * 100, hi * 100], p=pv,
                                                     n_liked=int(e['y'].sum()), correct_vs_S1_labels=k1)
            J['preds'][f'{name}_tuned/{s}'] = dict(track=e['track'], y=e['y'].tolist(), prob=p.tolist())
            print(f'transfer {name}_tuned {s}: {k}/16 p={pv:.4f} vsS1={k1}', flush=True)
    json.dump(J, open(os.path.join(OUT, 'transfer.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main(sys.argv[1:] or ('svm', 'xgb', 'logreg'))
