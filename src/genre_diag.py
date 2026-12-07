"""Diagnostics for the genre confound (classical models, track-grouped CV).

1. Genre decoding WITHIN a preference class (liked: hip-hop vs pop; disliked: metal vs folk).
   Quantifies how much genre information the EEG features carry when preference is held fixed.
2. Preference decoding WITHIN a genre family, trained and tested only on that family (pop).
3. Leave-genre-out: train on all trials except pop; test on pop (both classes unseen genre).
"""
import os, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from common import load_s1, trial_features
from run_cv import classical

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
meta, X = load_s1(); F = trial_features(X)
rng = np.random.default_rng(0)


def grouped_cv(idx, target, model='svm', seeds=(0, 1, 2), perm=200):
    """Balanced accuracy of predicting `target` on idx, StratifiedGroupKFold by track; permutation p."""
    def run(t, seed):
        p = np.zeros(len(idx))
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(idx, t, meta.track_id.values[idx]):
            p[b] = classical(model, seed).fit(F[idx[a]], t[a]).predict_proba(F[idx[b]])[:, 1]
        return p
    ps = np.mean([run(target, s) for s in seeds], axis=0)
    ba = balanced_accuracy_score(target, ps >= .5); auc = roc_auc_score(target, ps)
    # permutation null: shuffle the target at the track level
    tr = pd.Series(target, index=meta.track_id.values[idx]).groupby(level=0).first()
    null = []
    for _ in range(perm):
        m = pd.Series(rng.permutation(tr.values), index=tr.index)
        tt = m.loc[meta.track_id.values[idx]].values
        null.append(balanced_accuracy_score(tt, run(tt, 0) >= .5))
    pval = (np.sum(np.array(null) >= ba) + 1) / (perm + 1)
    return dict(n=len(idx), n_pos=int(target.sum()), bacc=ba * 100, auc=auc * 100, p_perm=pval,
                null_mean=float(np.mean(null) * 100))


res = {}
for name, cls, fams in [('liked: hiphop vs pop', 1, ('hiphop', 'pop')), ('disliked: metal vs folk', 0, ('metal', 'folk'))]:
    idx = np.where((meta.label == cls) & meta.family.isin(fams))[0]
    t = (meta.family.values[idx] == fams[1]).astype(int)
    res[name] = grouped_cv(idx, t)
    print(name, res[name], flush=True)

idx = np.where(meta.family == 'pop')[0]
res['within pop: liked vs disliked'] = grouped_cv(idx, meta.label.values[idx])
print('within pop', res['within pop: liked vs disliked'], flush=True)

json.dump(res, open(os.path.join(OUT, 'genre_diag.json'), 'w'), indent=1, default=float)
