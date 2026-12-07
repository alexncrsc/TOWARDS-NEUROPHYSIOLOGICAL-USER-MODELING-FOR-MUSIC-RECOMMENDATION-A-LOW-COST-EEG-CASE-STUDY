"""Cross-validated out-of-fold predictions for S1 under several splitting schemes.

Usage: python run_cv.py --scheme track --models svm knn xgb eegnet hybrid conformer shallow --seeds 0 1 2

Schemes
  trial      : StratifiedKFold(5) over trials (the protocol of the submitted paper; repeated tracks can
               fall in train and test as different recordings)
  track      : StratifiedGroupKFold(5) grouped by track id (no track in both train and test)  <- main
  track_day  : StratifiedGroupKFold(5) grouped by recording day; additionally every trial whose track
               occurs in the test fold is removed from training (no shared day, no shared track)
  pop_holdout: train on all non-pop trials, test on pop trials (liked pop vs disliked pop): a genre
               unseen in training, containing both classes
  within_pop : StratifiedGroupKFold(5) by track using only pop trials
  within_metal_rating / etc. are computed post hoc from OOF predictions (analysis.py)
"""
import argparse, os, time, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from common import load_s1, trial_features, window_features

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); os.makedirs(OUT, exist_ok=True)

logc = FunctionTransformer(lambda X: np.sign(X) * np.log1p(np.abs(X)))


def classical(name, seed):
    if name == 'svm':
        clf = SVC(kernel='linear', C=1, probability=True, random_state=seed)
    elif name == 'knn':
        clf = KNeighborsClassifier(n_neighbors=5)
    elif name == 'xgb':
        import xgboost as xgb
        clf = xgb.XGBClassifier(n_estimators=50, max_depth=4, learning_rate=0.05, reg_lambda=1,
                                eval_metric='logloss', random_state=seed, n_jobs=4)
    elif name == 'logreg':
        clf = LogisticRegression(C=0.1, max_iter=2000)
    return make_pipeline(logc, StandardScaler(), PCA(n_components=0.95, random_state=seed), clf)


def splits(scheme, meta, seed):
    y = meta.label.values
    idx = np.arange(len(meta))
    if scheme == 'trial':
        return list(StratifiedKFold(5, shuffle=True, random_state=42 + seed).split(idx, y))
    if scheme == 'track':
        return list(StratifiedGroupKFold(5, shuffle=True, random_state=42 + seed).split(idx, y, meta.track_id))
    if scheme == 'track_day':
        out = []
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42 + seed).split(idx, y, meta.day):
            test_tracks = set(meta.track_id.values[te])
            tr = np.array([i for i in tr if meta.track_id.values[i] not in test_tracks])
            out.append((tr, te))
        return out
    if scheme == 'pop_holdout':
        pop = (meta.family == 'pop').values
        return [(idx[~pop], idx[pop])]
    if scheme == 'within_pop':
        sub = idx[(meta.family == 'pop').values]
        sp = StratifiedGroupKFold(5, shuffle=True, random_state=42 + seed).split(sub, y[sub], meta.track_id.values[sub])
        return [(sub[a], sub[b]) for a, b in sp]
    raise ValueError(scheme)


def inner_val(tr, meta, scheme, seed):
    """Validation split for early stopping, carved out of the training indices only."""
    y = meta.label.values
    if scheme == 'trial':
        a, b = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=seed)
        return a, b
    gss = GroupShuffleSplit(1, test_size=0.2, random_state=seed)
    a, b = next(gss.split(tr, y[tr], meta.track_id.values[tr]))
    return tr[a], tr[b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scheme', default='track')
    ap.add_argument('--models', nargs='+', default=['svm', 'knn', 'xgb', 'eegnet', 'hybrid'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    a = ap.parse_args()

    meta, X = load_s1()
    Ftr = trial_features(X)
    Fwin = window_features(X)
    y = meta.label.values
    for model in a.models:
        rows = []
        t0 = time.time()
        for seed in a.seeds:
            for k, (tr, te) in enumerate(splits(a.scheme, meta, seed)):
                assert not set(meta.track_id.values[tr]) & set(meta.track_id.values[te]) or a.scheme == 'trial'
                if model in ('svm', 'knn', 'xgb', 'logreg'):
                    clf = classical(model, seed).fit(Ftr[tr], y[tr])
                    p = clf.predict_proba(Ftr[te])[:, 1]
                else:
                    from models import train_model, MODEL_CFG
                    D = Fwin if MODEL_CFG[model]['input'] == 'win' else X
                    a_, b_ = (tr, tr[:2]) if MODEL_CFG[model].get('fixed') else inner_val(tr, meta, a.scheme, seed)
                    pred = train_model(model, D[a_], y[a_], D[b_], y[b_], seed=seed)
                    p = pred(D[te])
                acc = ((p >= .5) == y[te]).mean()
                print(f'{a.scheme} {model} seed{seed} fold{k}: n_tr={len(tr)} n_te={len(te)} acc={acc:.3f}', flush=True)
                rows += [dict(idx=int(i), fold=k, seed=seed, prob=float(q)) for i, q in zip(te, p)]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f'oof_{a.scheme}_{model}.csv'), index=False)
        print(f'== {model} done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
