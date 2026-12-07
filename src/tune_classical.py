"""Nested hyper-parameter selection for the classical models (track-grouped, no test leakage).

Outer: StratifiedGroupKFold(5) by track, seeds 0,1,2 (identical folds to run_cv.py 'track').
Inner: GridSearchCV with StratifiedGroupKFold(3) by track on the outer-training part only.
Writes results/oof_track_{svm,knn,xgb,logreg}_tuned.csv and results/tune_classical.json.
"""
import os, json, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from common import load_s1, trial_features

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
logc = FunctionTransformer(lambda X: np.sign(X) * np.log1p(np.abs(X)))


def pipe(clf):
    return Pipeline([('log', logc), ('sc', StandardScaler()), ('pca', PCA(0.95)), ('clf', clf)])


SPACES = {
    'svm': (pipe(SVC(probability=True)), [
        {'clf__kernel': ['linear'], 'clf__C': [0.001, 0.01, 0.1, 1], 'pca': ['passthrough', PCA(0.95)]},
        {'clf__kernel': ['rbf'], 'clf__C': [0.3, 1, 3, 10], 'clf__gamma': ['scale', 0.003, 0.01],
         'pca': ['passthrough', PCA(0.95)]}]),
    'knn': (pipe(KNeighborsClassifier()), {'clf__n_neighbors': [5, 11, 21, 41], 'clf__weights': ['uniform', 'distance'],
                                           'pca': ['passthrough', PCA(0.95), PCA(0.8)]}),
    'xgb': (pipe(xgb.XGBClassifier(eval_metric='logloss', n_jobs=4)),
            {'clf__n_estimators': [100, 300], 'clf__max_depth': [2, 4], 'clf__learning_rate': [0.03, 0.1],
             'clf__subsample': [0.8], 'clf__colsample_bytree': [0.5, 1.0], 'pca': ['passthrough']}),
    'logreg': (pipe(LogisticRegression(max_iter=5000)), {'clf__C': [0.001, 0.01, 0.1, 1], 'pca': ['passthrough', PCA(0.95)]}),
}


def main(models, seeds=(0, 1, 2)):
    meta, X = load_s1(); F = trial_features(X); y = meta.label.values; g = meta.track_id.values
    log = {}
    for name in models:
        est, grid = SPACES[name]
        rows = []
        for seed in seeds:
            for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42 + seed).split(F, y, g)):
                inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(tr, y[tr], g[tr]))
                gs = GridSearchCV(est, grid, cv=inner, scoring='accuracy', n_jobs=6).fit(F[tr], y[tr])
                p = gs.predict_proba(F[te])[:, 1]
                acc = ((p >= .5) == y[te]).mean()
                log.setdefault(name, []).append(dict(seed=seed, fold=k, best={a: str(b) for a, b in gs.best_params_.items()},
                                                     inner=float(gs.best_score_), test=float(acc)))
                print(f'{name} seed{seed} fold{k}: inner={gs.best_score_:.3f} test={acc:.3f} best={gs.best_params_}', flush=True)
                rows += [dict(idx=int(i), fold=k, seed=seed, prob=float(q)) for i, q in zip(te, p)]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f'oof_track_{name}_tuned.csv'), index=False)
        json.dump(log, open(os.path.join(OUT, 'tune_classical.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:] or ['svm', 'knn', 'xgb', 'logreg'])
