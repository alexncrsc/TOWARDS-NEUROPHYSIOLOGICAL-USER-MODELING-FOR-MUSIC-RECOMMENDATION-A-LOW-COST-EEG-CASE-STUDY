"""Single source for every number in the revised paper.

1. Builds the pre-declared ensemble (unweighted mean probability of the six main models) for the track
   and pop_holdout schemes -> results/oof_{scheme}_ensemble.csv
2. Prints Table 2/3/4 rows, model comparisons (Nadeau-Bengio corrected resampled t-test over the
   15 outer folds) and feature-extraction cost -> results/paper_numbers.json
"""
import os, json, time
import numpy as np, pandas as pd
from scipy import stats
import analysis as A

RES = A.RES
ENS = ['logreg_tuned', 'svm', 'xgb_tuned', 'conformer', 'eegnet60', 'hybrid']   # SVM: original setting (linear, C=1)
MAIN = ['logreg_tuned', 'svm', 'xgb_tuned', 'knn_tuned', 'shallow', 'conformer', 'eegnet60', 'hybrid', 'ensemble']
sm = lambda f: (lambda g: float(np.mean([f(x) for _, x in g.groupby('seed')])))
r0 = lambda x: int(np.floor(x + 0.5))          # round half up (avoid banker's rounding)


def build_ensemble(scheme):
    ds = []
    for m in ENS:
        d = pd.read_csv(os.path.join(RES, f'oof_{scheme}_{m}.csv')).set_index(['idx', 'seed'])
        ds.append(d)
    fold = ds[ENS.index('eegnet60')].fold
    prob = pd.concat([d.prob for d in ds], axis=1).mean(1)
    assert prob.notna().all() and len(prob) == len(fold)
    out = pd.DataFrame(dict(fold=fold, prob=prob)).reset_index()
    out.to_csv(os.path.join(RES, f'oof_{scheme}_ensemble.csv'), index=False)


def nb_ttest(a, b, n_train=800, n_test=200):
    """Corrected resampled t-test (Nadeau & Bengio 2003) on paired per-fold accuracies."""
    d = np.asarray(a) - np.asarray(b); J = len(d)
    var = d.var(ddof=1) * (1 / J + n_test / n_train)
    t = d.mean() / np.sqrt(var)
    return float(d.mean() * 100), float(2 * stats.t.sf(abs(t), J - 1))


def per_fold_acc(scheme, m):
    d = A.load_oof(scheme, m)
    return d.groupby(['seed', 'fold']).apply(A.acc).sort_index().values


def main():
    N = {}
    for s in ('track', 'pop_holdout'):
        build_ensemble(s)
    # ---------------- Table 2
    print('\n=== Table 2 (track-disjoint) ===')
    for m in MAIN:
        o, p, d = A.summarize('track', m, perm=(m == 'ensemble'))
        N[f'track/{m}'] = o
        print(f"{m:13s} & {o['acc_mean']:.1f}$\\pm${o['acc_sd']:.1f} & [{r0(o['acc_ci'][0])}, {r0(o['acc_ci'][1])}] & "
              f"{r0(o['mcc_mean'])}$\\pm${r0(o['mcc_sd'])}  AUC {o['auc']:.1f}" + (f"  p={o['p_perm_acc']:.4f}" if 'p_perm_acc' in o else ''))
    for s in ('track_day', 'trial'):
        for m in ['eegnet60', 'eegnet', 'hybrid', 'conformer', 'svm', 'xgb']:
            r = A.summarize(s, m)
            if r:
                N[f'{s}/{m}'] = r[0]; print(f"{s:10s} {m:10s} {r[0]['acc_mean']:.1f}+-{r[0]['acc_sd']:.1f} seeds={r[0]['seeds']}")
    # ---------------- comparisons
    print('\n=== corrected resampled t-tests (15 folds) ===')
    for a, b in [('ensemble', 'eegnet60'), ('eegnet60', 'hybrid'), ('logreg_tuned', 'eegnet60'), ('eegnet60', 'svm'),
                 ('eegnet60', 'conformer'), ('hybrid', 'conformer'), ('eegnet60', 'shallow')]:
        diff, pv = nb_ttest(per_fold_acc('track', a), per_fold_acc('track', b))
        N[f'ttest/{a}-{b}'] = dict(diff=diff, p=pv); print(f'{a} - {b}: {diff:+.1f} pts, p={pv:.3f}')
    # ---------------- Table 3
    print('\n=== Table 3 (balanced accuracy) ===')
    for m in ['logreg_tuned', 'svm', 'xgb_tuned', 'conformer', 'eegnet60', 'hybrid', 'ensemble']:
        d = A.load_oof('track', m); row = {}
        for name, sub in [('pop', d[d.family == 'pop']), ('ro', d[d.genre == 'pop_ro'])]:
            ci = A.cluster_bootstrap(sub, sm(A.bacc), B=1000)
            row[name] = [sm(A.bacc)(sub) * 100, ci[0] * 100, ci[1] * 100]
        h = A.load_oof('pop_holdout', m)
        ci = A.cluster_bootstrap(h, sm(A.bacc), B=1000)
        row['unseen'] = [sm(A.bacc)(h) * 100, ci[0] * 100, ci[1] * 100]
        row['unseen_p'] = A.perm_test_track(h.groupby('idx').prob.mean().rename('prob').to_frame()
                                            .merge(A.meta, left_index=True, right_index=True), A.bacc, B=1000)
        N[f'genre/{m}'] = row
        print(f"{m:13s} " + ' & '.join(f"{v[0]:.1f} [{r0(v[1])},{r0(v[2])}]" for v in (row['pop'], row['ro'], row['unseen']))
              + f"   p_unseen={row['unseen_p']:.4f}")
    # ---------------- graded preference (ensemble)
    o = N['track/ensemble']
    # ---------------- feature-extraction cost
    from common import load_s1, channel_feats, FS
    meta, X = load_s1()
    t = time.perf_counter()
    for x in X[:50]:
        [[channel_feats(x[c, s:s + 3 * FS]) for c in range(8)] for s in range(0, X.shape[2] - 3 * FS + 1, FS)]
    N['feat_ms'] = (time.perf_counter() - t) / 50 * 1000
    print(f"\nwindow feature extraction: {N['feat_ms']:.1f} ms / trial (CPU)")
    json.dump(N, open(os.path.join(RES, 'paper_numbers.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
