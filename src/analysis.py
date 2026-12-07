"""Statistics and genre-confound analyses computed from out-of-fold predictions.

Produces results/summary.json and prints LaTeX-ready rows.
"""
import os, json, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr, binomtest
from sklearn.metrics import matthews_corrcoef, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
meta = pd.read_csv(os.path.join(HERE, '..', 'data', 'metadata_s1.csv'), dtype={'day': str})
meta['rating'] = pd.to_numeric(meta['rating'], errors='coerce')
rng = np.random.default_rng(0)


def load_oof(scheme, model):
    f = os.path.join(RES, f'oof_{scheme}_{model}.csv')
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    d = d.merge(meta, left_on='idx', right_index=True)
    return d


def cluster_bootstrap(d, stat, B=2000, cluster='track_id'):
    """95% CI resampling whole tracks (accounts for repeated recordings of a track)."""
    groups = d.groupby(cluster).indices
    keys = np.array(list(groups.keys()))
    vals = []
    for _ in range(B):
        s = rng.choice(keys, len(keys), replace=True)
        ix = np.concatenate([groups[k] for k in s])
        vals.append(stat(d.iloc[ix]))
    return np.percentile(vals, [2.5, 97.5])


def perm_test_track(d, stat, B=2000):
    """Permutation test: shuffle labels at the track level (labels are constant within a track for
    almost all tracks), recompute statistic. Null keeps the track structure intact."""
    obs = stat(d)
    tr = d.groupby('track_id').label.first()
    cnt = 0
    for _ in range(B):
        perm = pd.Series(rng.permutation(tr.values), index=tr.index)
        dd = d.copy(); dd['label'] = dd.track_id.map(perm).values
        cnt += stat(dd) >= obs
    return (cnt + 1) / (B + 1)


acc = lambda d: float(((d.prob >= .5).astype(int) == d.label).mean())
mcc = lambda d: float(matthews_corrcoef(d.label, (d.prob >= .5).astype(int)))
bacc = lambda d: float(0.5 * (((d.prob >= .5) & (d.label == 1)).sum() / max((d.label == 1).sum(), 1) +
                              ((d.prob < .5) & (d.label == 0)).sum() / max((d.label == 0).sum(), 1)))
auc = lambda d: float(roc_auc_score(d.label, d.prob)) if d.label.nunique() == 2 else float('nan')


def summarize(scheme, model, perm=False):
    d = load_oof(scheme, model)
    if d is None:
        return None
    out = dict(scheme=scheme, model=model, n=len(d) // d.seed.nunique(), seeds=int(d.seed.nunique()))
    # per-fold mean +- sd (over folds x seeds), in percent
    per = d.groupby(['seed', 'fold']).apply(lambda g: pd.Series(dict(acc=acc(g), mcc=mcc(g), bacc=bacc(g))))
    out.update({f'{k}_mean': float(per[k].mean() * 100) for k in ['acc', 'mcc', 'bacc']})
    out.update({f'{k}_sd': float(per[k].std(ddof=1) * 100) if len(per) > 1 else 0.0 for k in ['acc', 'mcc', 'bacc']})
    # pooled over seeds: average probability per trial
    p = d.groupby('idx').prob.mean().rename('prob').to_frame().merge(meta, left_index=True, right_index=True)
    seedmean = lambda f: (lambda g: float(np.mean([f(x) for _, x in g.groupby('seed')])))
    out['acc_pooled'] = seedmean(acc)(d) * 100; out['mcc_pooled'] = seedmean(mcc)(d) * 100
    out['auc'] = seedmean(auc)(d) * 100
    out['acc_ensemble'] = acc(p) * 100
    lo, hi = cluster_bootstrap(d, seedmean(acc), B=1000); out['acc_ci'] = [lo * 100, hi * 100]
    lo, hi = cluster_bootstrap(d, seedmean(mcc), B=1000); out['mcc_ci'] = [lo * 100, hi * 100]
    if perm:
        out['p_perm_acc'] = perm_test_track(p, acc, B=1000)
    return out, p, d


def within_rating(p, by=None):
    """Spearman correlation between predicted P(liked) and the post-trial rating, within class."""
    r = {}
    for lab, name in [(1, 'liked'), (0, 'disliked')]:
        q = p[(p.label == lab) & p.rating.notna()]
        if by is not None:
            q = q[q.family == by]
        if len(q) > 10:
            rho, pv = spearmanr(q.prob, q.rating)
            r[name] = dict(n=int(len(q)), rho=float(rho), p=float(pv))
    return r


def within_track_rating(p):
    """Same track, different presentations: correlation of track-demeaned prob with track-demeaned rating.
    Removes everything that is constant for a track (genre, acoustics, artist, label)."""
    q = p[p.rating.notna()].copy()
    g = q.groupby('track_id')
    q = q[g.rating.transform('nunique') > 1]
    q['prob_c'] = q.prob - q.groupby('track_id').prob.transform('mean')
    q['rating_c'] = q.rating - q.groupby('track_id').rating.transform('mean')
    rho, pv = spearmanr(q.prob_c, q.rating_c)
    r, pp = pearsonr(q.prob_c, q.rating_c)
    return dict(n_trials=int(len(q)), n_tracks=int(q.track_id.nunique()), spearman=float(rho), p_spearman=float(pv),
                pearson=float(r), p_pearson=float(pp))


def within_genre_rating(p):
    """Per genre family: Spearman(prob, rating) on rated trials; plus a pooled within-genre test that
    removes genre means from both prob and rating (genre fixed effect)."""
    q = p[p.rating.notna()].copy()
    out = {}
    for fam, g in q.groupby('family'):
        if len(g) >= 20 and g.rating.nunique() > 1:
            rho, pv = spearmanr(g.prob, g.rating)
            out[fam] = dict(n=int(len(g)), n_tracks=int(g.track_id.nunique()), rho=float(rho), p=float(pv),
                            classes=sorted(g.label.unique().tolist()))
    q['prob_c'] = q.prob - q.groupby('family').prob.transform('mean')
    q['rating_c'] = q.rating - q.groupby('family').rating.transform('mean')
    rho, pv = spearmanr(q.prob_c, q.rating_c)
    out['pooled_within_genre'] = dict(n=int(len(q)), rho=float(rho), p=float(pv))
    # also within genre AND within class (the strictest: genre and label both held fixed)
    key = q.family + '_' + q.label.astype(str)
    q['prob_c2'] = q.prob - q.groupby(key).prob.transform('mean')
    q['rating_c2'] = q.rating - q.groupby(key).rating.transform('mean')
    rho, pv = spearmanr(q.prob_c2, q.rating_c2)
    out['pooled_within_genre_and_class'] = dict(n=int(len(q)), rho=float(rho), p=float(pv))
    return out


def genre_only_baseline():
    """Upper bound of what genre metadata alone explains: majority label of the genre in training folds,
    track-grouped CV (identical splits to run_cv 'track')."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = meta.label.values; out = {}
    for col in ['genre', 'family']:
        pred = np.zeros(len(meta))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(meta, y, meta.track_id):
            m = meta.iloc[tr].groupby(col).label.mean()
            pred[te] = meta.iloc[te][col].map(m).fillna(0.5).values
        out[col] = float((((pred >= .5).astype(int)) == y).mean() * 100)
    return out


if __name__ == '__main__':
    S = {'genre_only': genre_only_baseline()}
    print('Genre-only predictor accuracy (track CV):', S['genre_only'])
    models = ['svm', 'knn', 'xgb', 'svm_tuned', 'knn_tuned', 'xgb_tuned', 'logreg_tuned', 'hybrid', 'hybrid_tuned', 'eegnet', 'eegnet60', 'eegnet_tf', 'shallow', 'conformer']
    for scheme in ['trial', 'track', 'track_day', 'pop_holdout', 'within_pop']:
        for m in models:
            r = summarize(scheme, m, perm=(scheme in ('track', 'pop_holdout', 'within_pop')))
            if r is None:
                continue
            out, p, d = r
            if scheme == 'track':
                out['rating_within_class'] = within_rating(p)
                out['rating_within_class_metal'] = within_rating(p, by='metal')
                out['within_track'] = within_track_rating(p)
                out['within_genre_rating'] = within_genre_rating(p)
                folk = p[p.family == 'folk']
                out['folk_family_bacc'] = bacc(folk) * 100; out['folk_family_n'] = [int((folk.label == 1).sum()), int((folk.label == 0).sum())]
                sm = lambda f: (lambda g: float(np.mean([f(x) for _, x in g.groupby('seed')])))
                pop = d[d.family == 'pop']
                out['pop_subset_acc'] = sm(acc)(pop) * 100; out['pop_subset_n'] = len(pop) // d.seed.nunique()
                out['pop_subset_ci'] = list(np.array(cluster_bootstrap(pop, sm(acc), B=1000)) * 100)
                out['pop_subset_bacc'] = sm(bacc)(pop) * 100
                out['pop_subset_bacc_ci'] = list(np.array(cluster_bootstrap(pop, sm(bacc), B=1000)) * 100)
                pr = d[d.genre == 'pop_ro']
                out['pop_ro_bacc'] = sm(bacc)(pr) * 100; out['pop_ro_n'] = [int((pr.label == 1).sum() // d.seed.nunique()), int((pr.label == 0).sum() // d.seed.nunique())]
                out['pop_ro_bacc_ci'] = list(np.array(cluster_bootstrap(pr, sm(bacc), B=1000)) * 100)
            S[f'{scheme}/{m}'] = out
            print(f"{scheme:12s} {m:10s} acc {out['acc_mean']:.1f}±{out['acc_sd']:.1f} "
                  f"[{out['acc_ci'][0]:.1f},{out['acc_ci'][1]:.1f}] mcc {out['mcc_mean']:.1f}±{out['mcc_sd']:.1f} "
                  f"auc {out['auc']:.1f}" + (f" p_perm={out['p_perm_acc']:.4f}" if 'p_perm_acc' in out else ''))
            if scheme == 'track':
                print('     within-class rating:', out['rating_within_class'])
                print('     within-track:', out['within_track'])
                print('     within-genre rating:', {k: (v.get('n'), round(v['rho'], 3), round(v['p'], 4)) for k, v in out['within_genre_rating'].items()})
                print(f"     folk family (manele liked vs folk disliked) bacc {out['folk_family_bacc']:.1f} n={out['folk_family_n']}")
                print(f"     pop subset: acc {out['pop_subset_acc']:.1f} bacc {out['pop_subset_bacc']:.1f} {np.round(out['pop_subset_bacc_ci'],1)} n={out['pop_subset_n']}; pop_ro bacc {out['pop_ro_bacc']:.1f} {np.round(out['pop_ro_bacc_ci'],1)} n={out['pop_ro_n']}")
    json.dump(S, open(os.path.join(RES, 'summary.json'), 'w'), indent=1, default=float)
