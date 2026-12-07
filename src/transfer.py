"""Cross-subject transfer on the shared 16-excerpt playlist (Table 3 replacement).

- Models are trained on S1's 1000-trial set EXCLUDING any track that is part of the 16-song playlist
  (the submitted version did not exclude them; S1's own 16-trial score was therefore optimistic).
- Each listener's own post-listening labels are used. Because listeners disagree on several excerpts,
  we also score predictions against S1's labels for the same excerpts: if a model scores well against
  S1's labels but not against the listener's own labels, it is tracking the stimulus (or S1's taste),
  not the listener's preference.
"""
import os, re, json, unicodedata
import numpy as np, pandas as pd
from common import load_s1, load_dir_pair, trial_features, window_features, binom_ci
from run_cv import classical

U4 = os.path.join(os.environ.get('EEG_DATA_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'eeg')), 'cross_subject') + '/'
SUBJ = {'S1': U4 + 'S1', 'S2': U4 + 'S2', 'S3': U4 + 'S3'}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')


def track_of(fname):
    m = re.match(r'^([\d.]+)_(.*)_playlist_\d{8}_\d{6}\.npy$', fname)
    t = m.group(2).replace('_', ' ').lower()
    t = unicodedata.normalize('NFKD', t); t = ''.join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r'[^a-z0-9 ]+', ' ', t); t = re.sub(r'\s+', ' ', t).strip()
    return t, float(m.group(1))


def main(seeds=(0, 1, 2), models=None):
    meta, X = load_s1()
    y = meta.label.values
    ext = {}
    for s, d in SUBJ.items():
        Xe, ye, names = load_dir_pair(d + '/liked', d + '/disliked')
        tr = [track_of(n) for n in names]
        ext[s] = dict(X=Xe[:, :, :X.shape[2]], y=ye, track=[t for t, _ in tr], rating=[r for _, r in tr])
    playlist = set(ext['S1']['track'])
    # match playlist tracks to S1 training ids (normalisation differs slightly: 'timeless feat playboi carti')
    excl = meta.track_id.apply(lambda t: any(t == p or t.replace('feat ', '') == p.replace('feat ', '') for p in playlist))
    tr_idx = np.where(~excl.values)[0]
    print(f'S1 training trials: {len(tr_idx)} (excluded {excl.sum()} trials of playlist tracks: '
          f'{sorted(set(meta.track_id[excl]))})')

    s1_lab = dict(zip(ext['S1']['track'], ext['S1']['y']))
    agree = {s: int(sum(s1_lab[t] == l for t, l in zip(e['track'], e['y']))) for s, e in ext.items()}
    print('label agreement with S1 on shared excerpts:', agree)

    Ftr = trial_features(X)
    Wtr = window_features(X)
    res, preds = {}, {}
    from models import train_model, MODEL_CFG
    from sklearn.model_selection import GroupShuffleSplit
    prev = json.load(open(os.path.join(OUT, 'transfer.json'))) if os.path.exists(os.path.join(OUT, 'transfer.json')) else {}
    res.update(prev.get('results', {})); preds.update(prev.get('preds', {}))
    for model in models or ['svm', 'knn', 'xgb', 'eegnet', 'hybrid', 'shallow', 'conformer']:
        P = {s: [] for s in ext}
        for seed in seeds:
            if model in ('svm', 'knn', 'xgb'):
                clf = classical(model, seed).fit(Ftr[tr_idx], y[tr_idx])
                for s, e in ext.items():
                    P[s].append(clf.predict_proba(trial_features(e['X']))[:, 1])
            else:
                a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(
                    tr_idx, y[tr_idx], meta.track_id.values[tr_idx]))
                a, b = tr_idx[a], tr_idx[b]
                if MODEL_CFG[model].get('fixed'):   # fixed-epoch recipe: no validation split, use all training trials
                    a = tr_idx
                D = Wtr if MODEL_CFG[model]['input'] == 'win' else X
                pr = train_model(model, D[a], y[a], D[b], y[b], seed=seed)
                for s, e in ext.items():
                    De = window_features(e['X']) if MODEL_CFG[model]['input'] == 'win' else e['X']
                    P[s].append(pr(De))
        for s, e in ext.items():
            p = np.mean(P[s], axis=0); yhat = (p >= .5).astype(int)
            k = int((yhat == e['y']).sum()); n = len(e['y'])
            lo, hi, pv = binom_ci(k, n)
            y_s1 = np.array([s1_lab[t] for t in e['track']])
            k1 = int((yhat == y_s1).sum())
            res[f'{model}/{s}'] = dict(correct=k, n=n, acc=k / n * 100, ci=[lo * 100, hi * 100], p=pv,
                                       n_liked=int(e['y'].sum()), correct_vs_S1_labels=k1)
            preds[f'{model}/{s}'] = dict(track=e['track'], y=e['y'].tolist(), prob=p.tolist())
            print(f'{model:9s} {s}: {k}/{n} = {k / n * 100:.1f}% [{lo * 100:.0f},{hi * 100:.0f}] p={pv:.3f} '
                  f'(liked {int(e["y"].sum())}/{n}); agreement with S1 labels {k1}/{n}', flush=True)
    json.dump(dict(results=res, preds=preds, label_agreement_with_S1=agree,
                   excluded_tracks=sorted(set(meta.track_id[excl]))),
              open(os.path.join(OUT, 'transfer.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    import sys
    main(models=sys.argv[1:] or None)
