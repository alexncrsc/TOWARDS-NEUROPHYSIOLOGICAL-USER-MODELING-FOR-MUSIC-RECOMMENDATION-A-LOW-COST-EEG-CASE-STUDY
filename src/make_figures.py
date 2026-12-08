"""Figures for the revised paper (written to figures/)."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results'); FIG = os.path.join(HERE, '..', 'figures'); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'serif'})
COL = {'hybrid': '#2a6fdb', 'eegnet': '#d62728', 'eegnet60': '#d62728', 'conformer': '#9467bd', 'shallow': '#8c564b',
       'svm': '#2ca02c', 'knn': '#17becf', 'xgb': '#ff7f0e'}
NAME = {'hybrid': 'Hybrid CNN-Tr.', 'eegnet': 'EEGNet-8,2', 'eegnet60': 'EEGNet-8,2', 'conformer': 'EEG Conformer',
        'shallow': 'ShallowConvNet', 'svm': 'SVM', 'knn': 'k-NN', 'xgb': 'XGBoost'}

# ---------------- Fig. learning curve
lc = json.load(open(os.path.join(RES, 'learning_curve.json')))
fig, ax = plt.subplots(figsize=(3.4, 2.1))
for m in ['hybrid', 'eegnet60', 'conformer', 'svm', 'xgb']:
    if m not in lc:
        continue
    mins = sorted(lc[m], key=float)
    mu = [np.nanmean(lc[m][k]) for k in mins]; sd = [np.nanstd(lc[m][k]) for k in mins]
    x = np.arange(len(mins))
    ax.errorbar(x, mu, yerr=sd, label=NAME[m], color=COL[m], marker='o', ms=2.5, lw=1, capsize=1.5)
ax.axhline(0.5, color='grey', lw=.6, ls='--')
ax.set_xticks(np.arange(len(mins))); ax.set_xticklabels(mins); ax.tick_params(axis='x', labelsize=6.5)
ax.set_xlabel('Training minutes (track-disjoint from test)'); ax.set_ylabel('Test accuracy')
ax.legend(ncol=2, fontsize=6, frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'learning_curve.pdf')); plt.close(fig)

# ---------------- Fig. genre controls: overall vs within-pop vs pop-holdout, per model
S = json.load(open(os.path.join(RES, 'summary.json')))
models = [m for m in ['svm', 'xgb', 'hybrid', 'eegnet60', 'conformer'] if f'track/{m}' in S]
cond = [('All genres', lambda m: (S[f'track/{m}']['acc_pooled'], S[f'track/{m}']['acc_ci'])),
        ('Pop subset', lambda m: (S[f'track/{m}']['pop_subset_acc'], S[f'track/{m}']['pop_subset_ci'])),
        ('Pop held out', lambda m: (S[f'pop_holdout/{m}']['acc_pooled'], S[f'pop_holdout/{m}']['acc_ci'])
         if f'pop_holdout/{m}' in S else (np.nan, [np.nan, np.nan]))]
fig, ax = plt.subplots(figsize=(3.4, 1.9))
w = 0.8 / len(models)
for j, m in enumerate(models):
    vals = [c[1](m) for c in cond]
    x = np.arange(len(cond)) + (j - (len(models) - 1) / 2) * w
    y = [v[0] for v in vals]; lo = [v[0] - v[1][0] for v in vals]; hi = [v[1][1] - v[0] for v in vals]
    ax.bar(x, y, w, yerr=[lo, hi], color=COL[m], label=NAME[m], error_kw=dict(lw=.6, capsize=1))
ax.axhline(50, color='grey', lw=.6, ls='--')
ax.set_xticks(range(len(cond))); ax.set_xticklabels([c[0] for c in cond])
ax.set_ylim(30, 100); ax.set_ylabel('Accuracy (%)')
ax.legend(ncol=3, fontsize=6, frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.25))
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'genre_controls.pdf')); plt.close(fig)
print('figures written to', FIG)
