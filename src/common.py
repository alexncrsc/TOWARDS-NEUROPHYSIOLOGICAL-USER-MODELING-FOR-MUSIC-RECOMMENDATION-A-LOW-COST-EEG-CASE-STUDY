"""Shared preprocessing, features and data loading for the revision experiments.
Preprocessing is identical to the original code (transformer_block_final.py / cohen_kappa.py):
trim 2.5 s, 4-40 Hz band-pass (MNE FIR), db4 level-2 wavelet soft-threshold denoising.
All steps are per-trial (no statistics are fitted across trials), so they cannot leak across folds.
"""
import os, hashlib
import numpy as np
import pandas as pd
import mne
import pywt
from scipy.signal import welch
from scipy.stats import entropy

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, '..', 'cache'); os.makedirs(CACHE, exist_ok=True)
S1_ROOT = os.path.join(os.environ.get('EEG_DATA_DIR', os.path.join(HERE, '..', 'data', 'eeg')), 'S1_main') + '/'
FS = 250
SKIP = int(2.5 * FS)


def bandpass(x):  # x: (C, T)
    return mne.filter.filter_data(x.astype(np.float64), sfreq=FS, l_freq=4, h_freq=40, verbose=False)


def wavelet_denoise(x, wavelet='db4', level=2):
    out = np.empty_like(x)
    for c in range(x.shape[0]):
        coeffs = pywt.wavedec(x[c], wavelet, level=level)
        th = [coeffs[0]] + [pywt.threshold(cf, np.median(np.abs(cf)) / 0.6745, mode='soft') for cf in coeffs[1:]]
        out[c] = pywt.waverec(th, wavelet)[: x.shape[1]]
    return out


def preprocess(raw):  # raw (8, N)
    x = raw[:, SKIP:].astype(np.float64)
    return wavelet_denoise(bandpass(x))


def load_s1():
    """Returns metadata DataFrame and preprocessed array (n, 8, 3875) float32 (cached)."""
    meta = pd.read_csv(os.path.join(HERE, '..', 'data', 'metadata_s1.csv'), dtype={'day': str, 'time': str})
    path = os.path.join(CACHE, 's1_preproc.npy')
    if os.path.exists(path):
        X = np.load(path)
    else:
        X = np.stack([preprocess(np.load(S1_ROOT + f)) for f in meta.file]).astype(np.float32)
        np.save(path, X)
    return meta, X


def load_dir_pair(liked_dir, disliked_dir):
    """Load an external subset; returns (X, y, filenames)."""
    X, y, names = [], [], []
    for d, lab in [(liked_dir, 1), (disliked_dir, 0)]:
        for f in sorted(os.listdir(d)):
            if f.endswith('.npy'):
                a = np.load(os.path.join(d, f))
                if a.shape[0] != 8 or a.shape[1] <= SKIP:
                    continue
                X.append(preprocess(a)); y.append(lab); names.append(f)
    T = min(a.shape[1] for a in X)
    return np.stack([a[:, :T] for a in X]).astype(np.float32), np.array(y), names


# --------------------------------------------------------------------- features
def channel_feats(ch):
    freqs, pxx = welch(ch, fs=FS, nperseg=FS)
    band = lambda lo, hi: np.sum(pxx[(freqs >= lo) & (freqs < hi)])
    th, al, be, ga = band(4, 8), band(8, 13), band(13, 30), band(30, 40)
    tot = band(4, 40) + 1e-8
    d1 = np.diff(ch); d2 = np.diff(d1)
    v0, v1, v2 = np.var(ch), np.var(d1), np.var(d2)
    mob = np.sqrt(v1 / v0) if v0 else 0.0
    comp = (np.sqrt(v2 / v1) / mob) if (v1 and mob) else 0.0
    ent = entropy(pxx / (np.sum(pxx) + 1e-8))
    return [mob, comp, th, al, be, ga, th / tot, al / tot, be / tot, ga / tot,
            th / (al + 1e-8), be / (al + 1e-8), be / (th + 1e-8), ent]


FEAT_NAMES = ['mobility', 'complexity', 'theta', 'alpha', 'beta', 'gamma', 'theta_rel', 'alpha_rel',
              'beta_rel', 'gamma_rel', 'theta_alpha', 'beta_alpha', 'beta_theta', 'entropy']


def trial_features(X):
    """Whole-trial features for classical models: (n, 8*14)."""
    path = os.path.join(CACHE, f'trialfeat_{X.shape[0]}_{X.shape[2]}_{hashlib.md5(X[:3].tobytes()).hexdigest()[:8]}.npy')
    if os.path.exists(path):
        return np.load(path)
    F = np.array([[v for c in range(x.shape[0]) for v in channel_feats(x[c])] for x in X])
    np.save(path, F)
    return F


def window_features(X, win=3, step=1):
    """Windowed features for the hybrid model: (n, n_windows, 8*14)."""
    path = os.path.join(CACHE, f'winfeat_{X.shape[0]}_{X.shape[2]}_{hashlib.md5(X[:3].tobytes()).hexdigest()[:8]}.npy')
    if os.path.exists(path):
        return np.load(path)
    W, S = win * FS, step * FS
    starts = range(0, X.shape[2] - W + 1, S)
    F = np.array([[[v for c in range(x.shape[0]) for v in channel_feats(x[c, s:s + W])] for s in starts] for x in X])
    np.save(path, F)
    return F


# --------------------------------------------------------------------- stats
from scipy.stats import binomtest


def binom_ci(k, n, conf=0.95):
    r = binomtest(k, n, 0.5)
    ci = r.proportion_ci(conf, method='exact')
    return ci.low, ci.high, r.pvalue
