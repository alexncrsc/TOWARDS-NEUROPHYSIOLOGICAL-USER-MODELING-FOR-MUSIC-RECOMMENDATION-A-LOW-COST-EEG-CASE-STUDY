"""Original TensorFlow EEGNet code path (eegmodels/EEG_Net.py, recipe of EEG_net_import.py:
fixed 60 epochs, batch 16, Adam 1e-3, no early stopping) evaluated with TRACK-grouped 5-fold CV.
Writes results/oof_track_eegnet_tf.csv in the same format as run_cv.py.
"""
import os, sys, random
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'original_code'))
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from eegmodels.EEG_Net import EEGNet
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from common import load_s1

scheme = sys.argv[1] if len(sys.argv) > 1 else 'track'
seeds = [int(s) for s in sys.argv[2:]] or [0]
meta, X = load_s1(); y = meta.label.values
X = X.astype(np.float32)[..., np.newaxis]   # (n, 8, 3875, 1), same input as the original script
rows = []
for seed in seeds:
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    sp = (StratifiedGroupKFold(5, shuffle=True, random_state=42 + seed).split(X, y, meta.track_id)
          if scheme == 'track' else StratifiedKFold(5, shuffle=True, random_state=42 + seed).split(X, y))
    for k, (tr, te) in enumerate(sp):
        m = EEGNet(nb_classes=1, Chans=8, Samples=X.shape[2], dropoutRate=0.5, kernLength=64,
                   F1=8, D=2, F2=16, norm_rate=0.25, dropoutType='Dropout')
        m.compile(loss=BinaryCrossentropy(), optimizer=Adam(1e-3), metrics=['accuracy'])
        m.fit(X[tr], y[tr], epochs=60, batch_size=16, verbose=0)
        p = m.predict(X[te], verbose=0).ravel()
        print(f'{scheme} eegnet_tf seed{seed} fold{k}: acc={((p >= .5) == y[te]).mean():.3f}', flush=True)
        rows += [dict(idx=int(i), fold=k, seed=seed, prob=float(q)) for i, q in zip(te, p)]
    pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', f'oof_{scheme}_eegnet_tf.csv'), index=False)
