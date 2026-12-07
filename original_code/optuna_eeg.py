import os
import numpy as np
import mne
import pywt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix
)

import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.callbacks import EarlyStopping

import optuna  # <- NEW

from eegmodels.EEG_Net import EEGNet   # <- from your EEG_Net.py


# =====================================================================
#                         CONFIG 
# =====================================================================

LIKED_PATH = "data/eeg/S1_main/liked/"
DISLIKED_PATH = "data/eeg/S1_main/disliked/"

fs = 250
skip_secs = 2.5
skip_samples = int(skip_secs * fs)

PRETRAINED_WEIGHTS_PATH = "/path/to/pretrained_eegnet_weights.h5"  # or leave fake path
N_SPLITS = 5
MAX_EPOCHS = 60
BATCH_SIZE = 16


# =====================================================================
#                    PREPROCESSING FUNCTIONS
# =====================================================================

def bandpass_filter(eeg_data, sfreq=250, l_freq=4, h_freq=40):
    filtered_data = []
    for trial in eeg_data:
        trial_T = trial.T  # (channels, samples)
        trial_filtered = mne.filter.filter_data(
            data=trial_T,
            sfreq=sfreq,
            l_freq=l_freq,
            h_freq=h_freq,
            verbose=False
        )
        filtered_data.append(trial_filtered.T)  # (samples, channels)
    return np.array(filtered_data)


def wavelet_denoise_one_channel(eeg_signal, wavelet='db4', level=2):
    coeffs = pywt.wavedec(eeg_signal, wavelet, level=level)
    thresholded = [coeffs[0]]
    for c in coeffs[1:]:
        t = np.median(np.abs(c)) / 0.6745
        thresholded.append(pywt.threshold(c, t, mode='soft'))
    return pywt.waverec(thresholded, wavelet)


def wavelet_denoise_trials(eeg_data, wavelet='db4', level=2):
    denoised_data = []
    for trial in eeg_data:
        trial_denoised = []
        for ch in range(trial.shape[1]):
            denoised_ch = wavelet_denoise_one_channel(trial[:, ch], wavelet, level)
            trial_denoised.append(denoised_ch[:trial.shape[0]])
        denoised_data.append(np.array(trial_denoised).T)  # (samples, channels)
    return np.array(denoised_data)


def load_eeg_data(path, label):
    data_list, labels = [], []
    for f in os.listdir(path):
        if not f.endswith(".npy"):
            continue
        full_path = os.path.join(path, f)
        data = np.load(full_path).astype(np.float64)

        # skip first seconds
        if data.shape[1] > skip_samples:
            data = data[:, skip_samples:]
        else:
            continue

        if data.shape[0] != 8:
            print(f"Skipping {f} due to incorrect shape: {data.shape}")
            continue

        data_list.append(data)
        labels.append(label)
    return data_list, labels


def pad_truncate_samples(data_3d, target_samples):
    current_samples = data_3d.shape[2]
    if current_samples == target_samples:
        return data_3d
    if current_samples > target_samples:
        return data_3d[:, :, :target_samples]

    pad_width = target_samples - current_samples
    pad_block = np.zeros(
        (data_3d.shape[0], data_3d.shape[1], pad_width),
        dtype=data_3d.dtype
    )
    return np.concatenate([data_3d, pad_block], axis=2)


# =====================================================================
#                        LOAD + PREPROCESS
# =====================================================================

liked_list, y_pos = load_eeg_data(LIKED_PATH, 1)
disliked_list, y_neg = load_eeg_data(DISLIKED_PATH, 0)

X_raw_list = liked_list + disliked_list
y = np.array(y_pos + y_neg).astype(np.float32)

print(f"Loaded {len(X_raw_list)} trials, class distribution: {np.bincount(y.astype(int))}")

# (trials, samples, channels)
X_raw = np.stack([x.T.astype(np.float64) for x in X_raw_list])

X = bandpass_filter(X_raw, sfreq=fs)
X = wavelet_denoise_trials(X)

# to (trials, chans, samples)
X = np.transpose(X, (0, 2, 1))

# ensure equal length
max_samples = max(trial.shape[1] for trial in X)
X = pad_truncate_samples(X, max_samples)

# add last dim -> (trials, chans, samples, 1)
X = X[..., np.newaxis]

print(f"Final X shape for EEGNet: {X.shape}")

chans = X.shape[1]
samples = X.shape[2]


# =====================================================================
#               HELPERS: MODEL CREATION & FINE-TUNING
# =====================================================================

def create_eegnet_for_trial(trial):
    """Create an EEGNet model with hyperparams suggested by Optuna."""
    # Hyperparameters to tune
    F1 = trial.suggest_int("F1", 4, 16, step=4)              # [4, 8, 12, 16]
    D = trial.suggest_int("D", 1, 4)                         # spatial filters
    kernLength = trial.suggest_int("kernLength", 32, 128, step=32)
    dropoutRate = trial.suggest_float("dropoutRate", 0.3, 0.7)
    lr = trial.suggest_float("lr", 1e-5, 5e-4, log=True)

    model = EEGNet(
        nb_classes=1,
        Chans=chans,
        Samples=samples,
        dropoutRate=dropoutRate,
        kernLength=kernLength,
        F1=F1,
        D=D,
        F2=F1 * D,
        norm_rate=0.25,
        dropoutType='Dropout'
    )

    # load pretrained weights if available
    if os.path.exists(PRETRAINED_WEIGHTS_PATH):
        print(f"[Trial {trial.number}] Loading pretrained weights...")
        model.load_weights(PRETRAINED_WEIGHTS_PATH)
    else:
        print(f"[Trial {trial.number}] No pretrained weights, random init.")

    # Freeze everything except classifier head
    for layer in model.layers:
        if layer.name not in ["dense", "sigmoid"]:
            layer.trainable = False

    model.compile(
        loss=BinaryCrossentropy(),
        optimizer=Adam(learning_rate=lr),
        metrics=['accuracy']
    )

    return model


# =====================================================================
#                     OPTUNA OBJECTIVE (5-FOLD)
# =====================================================================

def objective(trial):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    fold_baccs = []

    for fold_idx, (train_index, val_index) in enumerate(skf.split(X, y), start=1):
        print(f"\n[Trial {trial.number}] Fold {fold_idx}/{N_SPLITS}")

        X_train, X_val = X[train_index], X[val_index]
        y_train, y_val = y[train_index], y[val_index]

        model = create_eegnet_for_trial(trial)

        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            )
        ]

        history = model.fit(
            X_train,
            y_train,
            epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=0  # keep Optuna output cleaner
        )

        y_pred_proba = model.predict(X_val, verbose=0).ravel()
        y_pred = (y_pred_proba >= 0.5).astype(int)

        bacc = balanced_accuracy_score(y_val, y_pred)
        fold_baccs.append(bacc)

        print(f"[Trial {trial.number}] Fold {fold_idx} Balanced Accuracy: {bacc:.4f}")

        # (optional) Pruning: stop trial early if it's clearly bad
        trial.report(bacc, step=fold_idx)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    mean_bacc = float(np.mean(fold_baccs))
    print(f"[Trial {trial.number}] Mean Balanced Accuracy over {N_SPLITS} folds: {mean_bacc:.4f}")
    return mean_bacc


# =====================================================================
#                        RUN OPTUNA STUDY
# =====================================================================

study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42)
)

# adjust n_trials as you wish
study.optimize(objective, n_trials=20, timeout=None)

print("\n================= Optuna Results =================")
print(f"Best trial: {study.best_trial.number}")
print(f"  Value (mean BAcc): {study.best_trial.value:.4f}")
print("  Params:")
for k, v in study.best_trial.params.items():
    print(f"    {k}: {v}")


# =====================================================================
#      OPTIONAL: RE-RUN 5-FOLD WITH BEST HYPERPARAMS FOR FULL METRICS
# =====================================================================

best_params = study.best_trial.params

acc_list = []
bacc_list = []
f1_list = []
mcc_list = []
cms = []

skf_final = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=123)

def create_best_model():
    F1 = best_params["F1"]
    D = best_params["D"]
    kernLength = best_params["kernLength"]
    dropoutRate = best_params["dropoutRate"]
    lr = best_params["lr"]

    model = EEGNet(
        nb_classes=1,
        Chans=chans,
        Samples=samples,
        dropoutRate=dropoutRate,
        kernLength=kernLength,
        F1=F1,
        D=D,
        F2=F1 * D,
        norm_rate=0.25,
        dropoutType='Dropout'
    )

    if os.path.exists(PRETRAINED_WEIGHTS_PATH):
        model.load_weights(PRETRAINED_WEIGHTS_PATH)

    for layer in model.layers:
        if layer.name not in ["dense", "sigmoid"]:
            layer.trainable = False

    model.compile(
        loss=BinaryCrossentropy(),
        optimizer=Adam(learning_rate=lr),
        metrics=['accuracy']
    )
    return model


fold_idx = 1
for train_index, val_index in skf_final.split(X, y):
    print(f"\n[Final Eval] Fold {fold_idx}/{N_SPLITS}")

    X_train, X_val = X[train_index], X[val_index]
    y_train, y_val = y[train_index], y[val_index]

    model = create_best_model()

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
    ]

    model.fit(
        X_train,
        y_train,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=0
    )

    y_pred_proba = model.predict(X_val, verbose=0).ravel()
    y_pred = (y_pred_proba >= 0.5).astype(int)

    acc = accuracy_score(y_val, y_pred)
    bacc = balanced_accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    mcc = matthews_corrcoef(y_val, y_pred)
    cm = confusion_matrix(y_val, y_pred)

    print(f"[Final Eval] Fold {fold_idx} Acc: {acc:.4f}, BAcc: {bacc:.4f}, F1: {f1:.4f}, MCC: {mcc:.4f}")

    acc_list.append(acc)
    bacc_list.append(bacc)
    f1_list.append(f1)
    mcc_list.append(mcc)
    cms.append(cm)

    fold_idx += 1

print("\n================= Final 5-fold Metrics (Best Hyperparams) =================")
print(f"Mean Accuracy:          {np.mean(acc_list):.4f} ± {np.std(acc_list):.4f}")
print(f"Mean Balanced Accuracy: {np.mean(bacc_list):.4f} ± {np.std(bacc_list):.4f}")
print(f"Mean F1 score:          {np.mean(f1_list):.4f} ± {np.std(f1_list):.4f}")
print(f"Mean MCC:               {np.mean(mcc_list):.4f} ± {np.std(mcc_list):.4f}")

mean_cm = np.mean(np.stack(cms), axis=0)
print("\nMean confusion matrix:\n", mean_cm)