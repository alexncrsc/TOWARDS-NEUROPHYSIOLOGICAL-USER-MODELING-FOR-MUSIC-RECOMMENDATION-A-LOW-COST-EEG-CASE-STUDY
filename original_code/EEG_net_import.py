import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, matthews_corrcoef, confusion_matrix, f1_score, balanced_accuracy_score
from eegmodels.EEG_Net import EEGNet  #repo
#imports
import os
import numpy as np
import mne
import pywt
import random
from scipy.signal import welch
from scipy.stats import entropy
from sklearn.model_selection import StratifiedKFold
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping


#filter+denoise
def bandpass_filter(eeg_data, sfreq=250, l_freq=4, h_freq=40):
    filtered_data = []
    for trial in eeg_data:
        trial_T = trial.T
        trial_filtered = mne.filter.filter_data(data=trial_T, sfreq=sfreq, l_freq=l_freq, h_freq=h_freq, verbose=False)
        filtered_data.append(trial_filtered.T)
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
        denoised_data.append(np.array(trial_denoised).T)
    return np.array(denoised_data)

#data load
def load_eeg_data(path, label):
    data_list, labels = [], []
    for f in os.listdir(path):
        if f.endswith(".npy"):
            data = np.load(os.path.join(path, f)).astype(np.float64)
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


liked_path = "data/eeg/S1_main/liked/"
disliked_path = "data/eeg/S1_main/disliked/"
fs = 250
skip_secs = 2.5
skip_samples = int(skip_secs * fs)

liked, y1 = load_eeg_data(liked_path, 1)
disliked, y0 = load_eeg_data(disliked_path, 0)
X_raw = np.array(liked + disliked, dtype=object)
y = np.array(y1 + y0)

# preproces
X = np.stack([x.T.astype(np.float64) for x in X_raw])

X = bandpass_filter(X, sfreq=fs)
X = wavelet_denoise_trials(X)



X = np.transpose(X, (0, 2, 1))
X = X[..., np.newaxis]
#model config
model = EEGNet(nb_classes=1, Chans=8, Samples=3875, dropoutRate=0.5, kernLength=64,
               F1=8, D=2, F2=16, norm_rate=0.25, dropoutType='Dropout')

model.compile(loss=BinaryCrossentropy(), optimizer=Adam(1e-3), metrics=['accuracy'])
model.summary()
#cross_calidation


# ==============================
# Train on full existing dataset, test on 3 external users
# ==============================

def pad_truncate_samples(data_3d, target_samples):
    # data_3d shape: (trials, channels, samples)
    current_samples = data_3d.shape[2]
    if current_samples == target_samples:
        return data_3d
    if current_samples > target_samples:
        return data_3d[:, :, :target_samples]
    # pad with zeros at the end
    pad_width = target_samples - current_samples
    pad_block = np.zeros((data_3d.shape[0], data_3d.shape[1], pad_width), dtype=data_3d.dtype)
    return np.concatenate([data_3d, pad_block], axis=2)

def load_pair(liked_dir, disliked_dir):
    liked_list, y_pos = load_eeg_data(liked_dir, 1)
    disliked_list, y_neg = load_eeg_data(disliked_dir, 0)
    X_list = liked_list + disliked_list
    y_vec = np.array(y_pos + y_neg)
    return np.array(X_list, dtype=object), y_vec

def preprocess_raw_trials(X_raw_obj):
    # to (trials, samples, channels)
    X_tmp = np.stack([x.T.astype(np.float64) for x in X_raw_obj])
    # same preprocessing as train
    X_tmp = bandpass_filter(X_tmp, sfreq=fs)
    X_tmp = wavelet_denoise_trials(X_tmp)
    # to (trials, channels, samples) then add last dim for EEGNet
    X_tmp = np.transpose(X_tmp, (0, 2, 1))
    X_tmp = X_tmp[..., np.newaxis]
    return X_tmp

print("\n=== Train on full base dataset, then evaluate on external users ===")
samples_from_data = X.shape[2]

model_full = EEGNet(nb_classes=1, Chans=8, Samples=samples_from_data, dropoutRate=0.5, kernLength=64,
                    F1=8, D=2, F2=16, norm_rate=0.25, dropoutType='Dropout')
model_full.compile(loss=BinaryCrossentropy(), optimizer=Adam(1e-3), metrics=['accuracy'])

model_full.fit(X, y, epochs=60, batch_size=16, verbose=1)

external_sets = [
    {
        "name": "S1",
        "liked": "data/eeg/cross_subject/S1/liked",
        "disliked": "data/eeg/cross_subject/S1/disliked",
    },
    {
        "name": "S2",
        "liked": "data/eeg/cross_subject/S2/liked",
        "disliked": "data/eeg/cross_subject/S2/disliked",
    },
    {
        "name": "S3",
        "liked": "data/eeg/cross_subject/S3/liked",
        "disliked": "data/eeg/cross_subject/S3/disliked",
    },
]

for ds in external_sets:
    print(f"\n--- Evaluating: {ds['name']} ---")
    X_raw_ext, y_ext = load_pair(ds["liked"], ds["disliked"])
    if X_raw_ext.size == 0:
        print("No trials found. Skipping.")
        continue
    X_ext = preprocess_raw_trials(X_raw_ext)
    # ensure same samples length as training
    X_ext = pad_truncate_samples(X_ext.squeeze(-1), samples_from_data)[..., np.newaxis]
    probs_ext = model_full.predict(X_ext)
    preds_ext = (probs_ext > 0.5).astype(int).ravel()
    acc_ext = accuracy_score(y_ext, preds_ext)
    mcc_ext = matthews_corrcoef(y_ext, preds_ext)
    f1_ext = f1_score(y_ext, preds_ext)
    bal_ext = balanced_accuracy_score(y_ext, preds_ext)
    cm_ext = confusion_matrix(y_ext, preds_ext)
    print(f"Accuracy: {acc_ext:.4f}")
    print(f"MCC: {mcc_ext:.4f}")
    print(f"F1: {f1_ext:.4f}")
    print(f"Balanced Acc: {bal_ext:.4f}")
    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm_ext)