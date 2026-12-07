import os
import numpy as np
import mne
import matplotlib.pyplot as plt
import pywt
from mne.preprocessing import ICA

# ------------------------------------------------------------------
# 1) HELPER FUNCTIONS FOR BANDPASS FILTER AND WAVELET DENOISING
# ------------------------------------------------------------------

def bandpass_filter_single_trial(eeg_data, sfreq=250, l_freq=3, h_freq=40):
    filtered = mne.filter.filter_data(
        data=eeg_data,
        sfreq=sfreq,
        l_freq=l_freq,
        h_freq=h_freq,
        verbose=False
    )
    return filtered

def wavelet_denoise_one_channel(eeg_signal, wavelet='db4', level=2):
    coeffs = pywt.wavedec(eeg_signal, wavelet, level=level)
    thresholded_coeffs = []
    for i, coeff in enumerate(coeffs):
        if i == 0:
            thresholded_coeffs.append(coeff)
        else:
            threshold = np.median(np.abs(coeff)) / 0.6745
            coeff_new = pywt.threshold(coeff, threshold, mode='soft')
            thresholded_coeffs.append(coeff_new)
    denoised_sig = pywt.waverec(thresholded_coeffs, wavelet)
    return denoised_sig[: len(eeg_signal)]

def wavelet_denoise_single_trial(eeg_data, wavelet='db4', level=2):
    denoised_data = []
    for ch in range(eeg_data.shape[0]):
        channel_denoised = wavelet_denoise_one_channel(eeg_data[ch], wavelet, level)
        denoised_data.append(channel_denoised)
    return np.array(denoised_data)

# ------------------------------------------------------------------
# 2)Proc. per monstra
# ------------------------------------------------------------------

def process_song(file_path, sfreq=250.0):
    song_data = np.load(file_path)
    print(f"\n[INFO] Processing file: {file_path}")
    print(f"       Original shape: {song_data.shape}")

    # trim 2.5 sec
    song_data = song_data[:, int(sfreq * 2.5):]
    print(f"       Trimmed shape: {song_data.shape}")

   
    filtered_data = bandpass_filter_single_trial(song_data, sfreq=sfreq, l_freq=3, h_freq=40)


    denoised_data = wavelet_denoise_single_trial(filtered_data, wavelet='db4', level=2)

    #mne raw
    channel_names = ["F8", "T8", "P4", "P3", "T7", "F7", "Fp1", "Fp2"]
    info = mne.create_info(ch_names=channel_names, sfreq=sfreq, ch_types=["eeg"] * 8)
    raw = mne.io.RawArray(denoised_data, info)

    raw.set_montage(mne.channels.make_standard_montage("standard_1020"))

    #ICA
    ica = ICA(n_components=8, method='fastica', random_state=42)
    print("[INFO] Fitting ICA (8 components)...")
    ica.fit(raw)

   

    
   

    # Step 5: Plot topomaps
    fig, axes = plt.subplots(2, 4, figsize=(8, 5), gridspec_kw={'wspace': 0.01, 'hspace': 0.4})
    axes = axes.flatten()
    fig.suptitle(f"Componente ICA S1 – {os.path.basename(file_path)}", fontsize=12)

    for idx in range(8):
        ica.plot_components(
            picks=idx,
            inst=raw,
            axes=axes[idx],
            show=False,
            colorbar=False,
            cmap='RdBu_r'
        )
        
        axes[idx].set_title(f"IC {idx}", fontsize=14)

    plt.tight_layout(rect=[0, 0.05, 1, 0.95], pad=0.1)

    # Save plot
    save_folder = "data/eeg/cross_subject/S1/img/"
    os.makedirs(save_folder, exist_ok=True)
    output_file = f"ica_{os.path.splitext(os.path.basename(file_path))[0]}.png"
    full_output_path = os.path.join(save_folder, output_file)
    fig.savefig(full_output_path, dpi=300)
    print(f"[INFO] ICA topomap grid saved to {full_output_path}")




# ------------------------------------------------------------------
# 3) MAIN 
# ------------------------------------------------------------------

def main():
    liked_folder = "data/eeg/cross_subject/S1/liked/"
    disliked_folder = "data/eeg/cross_subject/S1/disliked/"

    for folder, label in [(liked_folder, "liked"), (disliked_folder, "disliked")]:
        if os.path.isdir(folder):
            files = [f for f in os.listdir(folder) if f.endswith(".npy")]
            for filename in files:
                filepath = os.path.join(folder, filename)
                process_song(filepath, sfreq=250.0)
        else:
            print(f"[WARNING] Folder not found: {folder}")

    print("\n[INFO] All files processed. Close any remaining plots to finish.")

if __name__ == "__main__":
    main()
