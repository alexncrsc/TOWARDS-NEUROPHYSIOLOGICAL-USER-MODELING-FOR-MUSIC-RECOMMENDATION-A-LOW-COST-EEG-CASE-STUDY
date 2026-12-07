import numpy as np
import mne


eeg_file = "data/eeg/S1_main/liked/8_KEEP_IT_COOL_liked_20250416_191625.npy"
baseline_file = "data/eeg/S1_main/disliked/3_Relinquished_disliked_20250416_191533.npy"
cut_start_sec = 2.5
low_freq, high_freq = 4, 40  # bandpass filter range
sampling_rate = 250


baseline_data = np.load(baseline_file)
eeg_data = np.load(eeg_file)

#2.5 sec remove
cut_samples = int(cut_start_sec * sampling_rate)
eeg_data = eeg_data[:, cut_samples:]
baseline_data = baseline_data[:, cut_samples:]

# mne obj
channel_names = [str(i) for i in range(8)]
info = mne.create_info(ch_names=channel_names, sfreq=sampling_rate, ch_types="eeg")
raw_eeg = mne.io.RawArray(eeg_data, info)
raw_baseline = mne.io.RawArray(baseline_data, info)

# bandpass
raw_eeg.filter(l_freq=low_freq, h_freq=high_freq, fir_design="firwin")
raw_baseline.filter(l_freq=low_freq, h_freq=high_freq, fir_design="firwin")

# extract
eeg_data = raw_eeg.get_data()
baseline_data = raw_baseline.get_data()

#SNR time domain
signal_power = np.mean(eeg_data ** 2, axis=1)  
noise_power = np.mean(baseline_data ** 2, axis=1)

snr_linear = signal_power / (noise_power + 1e-8)  
snr_db = 10 * np.log10(snr_linear)


print("SNR Linear:", snr_linear)
print("SNR (dB):", snr_db)
print("Mean EEG signal power:", np.mean(signal_power))
print("Mean baseline noise power:", np.mean(noise_power))
print("Mean SNR (linear):", np.mean(snr_linear))
print("Mean SNR (dB):", np.mean(snr_db))
