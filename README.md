# Towards Neurophysiological User Modeling for Music Recommendation: A Low-Cost EEG Case Study

Code, metadata and evaluation protocol for the ICASSP 2027 paper by
Alexandru-Gabriel Nicorescu and Sergiu Nisioi (University of Bucharest).

We record EEG with a low-cost 8-channel OpenBCI Cyton headband (Fp1, Fp2, F7, F8, T7, T8, P3, P4;
250 Hz) while a listener hears 15.5-second music excerpts. We then decode whether the listener
likes or dislikes each excerpt.

## Dataset

| Subset | Listener | Trials | Labels |
|---|---|---|---|
| `S1_main` | S1 | 1000 (514 liked / 486 disliked), 348 unique tracks, 17 recording days | pre-selected liked/disliked playlists; 665 trials also carry a 1-10 post-listening rating |
| `cross_subject/S1..S3` | S1, S2, S3 | 16 each (same 16 excerpts) | post-listening 1-10 rating, binarised |

Each `.npy` file is an `8 x 4500` array (8 channels x 18 s at 250 Hz). The first 2.5 s are
connection noise and are discarded, so 15.5 s are analysed. File names encode
`[rating_]title[_liked|_disliked]_YYYYMMDD_HHMMSS.npy`.

The EEG data are released under CC-BY-4.0 as
[`eeg_music_preference_dataset.zip`](https://github.com/alexncrsc/TOWARDS-NEUROPHYSIOLOGICAL-USER-MODELING-FOR-MUSIC-RECOMMENDATION-A-LOW-COST-EEG-CASE-STUDY/releases/tag/dataset-v1.0)
(release `dataset-v1.0`). Unzip it into `data/` so that
`data/eeg/S1_main/{liked,disliked}` and `data/eeg/cross_subject/S{1,2,3}/{liked,disliked}` exist,
or point `EEG_DATA_DIR` at the unpacked `eeg/` folder.

`data/metadata_s1.csv` holds one row per S1 trial: track id, genre, genre family, recording day,
rating and label. `src/build_metadata.py` builds it from the file names. Genres were assigned per
track and verified against public sources where possible (`genre_conf` column).

## Evaluation protocol

* **Track-disjoint cross-validation** (`StratifiedGroupKFold`, grouped by track). No song appears
  in both training and test, even as a different recording. This is the main protocol.
* **Day- and track-disjoint** variant (`track_day`).
* **Genre controls:**
  * within-genre (pop: liked vs disliked);
  * genre held out (train without any pop, test on pop);
  * within-track and within-genre rating correlations;
  * a genre-only predictor.
* **Cross-subject transfer** on the shared 16-excerpt playlist. Playlist tracks are excluded from
  S1 training.
* Preprocessing (2.5 s trim, 4-40 Hz FIR band-pass, db4 level-2 wavelet soft-thresholding) works on
  each trial separately. Feature standardisation, PCA and early stopping use training folds only.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd src
python build_metadata.py                                   # data/metadata_s1.csv
python run_cv.py --scheme track --models svm knn xgb --seeds 0 1 2
python run_cv.py --scheme track --models eegnet60 hybrid conformer shallow --seeds 0 1 2
python run_cv.py --scheme pop_holdout --models svm xgb eegnet60 hybrid conformer --seeds 0 1 2
python run_cv.py --scheme within_pop  --models svm xgb eegnet60 hybrid conformer --seeds 0 1 2
python tune_hybrid.py 0 1 2                                # nested hyper-parameter selection
python transfer.py                                         # Table: cross-subject transfer
python tune_classical.py && python tuned_controls.py      # nested tuning (Table 2) + tuned genre/transfer controls
python final_numbers.py                                    # every number in the paper -> results/paper_numbers.json
python learning_curve.py                                   # Fig.: accuracy vs calibration minutes
python analysis.py                                         # statistics -> results/summary.json
python make_figures.py
```

Deep models are implemented in PyTorch (`src/models.py`): EEGNet-8,2, ShallowConvNet, EEG Conformer
and the proposed hybrid CNN-Transformer. `src/tf_eegnet_track.py` runs the original TensorFlow EEGNet
code (`original_code/eegmodels`) under the same track-disjoint protocol.

`original_code/` contains the scripts used for the submitted version, kept for transparency.

## License

Code: MIT. Data: CC-BY-4.0.
