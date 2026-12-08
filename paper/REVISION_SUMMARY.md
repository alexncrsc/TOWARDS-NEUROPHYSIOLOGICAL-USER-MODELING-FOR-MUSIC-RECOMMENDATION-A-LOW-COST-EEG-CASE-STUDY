# ICASSP 2027 revision — baseline for the next session (2026-12-08)

Paper: "Towards Neurophysiological User Modeling for Music Recommendation: A Low-Cost EEG Case Study" (Nicorescu, Nisioi).
Reviews: 612B Definite reject (points 1-6), A109 accept (wants modern DL), BD37 Marginal reject (points 1-3). Main concern: preference confounded with genre.
Key dates: acceptance notification 13 Jan 2027; final paper 27 Jan 2027.

## Where things are
| What | Path |
|---|---|
| Revised paper (Overleaf folder) | `ICASSP_2027/icassp2027_paper.tex`, `refs.bib`, `figures/`, `imagini_nou/` |
| Experiment workspace (venvs: `.venv` torch/MPS, `.venv_tf` TF 2.16) | `revision/` (scripts, `results/`, `logs/`, `figures/`) |
| Public GitHub repo (synced copy of code, results, paper, rebuttals) | `eeg-music-preference/` → github.com/alexncrsc/TOWARDS-NEUROPHYSIOLOGICAL-USER-MODELING-FOR-MUSIC-RECOMMENDATION-A-LOW-COST-EEG-CASE-STUDY |
| Dataset release (1048 .npy, anonymised, CC-BY-4.0) | `dataset_release/`; zip on GitHub release `dataset-v1.0` |
| Final rebuttal (398 words, all reviewers) | `rebuttal_400_words.txt` (= repo `paper/rebuttal_short.txt`) |
| Long plain-language rebuttal | repo `paper/rebuttal.txt` |
| Original thesis code | `Anliza_preferintelor_muzicale_pe_baza_de_date_EEG/` (`cohen_kappa.py`, `transformer_block_final.py`) |
| Raw recordings | `eeg_recordings/` (user_3/toate = S1; user_4 = 16-excerpt playlist, rating in file name) |

All paper numbers come from one script: `revision/final_numbers.py` → `results/paper_numbers.json`.
Repo copies of scripts have portable paths (`EEG_DATA_DIR`); when copying from `revision/` to the repo, patch result/figure paths to `'..', 'results'`.

## What was done
1. **Track-disjoint protocol**: StratifiedGroupKFold(5) by track × 3 seeds; 0 shared songs between train and test in all 15 splits. Validation for early stopping is also song-disjoint (GroupShuffleSplit). Also day-disjoint split and trial split (old protocol) for comparison.
2. **Statistics**: song-cluster bootstrap 95% CI, track-level permutation test (all models p≤0.001), Nadeau-Bengio corrected t-tests.
3. **Models**:
   - SVM kept at the original setting (linear, C=1, PCA 95%) = 70.6%.
   - Logistic regression, XGBoost and k-NN tuned with nested CV.
   - EEGNet trained 60 fixed epochs, as in the original code.
   - EEG Conformer and ShallowConvNet added.
   - The hybrid is a PyTorch port, architecture identical to `transformer_block_final.py` (234,785 parameters); patience is 10 and validation is song-disjoint.
   - The original `cohen_kappa.py` had a bug: PCA was fitted on unscaled features.
4. **Table 2** (accuracy %, mean±SD over 15 folds):

   | Model | Accuracy |
   |---|---|
   | Logistic regression | 80.9 |
   | SVM (linear) | 70.6 |
   | XGBoost | 78.2 |
   | k-NN | 70.7 |
   | ShallowConvNet | 68.6 |
   | Conformer | 77.5 |
   | EEGNet | 80.2 |
   | Hybrid | 78.4 |
   | **Ensemble** | **82.0** [79,85] |

   The ensemble is the mean probability of logreg_tuned, svm, xgb_tuned, conformer, eegnet60 and hybrid. The top models do not differ significantly from each other.
5. **85% issue**: the original TF EEGNet run 3× gives 80.2% on the trial split (folds 76-88%) and 79.2% on the track split. The 85% was a single favourable run; this is stated openly.
6. **Genre controls** (Table 3, balanced accuracy):
   - Genre-only predictor: 96.6% overall, 50% within a genre.
   - Within pop: EEGNet 89.2%.
   - Romanian pop only: 85.4% (controls language; liked pop is mostly international, disliked pop mostly Romanian).
   - Pop unseen in training: 79-89%.
   - Rating correlation: ρ=0.34 after removing genre means (driven by pop); ρ=0.09 (p=0.03) within genre and class.
7. **Transfer** (Table 4):
   - Models trained on S1 (946 trials, 54 playlist recordings excluded) score 14-15/16 on S1, but only 6-7/16 on S2/S3.
   - S2 and S3 each agree with S1 on 13/16 labels.
   - The result is framed as failure of this protocol, not proof that per-user calibration is necessary.
8. **Learning curve**:
   - Fixed test set of 70 songs (210 trials); training pool of 278 songs (790 trials); points from 1 to 204 minutes.
   - The hybrid is most accurate at most small budgets (2-8 and 34-55 min); SVM leads at 13-21 min.
   - At 204 min: Conformer 85%, EEGNet 82%, hybrid 79%, SVM 76%, XGBoost 74%.
9. **Complexity** (parameters / MFLOPs):

   | Model | Parameters | MFLOPs |
   |---|---|---|
   | EEGNet | 3k | 34 |
   | ShallowConvNet | 24k | 160 |
   | Conformer | 135k | 280 |
   | Hybrid | 235k | 4.8 (+~4 for feature extraction) |

10. **Paper text**:
    - Data section rewritten: 348 tracks (183 liked, 168 disliked, 3 both), 17 days.
    - Montage stated: Fp1, Fp2, F7, F8, T7, T8, P3, P4, earlobe references.
    - Headband and electrode figure added.
    - Window explanation: 18 s − 2.5 s = 15.5 s → 13 windows → 1456 features.
    - Limitations section added.
    - Ethics section is honest: no committee review, written consent.
    - Data/code link uses `xurl`; Nadeau-Bengio reference added.
11. **Verification pass**: every claim was re-checked against the data. Overstatements were fixed: significance of the weak models, "learns fastest", the rating correlation, transfer as "supporting evidence", day-split wording.
12. **ICASSP 2027 rules checked**:
    - Not double-blind, so the link with the name is OK.
    - No published rule on links, length or new results in the rebuttal.
    - The rebuttal likely goes to chairs, not reviewers.
    - **New rule: AI use must be disclosed in the Acknowledgments.**

## Open items / next steps
- [ ] Add an Acknowledgments section with an AI-use disclosure (required by ICASSP 2027 author guidelines) — awaiting user OK.
- [ ] User: upload the latest `icassp2027_paper.tex` + `figures/learning_curve.pdf` to Overleaf. Check compilation and page limit (no LaTeX locally).
- [ ] User: submit `rebuttal_400_words.txt`; check the form's own counter and any rule on links.
- [ ] Optional, not run (user declined positional encoding for now): hybrid ablation (CNN-only).
- [ ] User to confirm: songs were streamed (Spotify), not stored; feature-extraction cost ≈4 MFLOPs is an estimate.
- [ ] Keep the signed consent forms of S2/S3.

## Constraints
- Never add Co-Authored-By Claude to commits.
- Never publish S2/S3 real names.
- Never claim ethics approval.
- Ask before deleting files.
- The repo stays public.
