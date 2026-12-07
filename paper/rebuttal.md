# Author response: "Towards Neurophysiological User Modeling for Music Recommendation"

We thank the three reviewers for their careful reading. Two reviewers raise the same central concern:
the liked/disliked labels may be confounded with musical genre. We agree that this needed a direct
test, and we have added such tests using the existing data. We also re-ran **every experiment**
under a stricter protocol:

- **no track** appears in both training and test data;
- all hyper-parameters are selected by nested cross-validation;
- results are averaged over three seeds;
- we report track-level bootstrap confidence intervals, permutation tests and corrected resampled
  t-tests between models.

Code, per-trial metadata (track, genre, day, rating) and all out-of-fold predictions are public:
<https://github.com/alexncrsc/TOWARDS-NEUROPHYSIOLOGICAL-USER-MODELING-FOR-MUSIC-RECOMMENDATION-A-LOW-COST-EEG-CASE-STUDY>.

**Summary of new evidence** (S1, track-disjoint)

| Question | Result |
|---|---|
| Does performance survive when no song is shared between training and test? | Yes. Tuned single models reach 78–81% (EEGNet 80.2 ± 3.3, MCC 61, AUC 88). A pre-declared ensemble reaches 82.9% [80, 85]. All permutation tests give p ≤ 0.001. |
| Within one genre (pop, liked vs. disliked)? | EEGNet 89.2% balanced accuracy [83, 95]. A genre-only predictor scores 50%. |
| Within Romanian pop/R&B only (same language and production style)? | EEGNet 85.4% [77, 95]. |
| Genre never seen in training (train without any pop, test on pop)? | 80–89% balanced accuracy (EEG Conformer 89.1, EEGNet 87.0, hybrid 81.9). |
| Same excerpts heard by other listeners who mostly agree with S1's labels? | S1-trained models score 6–7/16 on S2/S3, but 14–15/16 on S1's held-out session. A stimulus or genre decoder would score about 13/16 on S2/S3. |

---

## Reviewer 612B

**1. Preference vs. genre.** We agree this was the key open question. A new Section 4.2 and Table 3
report four controls.

1. **Genre-only predictor.** Predicting each track from its genre's majority label in the training
   folds gives 96.6% overall. This bounds what genre alone explains, and it is at chance whenever
   both classes share a genre.
2. **Within-genre decoding.** The dataset contains pop in both classes: 101 liked and 62 disliked
   trials (55 vs. 15 tracks). On these trials, EEGNet reaches **89.2%** balanced accuracy.
   Restricted to *Romanian pop/R&B only* (8 liked vs. 11 disliked tracks), it reaches **85.4%**.
3. **Unseen genre.** When we train on all non-pop trials and test on pop, the decoders reach
   **80–89%** (all p ≤ 0.001). A preference rule learned on hip-hop, metal, Latin and folk therefore
   transfers to a genre in which both classes share their acoustic category.
4. **Same stimulus, different listener.** See point 3.

We also show that the decoder's output follows S1's 1–10 ratings after removing genre means
(ρ = 0.34, p < 1e-18). A weak residual remains after also removing class means (ρ = 0.09,
p = 0.03). We present this graded effect as preliminary. The Limitations paragraph acknowledges
that genre-balanced playlists from more listeners are the definitive test.

**2. Song counts and splitting.** Thank you for spotting this inconsistency. The S1 set contains
**348 distinct tracks** (183 liked, 168 disliked; 3 in both classes). The earlier counts ("266",
"425/107") were not computed over distinct tracks; they have been corrected. Each track was
presented 2.9 times on average. 130 tracks were presented once, and 168 were presented on at least
two different days.

In the submitted version, different recordings of the same track could fall into both training and
test folds. **All results now use track-grouped CV** (StratifiedGroupKFold). An additional split
also keeps recording days disjoint.

Song repetition does **not** inflate the results. Re-running the original TensorFlow EEGNet code
with 3 seeds gives:

- 80.2 ± 3.6% on the old trial-level split, with single folds ranging from 76% to 88%;
- 79.2 ± 3.3% on the new track-disjoint split.

Our PyTorch port gives 79.6% and 80.2% on the same two splits. The 85% in the submission came from
a single run at the upper end of this fold-to-fold variability. All numbers in the revision come
from the released code. Per-trial track and day metadata are released.

**3. Cross-subject conclusion.** We agree and have softened the claim. Table 4 now reports exact
correct/16 counts, class balance and Clopper–Pearson intervals. On S2 and S3, no model differs from
chance; for example, EEGNet scores 6/16 [15, 65]. We now describe this result as the failure of
*this particular zero-shot transfer protocol*.

Regarding the different labeling procedures: S1's 16 playlist labels were also obtained from
post-listening ratings, and the S1-trained models predict them at 14–15/16. The change of labeling
procedure therefore cannot by itself explain the failure on S2/S3.

We also found and fixed an issue: S1's playlist evaluation previously used models trained on
recordings of six playlist tracks. All 54 such trials are now excluded from training.

**4. Benefit of the hybrid model; comparison with EEG Conformer.** We added EEG Conformer [Song et
al., 2023] and ShallowConvNet, with parameter counts and FLOPs (Table 2). Under the new protocol,
the hybrid model (78.4%) is statistically indistinguishable from EEGNet (80.2%; corrected t-test
p = 0.24) and from the Conformer (77.5%).

Its advantages are the following:

- **It learns fastest from little calibration data** (Fig. 3). With 3 minutes of data it reaches
  66%, versus 51% for EEGNet. With 34 minutes it reaches 74%, versus 67%.
- **Its network cost is low:** 4.8 MFLOPs per trial, which is 7× fewer than EEGNet and 58× fewer
  than the Conformer. Feature extraction adds about 4 MFLOPs, and the paper states this.

Nested tuning over 16 configurations did not improve it (78.7%), so the hybrid is not under-tuned.
We now present its contribution as data-efficient calibration rather than peak accuracy.

**5. Single participant; statistics.** The Limitations paragraph now states explicitly that the
main results come from one listener (the first author), and that the cross-listener set contains
three young male participants. Table 2 now reports accuracy and MCC consistently in percent, as the
mean ± SD over 5 folds × 3 seeds, with 95% CIs from a track-level bootstrap and track-level
permutation tests. We also add corrected resampled t-tests [Nadeau & Bengio, 2003]. The best models
do not differ significantly from each other; ShallowConvNet and k-NN are significantly worse.

**6. Missing details.**

- *Repository and data:* code, metadata and the full EEG dataset (CC-BY-4.0, release `dataset-v1.0`) are at the URL above, which is also given in the paper.
- *Montage:* Fp1, Fp2, F7, F8, T7, T8, P3, P4 (10–20 system), with reference electrodes on both
  earlobes. The new Fig. 1 shows the electrode positions.
- *Ethics:* a Compliance with Ethical Standards statement has been added. All participants are
  adult volunteers who gave informed consent, including consent to anonymized release of their
  data.
- *Windows:* each recording lasts 18 s. The first 2.5 s are removed, leaving 15.5 s, and 3 s windows
  with a 1 s stride give ⌊(15.5 − 3)/1⌋ + 1 = 13 windows, i.e., 8 × 13 × 14 = 1456 features. The
  submission wrongly called the raw recording "15.5 s"; this is now fixed.

## Reviewer A109

Thank you for the positive assessment. Following your suggestion, we added two modern deep
architectures, **EEG Conformer** (a convolutional transformer) and **ShallowConvNet**, alongside
EEGNet. We also tuned the classical models by nested cross-validation. Results are in Table 2.
Under the new protocol, the tuned classical models and the deep models perform comparably, at about
78–81%, and an ensemble reaches 82.9%. EEG Conformer gives the best unseen-genre performance
(89.1%).

## Reviewer BD37

**1. Preference confounded with genre.** As you suggested, we compare against a genre-only predictor
on identical splits. It scores 96.6% overall but 50% within pop.

We then report the genre-matched EEG results:

- within pop, liked vs. disliked: **89.2%**;
- within Romanian pop/R&B alone: **85.4%**;
- with pop excluded from training: **80–89%**.

Sec. 4.2 includes the comparison you suggested between listeners who rate the same excerpts
differently. An audio-feature baseline was not possible, because the excerpts were streamed via
the Spotify API and not stored. We state this limitation; the genre-only predictor bounds what
track-level stimulus metadata explains.

**2. Song counts and validation units.** There are 348 tracks (see 612B-2), with overlap counts by
track and day given in Sec. 2 and in the released metadata. A trial is one presentation of a
15.5 s excerpt of a track. The grouping key is now the **track** for both Table 2 and the
learning curve (Fig. 3). The learning-curve test set contains 70 tracks (210 trials), disjoint
from the 278 training tracks. A stricter split also keeps recording days disjoint (71–74% for the
networks).

Standardization, PCA, hyper-parameter selection and early stopping use training folds only.
Filtering and denoising operate on single trials.

**3. Transfer claim.** We agree and have reframed it as the failure of this transfer protocol
(see 612B-3). Table 4 gives correct/16, class balance and 95% CIs for each listener.
