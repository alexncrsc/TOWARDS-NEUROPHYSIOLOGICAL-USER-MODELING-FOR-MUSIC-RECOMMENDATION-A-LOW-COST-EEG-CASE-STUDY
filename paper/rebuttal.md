# Author response: "Towards Neurophysiological User Modeling for Music Recommendation"

We thank the three reviewers for their careful reading. Two reviewers raise the same central concern:
the liked/disliked labels may be confounded with musical genre. We agree that this needed a direct
test, and we have addressed it with new analyses on the existing data. We also re-ran **every
experiment** under a stricter protocol, in which **no track appears in both training and test**,
using nested hyper-parameter selection, three seeds, track-level bootstrap confidence intervals and
permutation tests. Code, per-trial metadata (track, genre, day, rating) and all out-of-fold
predictions are public: <https://github.com/alexncrsc/TOWARDS-NEUROPHYSIOLOGICAL-USER-MODELING-FOR-MUSIC-RECOMMENDATION-A-LOW-COST-EEG-CASE-STUDY>.

**Summary of new evidence**

| Question | Result (S1, track-disjoint) |
|---|---|
| Does performance survive when no song is shared between training and test? | Yes. Single models reach 78–81% (EEGNet 80.2 ± 3.3, MCC 61, AUC 88). An ensemble reaches 82.9% [80, 85]. All permutation p ≤ 0.001. |
| Within one genre (pop, liked vs. disliked)? | EEGNet 89.2% balanced accuracy [83, 94]. A genre-only predictor scores 50%. |
| Within Romanian pop/R&B only (same language and production style)? | EEGNet 85.4% [77, 95]. |
| Genre never seen in training (train without any pop, test on pop)? | 79–89% (EEG Conformer 89.1 [83, 95], EEGNet 87.0 [80, 93], hybrid 81.9 [75, 88]). |
| Same excerpts heard by other listeners who mostly agree with S1's labels? | S1-trained models give 6–8/16 on S2/S3, but 13–15/16 on S1's held-out session. A stimulus-driven decoder would have scored about 13/16 on S2/S3. |

---

## Reviewer 612B

**1. Preference vs. genre.** We agree this was the key open question. The revised paper adds a
dedicated Section 4.2 and Table 3, based on four controls.

1. **Genre-only predictor.** Predicting each track from its genre's majority label in the training
   folds gives 96.6% overall. This upper-bounds what genre alone explains, and it is at chance
   whenever both classes share a genre.
2. **Within-genre decoding.** Our dataset does contain pop on both sides (101 liked and 62 disliked
   trials; 55 vs. 15 tracks). On these trials EEGNet reaches **89.2%** balanced accuracy [83, 94].
   Restricted to *Romanian pop/R&B only* (8 liked vs. 11 disliked tracks, same language and
   production style), it reaches **85.4%** [77, 95].
3. **Unseen genre.** When we train on all non-pop trials and test on pop, the decoders reach
   **79–89%**. A preference rule learned on hip-hop, metal, Latin and folk therefore transfers to a
   genre where both classes share their acoustic category.
4. **Same stimulus, different listener.** On the shared 16-excerpt playlist, S2 and S3 agree with
   S1's labels on 13/16 excerpts. A stimulus or genre decoder trained on S1 would therefore score
   about 13/16 on them. It scores 6–8/16 against either label set, while scoring 15/16 on S1's own
   session.

We also report that the decoder's output tracks S1's 1–10 ratings after removing genre means
(ρ = 0.34, p < 1e-18). After also removing class means, a weak residual remains (ρ = 0.09,
p = 0.03). We present this graded effect as preliminary. We acknowledge in the Limitations that
genre-balanced playlists from more listeners are the definitive test.

**2. Song counts and splitting.** Thank you for spotting this inconsistency. The dataset contains
**348 distinct tracks** for S1 (183 liked, 168 disliked; 3 in both). The earlier "266" and
"425/107" counts referred to file identifiers, not tracks; this has been corrected. Each track was
presented 2.9 times on average, on different days. In the submitted version, different recordings
of the same track could fall into both training and test folds. **All results now use
track-grouped CV** (StratifiedGroupKFold), and an additional split also keeps recording days
disjoint. The accuracy cost is small (EEGNet: 85% → 80.2%), so the original finding was not driven
by repetition. The original TensorFlow EEGNet code gives the same value under the new protocol
(79.1%). Per-trial track/day metadata are released.

**3. Cross-subject conclusion.** We agree, and have softened the claim. Table 4 now reports exact
correct/16 counts, class balance and Clopper–Pearson intervals. On S2 and S3, no model differs from
chance (e.g., EEGNet 6/16 [15, 65]). We now describe this as the failure of *this particular
zero-shot transfer protocol*, and we discuss the different labeling procedures (pre-curated
playlists vs. post-listening ratings). We also found and fixed an issue: S1's 16-trial evaluation
previously included tracks seen in training. With these 54 trials excluded, S1 still scores
15/16 (p = 0.001).

**4. Benefit of the hybrid model; comparison with EEG Conformer.** We added EEG Conformer [Song et
al., 2023] and ShallowConvNet, with parameter counts, FLOPs and CPU latency (Table 2). Under the new
protocol the hybrid model (78.4%) is within 2 points of EEGNet (80.2%) and above EEG Conformer
(77.5%). It needs **4.8 MFLOPs per trial, 7× fewer than EEGNet and 58× fewer than the Conformer**
(1.3 ms on CPU), because it operates on compact spectral features. It is also the most robust
network when both tracks and recording days are disjoint (73.5% vs. 67.1% for EEGNet), and it
achieves 81.9% on the unseen-genre test. Most importantly, it **learns fastest from little
calibration data** (Fig. 4): with 3 minutes of data it reaches 66%, and with 34 minutes 74%, whereas
EEGNet is at 51% and 67%. We now present its contribution as data and compute efficiency for new
users rather than peak accuracy. Nested hyper-parameter tuning did not change its accuracy
(78.7%), so it is not under-tuned.

**5. Single participant; statistics.** The Limitations paragraph now states explicitly that the
main results come from one listener (the first author) and that the cross-listener set contains
three young male participants. Table 2 now reports accuracy and MCC consistently in percent (mean ±
SD over 5 folds × 3 seeds), 95% CIs from a track-level bootstrap, and track-level permutation tests.

**6. Missing details.**
- *Repository:* the URL is given above and in the paper.
- *Montage:* Fp1, Fp2, F7, F8, T7, T8, P3, P4 (10–20), with reference electrodes on both earlobes.
- *Ethics:* a Compliance with Ethical Standards statement has been added. All participants are
  adult volunteers who gave informed consent, including consent to anonymized release of their
  data.
- *Windows:* each recording lasts 18 s. The first 2.5 s are removed, leaving 15.5 s, and 3 s
  windows with a 1 s stride yield 13 windows (8 × 13 × 14 = 1456 features). The text previously
  called the raw recording "15.5 s"; this is now fixed.

## Reviewer A109

Thank you for the positive assessment. Following your suggestion, we added two modern deep
architectures, **EEG Conformer** (a convolutional transformer) and **ShallowConvNet**, alongside
EEGNet. We also tuned all classical models and the hybrid by nested cross-validation. Results are in
Table 2. Under the new protocol, the tuned classical models and the deep models perform comparably,
at about 78–81%, and an ensemble reaches 82.9%. EEG Conformer gives the best unseen-genre
performance (89.1%).

## Reviewer BD37

**1. Preference confounded with genre.** As you suggested, we compare against a genre-only predictor
on identical splits: it scores 96.6% overall but 50% within pop. We then report the genre-matched
EEG result you asked for. Within pop, liked vs. disliked reaches 89.2%. Within Romanian pop/R&B
alone, it reaches 85.4%. With pop excluded from training, the models reach 79–89%. The
"listeners who rate the same excerpts differently" analysis is in Sec. 4.2. An audio-feature
baseline was not possible, because the excerpts were streamed via the Spotify API and the audio
cannot be redistributed. We state this limitation; the genre-only predictor bounds track-level
stimulus metadata.

**2. Song counts and validation units.** There are 348 tracks (see 612B-2). The validation unit is
now the **track** for both Table 2 and Fig. 4. The learning-curve test set contains 70 tracks
(210 trials), disjoint from the 278 training tracks. Overlap counts per track and recording day
are in the released metadata, and a stricter split additionally keeps days disjoint. All
standardization, PCA, hyper-parameter selection and early stopping use training folds only;
preprocessing is per-trial.

**3. Transfer claim.** We agree and have reframed it as the failure of this transfer protocol
(see 612B-3). Table 4 gives correct/16, class balance and 95% CIs for each listener.
