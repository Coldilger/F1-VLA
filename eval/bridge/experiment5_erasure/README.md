# Experiment 5 — Concept erasure (F1-VLA)

**Status: Level A run and decisive. Level B not started, scoped pending
Level A's outcome.** See mimic-video's copy of this experiment for the full
method writeup (LEACE vs. INLP rationale, O-LEACE caveat, self-test) --
identical method, identical code (`leace.py`, `scene_erasure_diagnostic.py`),
only the input features differ.

## Motivation

F1's Experiment 4 decisive control found the same catastrophic
current-pose failure as mimic-video's (~3.5x worse than a constant
predictor), despite F1's extraction never pooling spatially at all (all 30
real `gen_out` tokens kept individually, only channels compressed). That
cross-model agreement is what motivated testing "is pose information
present but masked by scene dominance" directly, with LEACE, rather than
assuming either model's extraction design was specifically at fault.

## A bug found and fixed along the way

The same leak affected F1's `positive_control.py` as mimic-video's: alpha
was selected by maximizing accuracy directly on the held-out val set. Fixed
identically (k-fold CV within train only). Re-run with the fix:

| variant | episode-identity accuracy (corrected) |
|---|---|
| finetuned | 100.0% (chance 2.5%, 40x) |
| pretrained | 100.0% (chance 2.5%, 40x) |

F1's original numbers happened to land on the same 100%/40x figure the leaky
method reported, so nothing here needed correcting numerically -- but the
method was still wrong and is fixed for consistency and for any future rerun.

## Results

Run 2026-08-18, features from `experiment4_probing/features_{variant}.npz`
(30 real `gen_out` tokens, individually kept, channel-projected), episode
-level split (30 train / 10 val episodes), n=400.

| variant | episode-ID before | episode-ID after erasure | current-pose gain before | current-pose gain after |
|---|---|---|---|---|
| finetuned | 100.0% (chance 3.3%) | **1.3%** | −254.2% | **−257.0%** |
| pretrained | 100.0% (chance 3.3%) | **0.0%** | −253.9% | **−257.0%** |

Erasure works as designed: episode identity collapses to at-or-below chance
on fresh held-out samples of the episodes it was fit to separate, for both
checkpoints. **Current pose does not become recoverable** -- if anything the
gain is marginally worse after erasure (well within what CV/alpha-selection
noise across two independent probe fits would produce, not a real effect).

## Verdict: matches mimic-video's, and this is the more informative half of
the cross-model result

Scene dominance is refuted as the explanation here too. Combined with the
Experiment 4 finding that F1's extraction never pooled spatially at all,
this is the stronger of the two models' results for ruling out "we averaged
away the localized signal": F1's pose information had nowhere to be lost to
pooling, no scene-identity confound was masking it either (verified, not
assumed), and it is still not there. Between the two remaining explanations
in `experiment4_probing/README.md` (extraction/pooling vs. genuine
data/signal scarcity), F1's result weighs more toward scarcity for this
model specifically, since the pooling explanation has now been eliminated
for it twice over.

## Level B: not started

Same reasoning as mimic-video's copy: building a causal re-injection test on
a pose direction that isn't reliably identifiable in the first place isn't
interpretable. Not scoped further pending an extraction change that makes
pose linearly recoverable at all, for either model.

## Files

- `leace.py` -- identical to mimic-video's copy (LEACE fit/erase + self-test)
- `scene_erasure_diagnostic.py` / `scene_erasure.slurm` -- Level A

## Not yet done

- [ ] Extend to LDA-1B once its Experiment 4 extraction point is resolved.

## Rerun with the corrected probe (2026-12-15, `erasure_fixed.py`, `future_beyond_current.py`)

The earlier Level A numbers were measured with the Experiment 4 ridge probe
that had no intercept, so their pose gains carry no information. Rerun on the
2026-12-14 re-extracted features with the corrected probe (intercept,
episode-grouped CV) and the Experiment 4 episode split. Gains over the
constant on held-out episodes; LEACE fit on the train split only.

| | F1-VLA | mimic-video | LDA-1B |
|---|---|---|---|
| before: current / future | +12.3% / −0.9% | +2.9% / −0.2% | +81.7% / +58.7% |
| episode identity erased (id acc. → ) | −1.1% / −0.4% (1.00 → 0.01) | −6.7% / +0.2% (1.00 → 0.05) | +71.3% / +55.6% (0.98 → 0.57) |
| current pose erased | 0.0% / −1.8% | 0.0% / −0.3% | 0.0% / −0.1% |
| random subspace of the same rank erased, 5 draws (mean) | +10.1% / −0.7% | −2.9% / −0.2% | +21.6% / −9.7% |
| future from the TRUE current pose alone (no features) | +2.6% | +2.1% | +66.3% |
| future minus its linear prediction from the true current pose, from the features | −1.1% | −0.1% | +3.0% |

Reading:

- **F1-VLA:** the little current pose it carries (+12%) goes with episode
  identity (erasing which scene it is removes it); no future information.
- **mimic-video:** current pose at noise level (random erasures move it by
  −16 to +4 points); no future information.
- **LDA-1B:** the pose is not a by-product of scene identity (erasing
  identity, only partly successful, leaves +71% / +56%). Erasing current pose
  removes the future readout, but so does erasing a random subspace of the
  same size (116 of 5120 dims with 600 samples), so the erasure alone cannot
  say why. The residual test answers it: the true current pose alone predicts
  the future change better (+66%) than the features do (+59%), and what the
  current pose does not explain is barely readable from the features (+3%,
  one split, no interval). So LDA-1B's "future" readout is almost entirely
  the current pose implying the next movement, not separate information about
  the future.
- **Caveat for F1-VLA and mimic-video:** on Bridge, even the true current
  pose predicts the 5-step future change only by +2-3%, so this target leaves
  little room for any representation to show future information.

## Nonlinear probes (2026-12-15, `mlp_probes.py`)

Does the conclusion above hold for a nonlinear probe ("the future is there,
just not linearly")? The ridge intercept flaw never applied to MLPs, but the
earlier MLP runs used older feature files and chose their stopping epoch on
the validation episodes. Here: the ProbeHead of
`experiment4_probing/train_probe.py` (2 × 256, ReLU, dropout 0.1), the same
episode split as above, weight decay and epochs chosen by 5-fold CV grouped by
episode on the training episodes only, refit with 3 initialisation seeds
(mean, range in brackets). Conditional probing (Hewitt et al. 2021): future
from [true current pose, features] minus future from the true current pose
alone; > 0 would mean the features add future information. Jobs 836070–836072
(300 epochs max); LDA-1B rerun with up to 1500 epochs (836106) because its CV
hit the 300-epoch cap; the 1500-epoch numbers are shown.

| gain over constant, % | F1-VLA | mimic-video | LDA-1B |
|---|---|---|---|
| current pose from features | +11.4 [+8.1, +14.9] | −24.0 [−33.5, −18.1] | +83.5 [+83.0, +84.2] |
| future change from features | −2.1 | −10.3 | +73.3 |
| future change from the true current pose | +2.7 | +2.2 | +80.0 |
| future from pose + features | −1.7 | −6.1 | +74.8 |
| **conditional gain (pp)** | **−4.4** | **−8.3** | **−5.2** |
| residual future from features | −1.6 | −12.5 | −13.8 |

Reading: no model's features add future information beyond the true current
pose for a nonlinear probe either; adding them to the pose makes the
prediction worse (more inputs to overfit, nothing to gain). LDA-1B's MLP reads
the future change better than ridge did (+73% vs +59%), but the true current
pose through the same MLP does better still (+80%). mimic-video's MLP falls
below the constant (4096 dims, 300 training samples): no pose readable.
F1-VLA's MLP matches the linear probe (+11% vs +12% current pose).
Same caveats: one split; LDA-1B 16 episodes.

## Intervals: every episode held out once (2026-12-15, `probe_ci.py`)

Advisor's point 3 applied to the probes: the numbers above come from one
episode split (a quarter of the episodes evaluated, no interval). Here the
corrected ridge probe is cross-fitted (4 folds by episode, so every episode is
held out once; 5 repeats with different fold assignments, held-out errors
averaged), and the 95% CI comes from a bootstrap over episodes. Gain over
the constant predictor, %; conditional = future from [true pose, features]
minus future from true pose (points, paired bootstrap).

| | F1-VLA (40 ep.) | mimic-video (40 ep.) | LDA-1B (16 ep.) |
|---|---|---|---|
| current pose from features | +5.0 [−0.1, +9.6] | −0.1 [−4.9, +3.9] | +79.3 [+74.2, +83.7] |
| future change from features | −0.0 [−0.2, +0.2] | +0.0 [−0.2, +0.3] | +56.8 [+44.8, +67.0] |
| future change from the true current pose | +0.4 [−1.2, +1.9] | +0.5 [−1.1, +1.8] | +65.7 [+52.6, +76.1] |
| future from pose + features | −0.0 [−0.3, +0.2] | +0.0 [−0.2, +0.3] | +60.4 [+49.1, +69.9] |
| **conditional (points)** | **−0.5 [−1.9, +1.2]** | **−0.5 [−1.8, +1.1]** | **−5.3 [−10.1, −1.2]** |
| residual future from features | +0.3 [−0.1, +0.6] | +0.1 [−0.2, +0.4] | +1.2 [+0.5, +2.3] |

Reading: the single split was favourable for F1-VLA (+12.3% there vs +5.0%
here, interval touching 0) and mimic-video (+2.9% vs −0.1%); these
cross-fitted numbers supersede it. No model's features add future
information beyond the true current pose: the conditional gain is never
positive and is significantly negative for LDA-1B; the residual version
finds at most 1–2%. LDA-1B rests on 16 episodes; an extension to 48
(`experiment4_probing/probe_more.slurm`, scene seeds 7016–7047) is running.

## Other hidden states: full forecast tokens and the action expert (2026-12-16, `extract_features_v2.py`, `probe_ci.py`)

Question from the rehearsal: is the null above a property of the readout
(30 forecast tokens compressed to 32 random directions each), or of the
model? Same 40 episodes × 10 frames, same targets (pose change over the next
5 steps), same cross-fitted probe and intervals as the table above
(jobs 836459–836461). Features:

- **forecast tokens, full**: output of the generation expert at the 30
  forecast positions, all 30 × 1024 values, no compression (alpha grid
  extended to 1e9 with `--alpha-max-log 9`; chosen alphas are inside it).
- **action expert, first / last flow step**: output of the action expert
  at the action-chunk positions (4 × 1024) on the first and the last of the
  10 denoising steps.

| gain over constant, % (95% CI) | forecast, compressed (above) | forecast, full | action expert, first step | action expert, last step |
|---|---|---|---|---|
| current pose from features | +5.0 [−0.1, +9.6] | +5.8 [+0.9, +10.7] | +7.5 [+3.6, +11.3] | +3.6 [+0.7, +6.3] |
| future change from features | −0.0 [−0.2, +0.2] | +0.2 [−0.2, +0.6] | +29.4 [+24.9, +33.6] | +25.0 [+20.5, +29.2] |
| future change from the true current pose | +0.4 [−1.2, +1.9] | +0.4 [−1.2, +1.9] | +0.4 [−1.2, +1.9] | +0.4 [−1.2, +1.9] |
| **conditional (points)** | **−0.5 [−1.9, +1.2]** | **−0.3 [−1.9, +1.4]** | **+29.1 [+24.8, +33.3]** | **+24.9 [+20.5, +29.1]** |
| residual future from features | +0.3 [−0.1, +0.6] | +0.8 [+0.1, +1.4] | +28.6 [+24.3, +32.6] | +24.4 [+20.4, +28.2] |

Reading:

- The compression was not hiding anything: the full forecast tokens give the
  same null on the future (+0.2%, conditional −0.3 points).
- The action expert's hidden state does predict the next 5 steps of motion
  (about +25–29%, beyond the true current pose). This is expected and is
  **not** evidence that foresight is used: the action expert receives the
  robot state as an input token and its output is the action chunk for
  exactly these steps, so it encodes the plan the robot then executes.
  It is a positive control: the same probe, on the same frames, finds
  future-motion information where the model has it.
- Together: inside F1-VLA, information about the upcoming motion exists
  (action expert) but is not readable from the forecast tokens that the
  action expert attends to.

## LDA-1B on 48 episodes (2026-12-17, job 840808, `probe_ci_48.json`)

The LDA-1B column above rested on 16 episodes. 32 more live RoboCasa
episodes were extracted (scene seeds 7016–7047, jobs 836179–836182,
`LDA-1B/eval/bridge/experiment4_probing/probe_more.slurm`) and merged with
the first 16 (`merge_more.py`; 48 episodes × 50 decisions = 2400 samples).
Same cross-fitted probe and intervals.

| LDA-1B | 16 episodes | **48 episodes** |
|---|---|---|
| current pose from features | +79.3 [+74.2, +83.7] | **+86.3 [+82.8, +88.8]** |
| future change from features | +56.8 [+44.8, +67.0] | **+70.1 [+64.8, +74.3]** |
| future change from the true current pose | +65.7 [+52.6, +76.1] | **+68.9 [+60.2, +75.8]** |
| future from pose + features | +60.4 [+49.1, +69.9] | **+72.9 [+67.8, +76.9]** |
| **conditional (points)** | **−5.3 [−10.1, −1.2]** | **+4.0 [+0.4, +8.5]** |
| residual future from features | +1.2 [+0.5, +2.3] | **+10.0 [+7.3, +13.3]** |

Reading:

- The sign of the conditional gain flipped. With 16 episodes, adding the
  5120 features to the true pose made the prediction worse (too few
  episodes to fit that many inputs); with 48, the features add a small,
  significant amount beyond the current pose (+4.0 points; residual +10%).
- So the earlier statement "LDA-1B holds no future information beyond its
  current pose" does not hold on 48 episodes. The hidden state carries the
  pose and a little more about the next movement.
- **What that extra information is, is not tested.** The model sees a
  short history of frames, so its hidden state can hold the recent motion
  (velocity), which the current pose alone does not contain; information
  about where the arm is moving is not the same as a forecast. The direct
  test is a stronger baseline: condition on the current *and the previous*
  pose (both are in the data, consecutive decisions of each episode) and
  see whether the features still add anything.
