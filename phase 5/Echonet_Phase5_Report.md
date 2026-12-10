# EchoNet-Dynamic Project — Phase 5 (FINAL)

**Student:** Skyler LaFisca (lafiscas@kean.edu)  

## Phase 5: Selected Single-State Controls for EMBC Closure

**Phase 5 Goal:** Test whether the strong Phase 4 performance of the extreme-area pair can be explained mainly by **informed selection of one ventricular state**, or whether access to **two contrasting ventricular states** provides additional predictive information.

This is an **evaluation-only closure experiment** for the EMBC paper.

**Do not train a new model.**

Use the existing Phase 4 **Single-state repeated** checkpoint and the saved frame-level LV-area predictions. Keep exactly the same eligible population, preprocessing, and three fixed clips per video used in Phases 3–4.

Use the Phase 3 / Phase 4 common population unless a technical error is found:

- Validation: **1279 videos**
- Test: **1266 videos**

## Research Question

Phase 4 showed:

- Random single-state repeated: test MAE **6.73**
- Extreme-area pair: test MAE **4.71**
- Full shuffled: test MAE **4.37**
- Full ordered: test MAE **4.14**

However, Random single-state and Extreme-area pair differ in two ways:

1. one frame vs. two frames
2. random frame selection vs. segmentation-informed extreme-state selection

Phase 5 asks:

**Can informed selection of a single maximum-area or minimum-area frame already explain most of the Phase 4 improvement, or does using both extreme states provide additional predictive information?**

---

# Task 0. Implementation Sanity Check

Before running the main evaluation, verify the following:

1. Use the **same three fixed 32-frame / period-2 clips** used in Phases 3–4.
2. For every clip, the maximum-area and minimum-area frame indices must exactly match the corresponding frame indices used to construct the Phase 4 Extreme-area pair.
3. Use the same saved frozen-segmentation LV-area values and the same tie rule as Phase 4: **first occurrence on ties**.
4. Each selected-single input must contain exactly **one unique source frame repeated 32 times**.
5. Keep all evaluation preprocessing and normalization identical to Phase 4.
6. Do not use ground-truth EF, prediction error, or manually labeled ED/ES information for frame selection.
7. Record any missing or invalid LV-area cases. Do not silently exclude videos.

Report one short implementation-check statement in the final Phase 5 report.

**Implementation check (passed).** The selected-single conditions were evaluated on the same Phase 3–4 population (1279 validation / 1266 test videos; validation: 9 excluded (9 × shorter than one 32x2 clip); test: 11 excluded (10 × shorter than one 32x2 clip, 1 × not in Phase 0 predictions), all already excluded in Phases 3–4, none on EF or error) and the same three fixed 32-frame / period-2 clips per video (clip start positions identical to Phase 4 for every clip). In all 3837 validation and 3798 test clips, the maximum-area and minimum-area frame indices (saved frozen-segmentation LV areas, `argmax`/`argmin`, first occurrence on ties) were identical to the two frames used in the Phase 4 Extreme-area pair input for every permutation seed (0 mismatches). Ties at the maximum/minimum occurred in 134/3837 validation and 167/3798 test clips and were resolved by first occurrence, as in Phase 4. Every input contained exactly one unique source frame repeated 32 times; no clip had a missing, non-finite or zero-range LV area, and no prediction was non-finite. Preprocessing check: re-running the Phase 4 Random single-state condition (seed 0) through the Phase 5 code on validation selected the same frame in every clip and reproduced the saved Phase 4 predictions (maximum absolute difference 0.000 EF points). Frame selection used only the segmentation-predicted LV area (no EF, error, or manual ED/ES labels). No model was trained; checkpoint = `output/single_state_training/best.pt`. Validation was used only for these checks; test was evaluated once.

---

# Task 1. Evaluate Maximum-Area Single-State Input

Use the existing Phase 4 **Single-state repeated** checkpoint.

For each fixed validation/test clip:

1. Select the frame with the **maximum predicted LV area**.
2. Repeat this frame **32 times** to create the R(2+1)D input.
3. Run inference using the existing Single-state repeated model.

Average the three clip predictions to obtain one EF prediction per video.

There is no evaluation seed for this condition because all 32 input positions contain the same frame.

Do not call this frame clinician-verified ED. Use **maximum-area frame**.

### Deliverable A: Maximum-Area Single-State Results

| Split | Input condition | Videos | EF MAE (points) | EF RMSE (points) |
|---|---|---:|---:|---:|
| Validation | Maximum-area single-state | 1279 | 7.37 | 9.78 |
| Test | Maximum-area single-state | 1266 | 7.54 | 9.95 |

**Result:** Test MAE 7.54 (validation 7.37), higher than the Random single-state model's 6.73 (Random − maximum-area = -0.82 (95% CI [-0.99, -0.64])).

---

# Task 2. Evaluate Minimum-Area Single-State Input

Use the same existing Phase 4 **Single-state repeated** checkpoint.

For each fixed validation/test clip:

1. Select the frame with the **minimum predicted LV area**.
2. Repeat this frame **32 times**.
3. Run inference using the same Single-state repeated model.

Average the three clip predictions to obtain one EF prediction per video.

There is no evaluation seed for this condition.

Do not call this frame clinician-verified ES. Use **minimum-area frame**.

### Deliverable B: Minimum-Area Single-State Results

| Split | Input condition | Videos | EF MAE (points) | EF RMSE (points) |
|---|---|---:|---:|---:|
| Validation | Minimum-area single-state | 1279 | 6.14 | 8.59 |
| Test | Minimum-area single-state | 1266 | 6.26 | 8.81 |

**Result:** Test MAE 6.26 (validation 6.14), lower than the Random single-state model's 6.73 (Random − minimum-area = +0.47 (95% CI [0.28, 0.66])).

---

# Task 3. Update the Information Hierarchy

Reuse the existing saved Phase 3–4 predictions for:

- Random single-state repeated
- Extreme-area pair
- Full shuffled
- Full ordered

Do not rerun or retrain these models unless an implementation error is found.

### Deliverable C: EMBC Information Hierarchy

| Condition | Distinct source frames per clip | Frame/state information | Correct chronological order? | Validation MAE | Test MAE | Test RMSE |
|---|---:|---|---|---:|---:|---:|
| Random single-state | 1 | Random state | No within-clip temporal information | 6.60 | 6.73 | 9.08 |
| Maximum-area single-state | 1 | Maximum predicted LV-area state | No within-clip temporal information | 7.37 | 7.54 | 9.95 |
| Minimum-area single-state | 1 | Minimum predicted LV-area state | No within-clip temporal information | 6.14 | 6.26 | 8.81 |
| Extreme-area pair | 2 | Maximum + minimum predicted LV-area states | No physiological order | 4.52 | 4.71 | 6.39 |
| Full shuffled | 32 | Full multi-state set | No physiological order | 4.40 | 4.37 | 5.86 |
| Full ordered | 32 | Full multi-state sequence | Yes | 4.11 | 4.14 | 5.54 |

MAE / RMSE in EF points, n = 1279 validation / 1266 test videos. Existing rows are recomputed from the saved Phase 3–4 predictions (unchanged; Random single, Extreme pair and Full shuffled = mean over their three fixed seeds).

For Random single-state, report the existing Phase 4 mean across its three fixed frame-selection seeds.

For Extreme-area pair and Full shuffled, report the existing mean across the three fixed permutation seeds.

Report both Maximum-area and Minimum-area results. Do not select one based on test performance and omit the other.

---

# Statistical Comparison

Use the same **paired percentile bootstrap with 10,000 video-level resamples** used in Phases 3–4.

The primary Phase 5 comparisons are:

1. Random single-state vs. Maximum-area single-state
2. Random single-state vs. Minimum-area single-state
3. Maximum-area single-state vs. Extreme-area pair
4. Minimum-area single-state vs. Extreme-area pair

Define each reported difference as:

**MAE of the first condition − MAE of the second condition**

Therefore, a positive value means that the first condition has higher error.

For Random single-state, use the mean per-video absolute error across its three fixed evaluation seeds before computing the paired comparison.

For Extreme-area pair, use the mean per-video absolute error across its three fixed permutation seeds before computing the paired comparison.

Report the paired effect size and **95% bootstrap confidence interval**.

Do **not** add t-tests, Wilcoxon tests, ANOVA, multiple-comparison procedures, or additional p-values.

### Deliverable D: Primary Paired Comparisons

| Comparison | Test MAE difference | Paired 95% CI |
|---|---:|---:|
| Random single − Maximum-area single | -0.82 | [-0.99, -0.64] |
| Random single − Minimum-area single | +0.47 | [0.28, 0.66] |
| Maximum-area single − Extreme pair | +2.84 | [2.50, 3.17] |
| Minimum-area single − Extreme pair | +1.55 | [1.30, 1.82] |

Difference = MAE of first condition − MAE of second (positive: first condition has higher error); paired percentile bootstrap, 10,000 video-level resamples, n = 1266 test videos.

---

# Interpretation

Phase 5 is intended to close the main interpretation gap from Phase 4. Do not force the results into a preferred outcome.

## Outcome A: Both selected single-state conditions remain clearly worse than the Extreme-area pair

If Maximum-area single and Minimum-area single both remain meaningfully worse than the Extreme-area pair, and the paired comparisons consistently favor the pair:

**Supported interpretation:** Informed selection of one ventricular state alone does not explain the Phase 4 result. Combining two contrasting ventricular states provides additional predictive information under the current model and evaluation setup.

The EMBC framing may emphasize:

**contrasting cardiac-state information**

Do not claim that Phase 5 perfectly isolates the causal effect of state comparison.

## Outcome B: One selected single-state condition approaches the Extreme-area pair

If Maximum-area single or Minimum-area single performs close to the Extreme-area pair:

**Supported interpretation:** A substantial part of the apparent Extreme-area pair advantage may come from selecting an informative cardiac state rather than from combining two states.

The EMBC framing should emphasize:

**state-aware / phase-aware frame selection**

Do not add new experiments simply to rescue the contrasting-state hypothesis.

## Outcome C: Intermediate or mixed result

If informed single-state selection improves substantially over Random single-state but still remains clearly worse than the Extreme-area pair:

**Supported interpretation:** Both informed state selection and access to contrasting ventricular states may contribute.

Report the effect sizes directly. Do not force a binary conclusion.

If Maximum-area and Minimum-area single-state performance differs noticeably, report the asymmetry descriptively. Do not launch additional phase-bin or subgroup analyses.

---

# Interpretation Guardrails

1. The Phase 5 selected-single inputs are evaluated using a model trained with **randomly selected single frames**. Therefore, this is a low-cost diagnostic control, not a perfectly matched causal training experiment.
2. Maximum-area and minimum-area frames are selected using the frozen segmentation model. They are not clinician-verified ED/ES frames.
3. Do not describe the Phase 4 hierarchy as a precise causal decomposition such as “X% of EF information comes from state contrast.”
4. Do not claim that chronological order is irrelevant. The current evidence supports that correct order provides a **smaller incremental benefit** than the availability of multiple informative cardiac states under this setup.
5. Small differences among the best-performing conditions should be interpreted cautiously because each training condition is represented by a single training run.

---

# Phase 5 Completion

Submit **one concise Markdown report** containing:

1. The Task 0 implementation sanity-check statement
2. Deliverable A: Maximum-area single-state results
3. Deliverable B: Minimum-area single-state results
4. Deliverable C: Updated six-condition information hierarchy
5. Deliverable D: Four primary paired bootstrap comparisons
6. A short answer to:

**Can informed selection of one ventricular state explain the Phase 4 Extreme-area pair performance, or does access to two contrasting ventricular states provide additional predictive information?**

Use validation only to verify that the implementation is correct. Both Maximum-area and Minimum-area conditions are pre-specified and should be reported. After the procedure is verified, run the fixed test evaluation once.

## Answer

**Can informed selection of one ventricular state explain the Phase 4 Extreme-area pair performance, or does access to two contrasting ventricular states provide additional predictive information?**

**Informed selection of one ventricular state does not explain the Phase 4 result (Outcome A).** Both selected single-state conditions remain clearly worse than the Extreme-area pair, and both paired comparisons favour the pair; informed selection gives at most a modest gain over a random frame. On test (n = 1266), Random single-state MAE is 6.73, Maximum-area single 7.54, Minimum-area single 6.26, and Extreme-area pair 4.71. Paired differences (Random − selected; positive = selected frame is better): maximum-area -0.82 (95% CI [-0.99, -0.64]), minimum-area +0.47 (95% CI [0.28, 0.66]). Relative to the pair, Maximum-area single − pair = +2.84 (95% CI [2.50, 3.17]) and Minimum-area single − pair = +1.55 (95% CI [1.30, 1.82]). Of the 2.02-point Random-single → pair gap, the minimum-area frame recovers 23%, while the maximum-area frame is worse than a random frame (it widens the gap by 40%). The two selected states differ descriptively: the minimum-area frame gives the lower error (MAE 6.26 vs 7.54). Under the current model and evaluation setup, combining two contrasting ventricular states provides predictive information beyond what an informatively selected single state supplies; the EMBC framing can emphasise **contrasting cardiac-state information**. Caveats: the selected-single inputs were scored by a model trained on *randomly* selected single frames, so this is a low-cost diagnostic control rather than a matched causal training experiment (a model trained on max- or min-area frames might do better); the maximum- and minimum-area frames come from the frozen segmentation model and are not clinician-verified ED/ES; each training condition is a single run, and the confidence intervals reflect test-population uncertainty only. These results do not support a precise causal decomposition of EF information.

*Code:* `phase 5/run_eval.py`, `phase 5/analyze.py`, `phase 5/build_report.py`, `phase 5/run_phase5.sh`; outputs in `phase 5/output/`.

## Stop Rule

**Stop after completing the analyses above.**

Do not add:

- new model training
- additional training seeds
- additional frame-count experiments
- ED/ES-enriched retraining
- new architectures or backbones
- external datasets
- subgroup analyses
- hyperparameter searches
- additional statistical tests
- additional phase bins
- new figures unless needed to diagnose an implementation error

After Phase 5, move directly to the EMBC manuscript.
