# EchoNet-Dynamic Project

## Phase 1: Beat Reliability Analysis and EF Aggregation Baselines

**Phase 1 Goal:** Determine whether differences in cardiac-beat reliability can explain EF prediction errors and whether simple reliability-aware aggregation improves video-level EF estimation.

Use the original EchoNet-Dynamic dataset and the **official train/validation/test split**. Continue from the working Phase 0 pipeline. **Keep the segmentation and EF regression models frozen. Do not train a new video backbone in this phase.**

## Research Question

The original pipeline detects cardiac beats, predicts EF for each beat, and averages the beat predictions to produce a video-level EF estimate.

**Are all detected beats equally reliable, or can beat-level predictions and LV motion signals help us produce a more accurate video-level EF?**

This phase has two steps: (1) measure beat reliability and its relationship to EF error; (2) compare simple ways of aggregating beat predictions. A learned weighting model is **not** required in Phase 1.

---

# Task 1. Collect Beat-Level Predictions and LV Motion Features

Run the reproduced Phase 0 pipeline on the **validation and test sets**, using the same frozen models and beat-detection procedure.

For each video, collect:

- Ground-truth video EF and original final EF prediction.
- Number of detected beats and EF prediction for every beat.
- Duration of each detected beat (in frames or seconds, consistently).
- Predicted LV area over time from segmentation, with ED/ES peaks or extrema used for beat detection.

For each beat, compute these simple descriptors:

1. **EF deviation:** absolute difference between the beat EF and the median beat EF in that video.
2. **Duration deviation:** absolute difference between the beat duration and the median duration in that video.
3. **LV area change:** relative area contraction, `(max area - min area) / max area`, within that beat.
4. **Area-curve irregularity:** a simple measure of fluctuations in the LV area curve (define the formula in your report).

These are candidate *reliability indicators*, not ground-truth labels of beat quality. **Do not label an individual beat as correct or incorrect based on the video EF label.**

### Deliverable A: Dataset Summary

| Split | Total videos | Videos with ≥1 detected beat | Videos with ≥2 detected beats | Videos with no detected beat | Mean beats/video |
|---|---:|---:|---:|---:|---:|
| Validation | | | | | |
| Test | | | | | |

### Deliverable B: Three Real Examples

Select three validation videos: one with low beat-EF disagreement, one with high disagreement, and one with clearly irregular LV-area behavior (if available). For each, plot the LV-area curve with detected beats marked and report the individual beat EF predictions, final EF, and ground-truth EF.

---

# Task 2. Evaluate Whether Beat Reliability Signals Predict Video-Level Error

Start with the **validation set**. For each video with at least two detected beats, calculate:

- Standard deviation of beat EF predictions (**beat-EF disagreement**).
- Mean EF deviation, duration deviation, LV area change, and area-curve irregularity across beats.
- Absolute error of the **original mean-aggregated EF prediction**.

For videos with only one detected beat, beat-EF disagreement is undefined; report them separately. Do not silently set disagreement to zero.

### Deliverable A: Correlation Analysis (Validation Set)

Use Spearman correlation between each video-level indicator and the original EF absolute error.

| Video-level indicator | Spearman ρ with absolute EF error | Number of videos |
|---|---:|---:|
| Beat-EF disagreement | | |
| Mean EF deviation | | |
| Mean duration deviation | | |
| Mean LV area change | | |
| Mean area-curve irregularity | | |

### Deliverable B: Error by Beat-Disagreement Quartile (Validation Set)

Sort eligible videos by beat-EF disagreement and divide them into four equally sized groups.

| Beat-EF disagreement quartile | Number of videos | Original EF MAE |
|---|---:|---:|
| Q1 (lowest) | | |
| Q2 | | |
| Q3 | | |
| Q4 (highest) | | |

Include **one scatter plot** of beat-EF disagreement vs. video-level absolute EF error.

In a short paragraph, explain whether there is a meaningful association. A weak or absent association is a valid research result.

---

# Task 3. Compare Simple EF Aggregation Methods

Use exactly the same detected beats and frozen EF predictions for every method.

Compare:

1. **Mean:** arithmetic mean of all beat EF predictions (original baseline).
2. **Median:** median beat EF.
3. **Trimmed mean:** remove the highest and lowest beat EF if at least five beats are present; otherwise use the ordinary mean.
4. **EF-consistency weighted mean:** weight beats using their absolute deviation from the within-video median EF.
5. **LV-quality weighted mean:** weight beats using a simple combination of duration deviation and LV-area irregularity. Define the weights clearly.

For methods 4 and 5, select any weighting scale or hyperparameters **using validation data only**. Keep them fixed for test evaluation. If an indicator is unavailable or undefined, specify a consistent fallback to the ordinary mean.

**Important:** The baseline for this task is the mean over the **same detected beat predictions**. If the Phase 0 final-output script produces a different prediction because of additional processing, report that separately and explain the difference.

### Deliverable A: Validation Results

| Method | Number of evaluated videos | MAE (EF percentage points) | RMSE (EF percentage points) |
|---|---:|---:|---:|
| Mean (baseline) | | | |
| Median | | | |
| Trimmed mean | | | |
| EF-consistency weighted mean | | | |
| LV-quality weighted mean | | | |

Choose the proposed weighting rule and any hyperparameters based on validation results. Do not adjust them after viewing test performance.

### Deliverable B: Test Results

| Method | Number of evaluated videos | MAE (EF percentage points) | RMSE (EF percentage points) | MAE difference vs. mean (negative = better) |
|---|---:|---:|---:|---:|
| Mean (baseline) | | | | 0 |
| Median | | | | |
| Trimmed mean | | | | |
| EF-consistency weighted mean | | | | |
| LV-quality weighted mean | | | | |

Evaluate all five methods on the **same eligible test videos**. Report videos without usable beat predictions separately; do not claim that an aggregation method solved those failures.

### Deliverable C: Difficult-Video Analysis (Test Set)

Define the difficult group as the **highest beat-disagreement quartile using quartile thresholds fixed from validation**, and compare its MAE with the remaining eligible test videos.

| Group | Number of videos | Mean baseline MAE | Best selected method MAE |
|---|---:|---:|---:|
| High-disagreement videos | | | |
| Other videos | | | |

Include a paired **95% bootstrap confidence interval** for the test-set MAE difference between the selected method and the mean baseline, resampling at the video level. The interval should include zero if the evidence is inconclusive.

---

# Phase 1 Completion

Submit **one short report** containing the required tables, three LV-area examples, the scatter plot, and brief answers to these questions:

1. How often does beat detection succeed, and how many beats are available per video?
2. Which reliability indicators, if any, are associated with EF error?
3. Do robust or reliability-weighted aggregation methods outperform the original mean on the same test videos?
4. Are improvements larger on difficult videos, and are they supported by the paired confidence interval?

**Do not introduce learned attention, retrain the EF model, or add an external dataset yet.** After reviewing these results, the next phase can focus on either learned beat weighting or another direction if the reliability signals are not useful.

## References

- Ouyang et al., *Video-based AI for beat-to-beat assessment of cardiac function*. Nature, 2020.
- Official EchoNet-Dynamic repository: https://github.com/echonet/dynamic
