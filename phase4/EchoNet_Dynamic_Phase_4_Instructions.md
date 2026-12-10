# EchoNet-Dynamic Project

## Phase 4: Static Appearance vs. Cardiac-State Information in EF Regression

**Phase 4 Goal:** Determine what information from an echocardiographic video is actually needed for EF regression: static appearance, comparison between a small number of cardiac states, broader cardiac-state diversity, or correct chronological order.

Continue from the completed Phase 0–3 work using the **official EchoNet-Dynamic splits**. Keep the same R(2+1)D-18 architecture, EF regression objective, preprocessing, training procedure, and three-clip evaluation protocol used in Phase 3.

Phase 3 showed that a model trained on shuffled frames achieved nearly the same EF accuracy as the ordered model, even though a frozen ordered model failed badly when its frames were shuffled. This suggests that **correct chronological order may not be the main source of useful video information**.

Phase 4 will test what information remains necessary when the training input is matched to the evaluation input.

Do not develop a new architecture or attempt to improve EF accuracy in this phase.

## Research Question

**What does the video model gain from seeing multiple frames?**

We will compare four levels of available information:

1. **Static appearance:** one source frame per clip, repeated to fill the input.
2. **Extreme-state pair:** two source frames representing the largest and smallest predicted LV areas in the clip.
3. **Full multi-state information without chronological order:** the existing Phase 3 shuffled-trained model.
4. **Full multi-state information with chronological order:** the existing ordered model.

Only the first two conditions require new training.

The purpose is to determine whether good EF prediction requires:

- only static cardiac appearance,
- comparison between two strongly different ventricular states,
- broader sampling of multiple cardiac states,
- or correct physiological temporal order.

A negative or mixed result is acceptable.

---

# Task 1. Train a Single-State Repeated-Frame Model

Train one new R(2+1)D-18 model using the same Phase 0 / Phase 3 training procedure.

For each original 32-frame training clip:

1. Randomly select **one source frame** from the 32 sampled frames.
2. Repeat that same frame **32 times** to create the network input.
3. Use the original video-level EF label.

Select a new source frame each time a training clip is loaded so that the model cannot depend on one fixed cardiac phase or frame position.

This condition contains **no within-clip motion, state transition, or cross-state comparison**. The model can only learn EF-related information available from individual cardiac images.

Use the same initialization, optimizer, learning-rate schedule, number of epochs, augmentation, and checkpoint-selection procedure as the matched training comparison in Phase 3.

### Evaluation

Use the **same three fixed validation and test clips from Phase 3**.

For each clip, select one of its 32 source frames and repeat it 32 times.

Use **three fixed frame-selection seeds**. Evaluate the seeds separately, then report the mean and range of the metrics. Do not choose the best seed and do not average predictions across seeds.

For each seed, average the three clip predictions to obtain one EF prediction per video.

This should be interpreted as a **static-frame model with no within-clip temporal comparison**, not as a claim that only one image from the entire video is used.

### Deliverable A: Single-State Results

| Split | Model / input | Videos | EF MAE (points) | EF RMSE (points) | Metric range across 3 frame-selection seeds |
|---|---|---:|---:|---:|---:|
| Validation | Single-state repeated | | | | |
| Test | Single-state repeated | | | | |

---

# Task 2. Train an Extreme-Pair Model

Train one additional R(2+1)D-18 model designed to test whether **two strongly different ventricular states are sufficient** for EF regression.

For each original 32-frame training clip:

1. Use the frozen frame-level LV segmentation model to obtain the predicted LV area for each of the 32 source frames.
2. Select the frame with the **largest predicted LV area**.
3. Select the frame with the **smallest predicted LV area**.
4. Create 16 copies of each selected frame, producing 32 total input positions.
5. Randomly shuffle the 32 positions before giving them to the network.
6. Apply a fresh random permutation whenever the training clip is loaded.

Do **not** call these frames clinician-verified ED and ES. Refer to them as the **maximum-area frame** and **minimum-area frame**, or together as the **extreme-area pair**.

The random permutation is important. The model should have access to the two ventricular states but should not receive an artificial fixed temporal sequence such as 16 large-area frames followed by 16 small-area frames.

If frame-level LV areas are not already available for the training split, generate them using the **same frozen segmentation model used in Phase 3**. Do not retrain or modify the segmentation model.

If a training clip has an invalid or zero LV-area range, resample another valid clip when possible and record how often this occurs. Do not exclude samples based on EF value or prediction error.

Use exactly the same R(2+1)D training setup as Task 1.

### Evaluation

Use the same three fixed validation and test clips from Phase 3.

For each clip:

1. Identify the maximum-area and minimum-area source frames.
2. Repeat each one 16 times.
3. Shuffle the resulting 32 positions using **three fixed permutation seeds**.

Evaluate each seed separately and report the mean and range of the metrics. Do not choose the best seed and do not average predictions across seeds.

For each seed, average the three clip predictions to obtain one EF prediction per video.

### Deliverable B: Extreme-Pair Results

| Split | Model / input | Videos | EF MAE (points) | EF RMSE (points) | Metric range across 3 permutation seeds |
|---|---|---:|---:|---:|---:|
| Validation | Extreme-pair shuffled | | | | |
| Test | Extreme-pair shuffled | | | | |

---

# Task 3. Build the Information Hierarchy

No additional training is required for this task.

Combine the two Phase 4 models with the existing Phase 3 reference models:

1. **Single-state repeated:** new Phase 4 Task 1 model.
2. **Extreme-pair shuffled:** new Phase 4 Task 2 model.
3. **Full shuffled:** existing Phase 3 shuffled-trained R(2+1)D model.
4. **Full ordered:** existing Phase 0 / Phase 3 ordered R(2+1)D model.

Use the same eligible validation and test population whenever possible.

### Deliverable C: Main Information Hierarchy

| Training / evaluation condition | Distinct source frames per clip | Correct chronological order available? | Validation MAE | Test MAE | Test RMSE | Test MAE difference vs. Ordered |
|---|---:|---|---:|---:|---:|---:|
| Single-state repeated | 1 | No | | | | |
| Extreme-pair shuffled | 2 | No | | | | |
| Full shuffled | 32 | No | | | | |
| Full ordered | 32 | Yes | | | | 0 |

For conditions with three evaluation seeds, report the **mean metric across seeds** in this table and provide the seed range in the text.

Report a **paired 95% bootstrap confidence interval** for each test MAE difference relative to the Ordered model, resampling by video. For conditions with multiple evaluation seeds, calculate the comparison using all fixed seeds consistently, as in Phase 3.

These confidence intervals describe test-population uncertainty. They do not measure training-run variability.

### Required Figure

Create **one figure** showing test MAE for the four conditions in this order:

**Single-state → Extreme-pair → Full shuffled → Full ordered**

The purpose of the figure is to show how EF accuracy changes as additional cardiac-state and temporal information becomes available.

Do not add additional figures unless needed to diagnose an implementation error.

---

# Interpretation

Use the following questions to interpret the results.

### 1. How much information is available from static appearance alone?

Compare **Single-state repeated** with the other three models.

If the static model performs much worse, this supports a meaningful contribution from information across multiple cardiac states.

If it approaches the multi-state models, then a large fraction of EF information may already be encoded in static cardiac appearance.

### 2. Are two extreme ventricular states sufficient?

Compare **Extreme-pair shuffled** with **Full shuffled**.

Both models lack correct physiological ordering.

The Extreme-pair model receives only two selected ventricular states, while the Full-shuffled model receives the complete set of 32 source frames.

If their performance is similar, two strongly different ventricular states may contain most of the useful multi-frame information.

If Full shuffled clearly outperforms Extreme-pair, broader cardiac-state diversity provides useful information beyond the two extrema.

### 3. How much does correct chronological order add?

Compare **Full shuffled** with **Full ordered**.

This comparison was already established in Phase 3 and should not be rerun unless an implementation inconsistency is found.

A small difference supports the Phase 3 observation that correct chronological order contributes less than the availability of multiple cardiac states.

### Important Interpretation Limit

The four conditions form an **information hierarchy**, not four perfectly isolated causal interventions.

In particular, the Extreme-pair condition uses segmentation-derived selection of two informative frames, while the Single-state condition samples a frame without such selection.

Therefore, do not interpret the difference between these two models as a pure numerical estimate of the value of "state contrast."

The main question is whether progressively richer cardiac-state information is necessary to reach the performance of the full video model.

---

# Phase 4 Completion

Submit **one concise Markdown report** containing the three required tables, the single required figure, and short answers to these questions:

1. How accurately can EF be predicted when the model has **no within-clip temporal information**?
2. Are the **maximum-area and minimum-area frames alone** sufficient to approach the Full-shuffled model?
3. Does observing **many different cardiac states** improve EF prediction beyond the extreme-area pair?
4. Does correct chronological order provide substantial additional information beyond the Full-shuffled condition?
5. Overall, which explanation is best supported by the results: **static appearance, extreme-state comparison, broader cardiac-state diversity, or correct temporal dynamics**?

Use validation results to finalize the procedure, then run test once with the fixed setup.

**Stop after these two new training conditions are completed.**

Do not add:

- additional frame-count experiments such as 4 / 8 / 16 distinct frames,
- retraining of ED-enriched or ES-enriched Phase 3 conditions,
- Reverse experiments,
- new architectures or backbones,
- external datasets,
- attention or temporal modules,
- large subgroup analyses,
- hyperparameter searches,
- additional training seeds in this phase.

If two conditions differ only slightly, report the result as uncertain rather than automatically launching more experiments. We will decide whether replication or additional mechanistic experiments are necessary only after reviewing the complete Phase 4 information hierarchy.

## References

- Ouyang et al., *Video-based AI for beat-to-beat assessment of cardiac function*. Nature, 2020.
- Official EchoNet-Dynamic code: https://github.com/echonet/dynamic
- *Snapshot AI*, The Lancet Digital Health, 2025, PMID: 40148009.
