# EchoNet-Dynamic Project

## Phase 3: Cardiac Phase Coverage vs. Temporal Order in EF Regression

**Phase 3 Goal:** Investigate the roles of cardiac phase coverage and temporal order in video-based EF regression using controlled experiments.

Continue from the completed Phase 0–2 work using the **official EchoNet-Dynamic splits**. Use the Phase 0 R(2+1)D-18 EF model and the saved frame-level LV segmentation results. **EF remains a continuous regression task.** Do not develop a new architecture or revisit beat weighting and failure detection.

## Research Question

**Does the EF model rely primarily on the range of cardiac states visible in a clip, or does correct temporal ordering provide additional useful information?**

We will test two different things:

- **Temporal order:** show the model exactly the same frames in a different order.
- **Phase coverage:** keep the input size and number of distinct frames the same, but restrict which LV contraction states are visible.

The experiments are controlled comparisons, not attempts to improve MAE immediately. A negative or mixed result is acceptable.

---

# Task 1. Test Temporal Order Using the Frozen EF Model

For each eligible **validation** video, choose **three fixed clips** at evenly spaced start positions (beginning, middle, and end). Use the original Phase 0 input format: **32 frames, sampling period 2**. Use these exact clips for every Phase 3 comparison. Do not select clips using ground-truth EF or prediction error.

With the **frozen Phase 0 EF model**, evaluate:

1. **Original:** the 32 frames in their original chronological order.
2. **Reverse:** the same 32 frames in reverse order.
3. **Shuffle:** the same 32 frames in a random order. Repeat with **three fixed random seeds**; do not choose the best shuffle.

For each condition, average the three clip predictions to obtain **one EF prediction per video**. For Shuffle, evaluate each permutation seed **separately**, then report the mean and range of the metrics; **do not average predictions across the three shuffle seeds**. Compare all conditions on the same eligible videos. Keep all image preprocessing unchanged.

**Coding-agent checks:** Confirm that original, reverse, and shuffle contain the **same 32 source frames** in every clip; only their order can change. Verify the Original prediction against direct inference from the Phase 0 checkpoint. The three-clip Original baseline is **not** the same as the Phase 0 average over all clips, so do not compare their MAEs as if they used identical predictions.

### Deliverable A: Evaluation Population

| Split | Videos with valid original EF | Videos with 3 usable clips and LV area data | Excluded videos | Original 3-clip MAE |
|---|---:|---:|---:|---:|
| Validation | | | | |
| Test | | | | |

### Deliverable B: Temporal Order Results

| Split | Input condition | Videos | EF MAE (points) | MAE difference vs. Original | Median absolute prediction change vs. Original |
|---|---|---:|---:|---:|---:|
| Validation | Original | | | 0 | 0 |
| Validation | Reverse | | | | |
| Validation | Shuffle (mean across 3 seeds) | | | | |
| Test | Original | | | 0 | 0 |
| Test | Reverse | | | | |
| Test | Shuffle (mean across 3 seeds) | | | | |

Report a **paired 95% bootstrap confidence interval** for each MAE difference, resampling by video (for Shuffle, report the mean difference across seeds). Include **one plot** showing the distribution of per-video EF prediction changes for Reverse and Shuffle.

**Interpretation:** Reversing or shuffling frames creates inputs different from normal training clips. A frozen model becoming less accurate does **not by itself** prove that correct temporal order is necessary. Task 3 addresses this concern.

---

# Task 2. Test Cardiac Phase Coverage with Matched Frame Counts

Use the **same original clips** from Task 1 and the frozen EF model. For each 32-frame clip, create three inputs using **16 distinct source frames**, with **each selected frame repeated twice consecutively** to restore a 32-frame input:

1. **Wide coverage (control):** select every other frame from the original 32-frame clip (16 frames spanning the clip).
2. **ED-enriched:** select the 16 frames with the **largest predicted LV areas** in that clip.
3. **ES-enriched:** select the 16 frames with the **smallest predicted LV areas** in that clip.

For all three conditions, put the 16 selected frames back into **chronological order before repeating them**. Use only the frozen segmentation-derived LV area values; do not use ground-truth EF or manually labeled ED/ES frames for selection.

This experiment compares broad versus restricted **LV-area coverage** under the same 16-distinct-frame / 16-repeat setup. “ED-enriched” and “ES-enriched” describe the area-based selection; they are **not clinician-verified cardiac phase labels**.

For each input, calculate its **LV-area range ratio**:

`(maximum selected LV area - minimum selected LV area) / (maximum LV area - minimum LV area in the original 32 frames)`

Check that ED-enriched and ES-enriched inputs actually reduce this ratio compared with Wide coverage. If the original LV-area range is invalid or zero, exclude that video from **all matched comparisons** and report the count. Do not exclude videos based on EF error.

### Deliverable A: Cardiac Phase Coverage Results

| Split | Input condition | Videos | Mean LV-area range ratio | EF MAE (points) | MAE difference vs. Wide coverage |
|---|---|---:|---:|---:|---:|
| Validation | Wide coverage (16 × 2) | | | | 0 |
| Validation | ED-enriched (16 × 2) | | | | |
| Validation | ES-enriched (16 × 2) | | | | |
| Test | Wide coverage (16 × 2) | | | | 0 |
| Test | ED-enriched (16 × 2) | | | | |
| Test | ES-enriched (16 × 2) | | | | |

Report **paired 95% bootstrap confidence intervals** for the ED-enriched and ES-enriched MAE differences relative to Wide coverage. Include **one example figure** showing the selected source-frame positions on an LV-area curve for the three conditions.

**Important:** All three conditions repeat frames, so **Wide coverage is the main comparison**, not the untouched Original in Task 1. Phase selection also changes the spacing between source frames; do not claim that any observed difference is caused *only* by cardiac phase coverage.

---

# Task 3. Check Whether Frame-Shuffling Effects Come Only from Unfamiliar Inputs

Task 1 tests a model trained on chronological videos. To distinguish sensitivity to unfamiliar shuffled inputs from the value of temporal order during learning, perform **one matched training comparison**:

1. **Ordered training:** use the existing Phase 0 R(2+1)D-18 training procedure and checkpoint as the reference.
2. **Shuffled training:** train the **same R(2+1)D-18 architecture**, with the same original 32-frame clips and video EF labels, but **randomly shuffle the 32 frames within each training clip**. Apply fresh random permutations during training. At evaluation, use fixed permutations.

Use the **official training split** to train, validation to select the checkpoint, and test only for final evaluation. Match the Phase 0 initialization, training schedule, and other settings as closely as possible. If the original Phase 0 training setup cannot be matched, rerun an Ordered reference under the same setup rather than comparing incompatible training runs. **Only this one alternative training strategy is needed.**

Evaluate the Ordered model on chronological clips and the Shuffled-trained model on shuffled clips, using the **same three video clips selected in Task 1**. Report test results for three fixed evaluation-shuffle seeds (mean and range). Do not tune a method based on test results.

### Deliverable: Matched Training Comparison

| Model / training input | Validation MAE (points) | Test MAE (points) | Test RMSE (points) | Difference in test MAE vs. Ordered |
|---|---:|---:|---:|---:|
| Ordered R(2+1)D / chronological frames | | | | 0 |
| R(2+1)D / shuffled frames | | | | |

In a short paragraph, state whether the Shuffled-trained model can approach the Ordered model's EF accuracy **when each is evaluated using the input format it was trained on**. This is the stronger test of whether correct ordering provides additional predictive value. One training comparison is exploratory; do not claim full generalization from a single run.

---

# Phase 3 Completion

Submit **one concise Markdown report** containing the required tables, the two requested figures, and short answers to these questions:

1. When the **same frames** are reversed or shuffled, how much do the frozen model's predictions and MAE change?
2. With the **same number of distinct and repeated frames**, does broader LV-area coverage improve EF prediction compared with ED-enriched or ES-enriched inputs?
3. Can a model **trained on shuffled frames** achieve similar EF accuracy to a model trained on chronological frames?
4. Overall, what do the results support about **cardiac phase coverage and temporal order**? Do not compare the raw MAE changes from two different perturbations as if they measured the same amount of lost information. What remains uncertain?

**Use validation results to finalize the evaluation procedure, then run test once with the fixed setup.** Report subgroup differences (for example, low EF vs. other EF) only if they are clear in the main analysis; do not conduct a large subgroup or hyperparameter search. Do not add external datasets, new backbones, attention modules, or unrelated experiments in this phase.

## References

- Ouyang et al., *Video-based AI for beat-to-beat assessment of cardiac function*. Nature, 2020.
- Official EchoNet-Dynamic code: https://github.com/echonet/dynamic
- *Snapshot AI*, The Lancet Digital Health, 2025, PMID: 40148009.
- *EchoCardMAE*, MICCAI, 2025: https://papers.miccai.org/miccai-2025/paper/2462_paper.pdf
