# EchoNet-Dynamic Project

## Final Minimum Experiment Plan for IEEE EMBC 2027

**Student:** Skyler LaFisca  
**Purpose:** Complete only the experiments necessary to make the current EchoNet-Dynamic story sufficiently controlled and robust for an IEEE EMBC full paper.

## Main Research Question

**What information does a video-based EF model actually need: one cardiac state, two contrasting states, broader cardiac-state coverage, or correct chronological order?**

The existing R(2+1)D-18 results already establish the main information hierarchy on the common EchoNet-Dynamic evaluation population:

| Condition | Test MAE | Test RMSE |
|---|---:|---:|
| Random single-state | 6.73 | 9.08 |
| Extreme-area pair | 4.71 | 6.39 |
| Full shuffled | 4.37 | 5.86 |
| Full ordered | 4.14 | 5.54 |

Phase 5 also evaluated selected single frames using the existing random-single model:

| Diagnostic condition | Test MAE | Test RMSE |
|---|---:|---:|
| Maximum-area single-state | 7.54 | 9.95 |
| Minimum-area single-state | 6.26 | 8.81 |

These Phase 5 selected-single results are useful diagnostics, but they are not fully matched controls because the model was trained on randomly selected single frames.

The final EMBC experiments should address two remaining questions:

1. **Can a single informative cardiac state perform much better when the model is trained specifically on that state?**
2. **Is the extreme-area pair useful because it contains specifically contrasting states, or would any two randomly selected frames work similarly?**

We will then check whether the main four-level hierarchy is also observed with a second standard video backbone.

---

# Overall Scope

## Required new training runs: **6 total**

### R(2+1)D-18
1. Matched minimum-area single-state
2. Random-pair

### R3D-18
3. Random single-state
4. Extreme-area pair
5. Full shuffled
6. Full ordered

**Stop after these six new training runs and the analyses specified below.**

Do not add a second dataset, third backbone, additional frame-count sweep, subgroup campaign, phase-bin analysis, attention module, or new method for this EMBC paper.

---

# Common Protocol

Unless explicitly stated otherwise, keep the Phase 3–5 protocol unchanged.

- Dataset: official EchoNet-Dynamic train / validation / test splits.
- Evaluation population:
  - Validation: **1279 videos**
  - Test: **1266 videos**
- Evaluation clips: the same three fixed 32-frame / period-2 clips per video used in Phases 3–5.
- Video prediction: average the three clip predictions.
- EF remains a continuous regression task.
- Use the same preprocessing, normalization, spatial augmentation, and video aggregation as the existing experiments.
- Use the same frozen LV segmentation model and saved frame-level LV-area predictions.
- Maximum/minimum-area frame selection must use the same implementation as Phase 4–5.
- On area ties, use the first occurrence, as before.
- Never use ground-truth EF or prediction error to select frames.
- Use Kinetics-400 pretrained initialization for each newly trained video backbone.
- Select checkpoints using validation loss only.
- Test data must not be used for checkpoint selection, hyperparameter selection, frame-policy selection, or debugging decisions.
- Reuse all valid existing R(2+1)D-18 checkpoints and predictions. Do not retrain existing conditions unless an implementation error is found.

For every new run, record:

- backbone
- condition
- training seed
- pretrained initialization
- optimizer and learning-rate settings
- best checkpoint epoch
- validation loss
- elapsed training time

---

# Task 1. Train a Matched Minimum-Area Single-State Model

**New training runs: 1**  
**Backbone: R(2+1)D-18**

## Why this experiment is needed

Phase 5 showed:

- Maximum-area single-state: validation MAE 7.37
- Minimum-area single-state: validation MAE 6.14

The minimum-area condition was therefore the stronger selected-single diagnostic on **validation**.

To minimize additional experiments, use the minimum-area state as the single matched control. Do not train a matched maximum-area model for this paper.

This choice is fixed before the new training result is known.

## Training input

For every sampled 32-frame / period-2 training clip:

1. Obtain the saved predicted LV area for each of the 32 source frames.
2. Select the frame with the **minimum predicted LV area**.
3. Repeat that frame **32 times**.
4. Feed the resulting 32-position input to the existing R(2+1)D-18 EF regression pipeline.

Use a new sampled source clip on each normal training load exactly as in the existing training pipeline. The minimum-area frame is selected within that sampled source clip.

Use the same R(2+1)D-18 training recipe as the existing Phase 4 trained conditions.

## Evaluation

Use the same three fixed validation/test clips.

For each clip:

1. Select the minimum-area source frame.
2. Repeat it 32 times.
3. Predict EF.

Average the three clip predictions per video.

This evaluation is deterministic. No evaluation seed is required.

## Required comparison

Compare:

**Matched minimum-area single-state vs. existing Extreme-area pair**

Report:

- Validation MAE and RMSE
- Test MAE and RMSE
- Test MAE difference:
  - `Matched min-single − Extreme pair`
- Paired 95% bootstrap CI

## Interpretation

If matched min-single remains clearly worse than the Extreme-area pair:

> A single informative ventricular state does not reproduce the performance obtained when both extreme ventricular states are available.

If matched min-single approaches the pair:

> Narrow the paper claim. State-aware single-frame training explains more of the pair advantage than the Phase 5 diagnostic initially suggested.

Do not add another selected-single model to rescue either interpretation.

---

# Task 2. Train a Matched Random-Pair Control

**New training runs: 1**  
**Backbone: R(2+1)D-18**

## Why this experiment is needed

The current Extreme-area pair contains two source frames selected specifically because they have the maximum and minimum predicted LV areas.

We need to determine whether its performance is mainly due to:

- simply having two different frames, or
- specifically selecting two strongly different ventricular states.

## Training input

For every sampled 32-frame / period-2 training clip:

1. Uniformly sample **two distinct source-frame indices** from the 32 source frames, without replacement.
2. Repeat the first selected frame 16 times.
3. Repeat the second selected frame 16 times.
4. Combine the 32 positions.
5. Randomly permute all 32 positions.
6. Resample both source frames and the permutation whenever the training clip is loaded.

Do not use LV area when selecting the random pair.

Use the same training recipe as the existing R(2+1)D-18 Extreme-area pair.

## Evaluation

Use the same three fixed validation/test clips.

Use **three fixed evaluation seeds**.

For each seed and clip:

1. Select two distinct source frames using the fixed seed.
2. Repeat each frame 16 times.
3. Apply a fixed random permutation to the 32 positions.
4. Predict EF.

For each evaluation seed, average the three clip predictions per video.

Report each seed separately, then report the mean and range of MAE/RMSE across the three seeds.

Do not choose the best seed.

## Required comparison

Compare:

**Random pair vs. existing Extreme-area pair**

Report:

- Validation MAE and RMSE
- Test MAE and RMSE
- Seed range
- Test MAE difference:
  - `Random pair − Extreme pair`
- Paired 95% bootstrap CI

For the paired comparison, first average each video's absolute error across the three fixed evaluation seeds for each randomized condition.

## Interpretation

If Extreme-area pair clearly outperforms Random pair:

> Segmentation-informed selection of strongly different ventricular states provides useful information beyond merely increasing the input from one frame to two frames.

If Random pair approaches Extreme-area pair:

> Access to more than one cardiac state may be the main factor, while selecting the specific LV-area extrema contributes relatively little.

Either result is acceptable. Do not add additional pair-selection strategies.

---

# Task 3. Replicate the Main Information Hierarchy with R3D-18

**New training runs: 4**

Use **R3D-18** as the second video backbone.

The purpose is not to develop a new method or optimize R3D-18. The purpose is to check whether the main qualitative information hierarchy observed with R(2+1)D-18 is also present in a second standard video CNN.

## Important design rule

Replicate the **same four core input conditions** used in the original hierarchy.

Do not use the new matched minimum-area single-state model as the R3D single-state condition.

The four R3D-18 conditions must be:

1. Random single-state
2. Extreme-area pair
3. Full shuffled
4. Full ordered

This makes the R3D-18 hierarchy directly comparable with the existing R(2+1)D-18 hierarchy.

---

## R3D Condition A. Random Single-State

For each training clip:

1. Randomly select one source frame from the 32 sampled frames.
2. Repeat it 32 times.
3. Select a new source frame whenever the training clip is loaded.

Evaluation:

- same three fixed clips
- three fixed frame-selection seeds
- one source frame repeated 32 times

This should match the original Phase 4 Random single-state protocol.

---

## R3D Condition B. Extreme-Area Pair

For each training clip:

1. Select the maximum predicted LV-area frame.
2. Select the minimum predicted LV-area frame.
3. Repeat each 16 times.
4. Randomly permute the 32 positions.
5. Apply a fresh permutation whenever the clip is loaded.

Evaluation:

- same three fixed clips
- same maximum/minimum-area selection rule
- three fixed permutation seeds

This should match the original Phase 4 Extreme-area pair protocol.

---

## R3D Condition C. Full Shuffled

Use all 32 source frames.

Randomly permute the 32 frames within every training clip.

Use a fresh permutation whenever the clip is loaded.

Evaluation:

- same three fixed clips
- three fixed permutation seeds

This should match the Phase 3 shuffled-training condition.

---

## R3D Condition D. Full Ordered

Use the original chronological 32-frame input.

This is the R3D-18 reference condition.

Evaluation uses the same three fixed chronological clips.

---

# R3D-18 Training Procedure

Use the official EchoNet-Dynamic R3D-18 implementation or the corresponding torchvision R3D-18 backbone with Kinetics-400 pretrained weights.

Use one fixed training recipe for **all four R3D conditions**.

Prefer the existing EchoNet-Dynamic training settings already used in this project when they are directly compatible with R3D-18. Do not tune a different learning rate, epoch count, or optimizer for different input conditions.

Use the R3D Full ordered run as an implementation sanity check.

If the ordered R3D model trains normally but has somewhat different absolute MAE from R(2+1)D-18, proceed. Absolute accuracy does not need to match R(2+1)D-18.

If the ordered R3D model clearly fails to learn because of an implementation problem, debug the implementation before running the other three conditions. Do not launch a broad hyperparameter search.

Once the R3D protocol is fixed using training/validation behavior, keep it unchanged for all four conditions and evaluate test once.

---

# Task 4. Build the Final Two-Backbone Information Table

Create a table with the four directly matched hierarchy conditions for both backbones.

| Backbone | Condition | Distinct source frames | Physiological order available? | Validation MAE | Test MAE | Test RMSE |
|---|---|---:|---|---:|---:|---:|
| R(2+1)D-18 | Random single-state | 1 | No | 6.60 | 6.73 | 9.08 |
| R(2+1)D-18 | Extreme-area pair | 2 | No | 4.52 | 4.71 | 6.39 |
| R(2+1)D-18 | Full shuffled | 32 | No | 4.40 | 4.37 | 5.86 |
| R(2+1)D-18 | Full ordered | 32 | Yes | 4.11 | 4.14 | 5.54 |
| R3D-18 | Random single-state | 1 | No | | | |
| R3D-18 | Extreme-area pair | 2 | No | | | |
| R3D-18 | Full shuffled | 32 | No | | | |
| R3D-18 | Full ordered | 32 | Yes | | | |

Do not compare the absolute MAE of R3D-18 against R(2+1)D-18 as evidence about information content.

Interpret the **within-backbone pattern**.

---

# Required Statistical Analysis

## Metrics

- Primary: **MAE**
- Secondary: **RMSE**

## Confidence intervals

Use the existing paired percentile bootstrap procedure:

- 10,000 video-level resamples
- common test population
- paired resampling
- 95% confidence intervals

For randomized evaluation conditions, average each video's **absolute error** across its three fixed evaluation seeds before calculating the paired MAE difference.

Do not average model predictions across evaluation seeds.

## Primary comparisons

### R(2+1)D-18 targeted controls

1. `Matched min-single − Extreme pair`
2. `Random pair − Extreme pair`

### Main hierarchy, reported separately within each backbone

3. `Random single − Extreme pair`
4. `Extreme pair − Full shuffled`
5. `Full shuffled − Full ordered`

Report comparisons 3–5 for R(2+1)D-18 using the existing results and for R3D-18 using the new results.

## Statistical tests

Do **not** add:

- t-tests
- Wilcoxon tests
- ANOVA
- separate p-value tables
- multiple-comparison significance procedures

Effect sizes and paired 95% bootstrap confidence intervals are sufficient.

State clearly:

> Confidence intervals describe uncertainty over the evaluated test videos conditional on the trained checkpoints. They do not measure training-run variability.

The three evaluation seeds are not independent training runs.

---

# Required Final Report

After all six training runs are complete, prepare one final Markdown report containing the following.

## 1. Run Registry

| Backbone | Condition | Training seed | Initialization | Best epoch | Validation loss | Training time |
|---|---|---:|---|---:|---:|---:|

Include all six new runs.

## 2. Existing Phase 5 Diagnostic Results

Keep these clearly labeled as **diagnostic evaluation using the random-single-trained model**:

- Maximum-area single-state
- Minimum-area single-state

Do not replace these with the new matched minimum-area result.

## 3. New Matched R(2+1)D-18 Controls

Report:

- Matched minimum-area single-state
- Random pair
- Existing Extreme-area pair

Include the required paired comparisons and CIs.

## 4. Two-Backbone Hierarchy

Report the complete 8-row table from Task 4.

## 5. Main Findings

Answer these four questions directly:

1. When training and evaluation are matched, can one informative ventricular state approach the Extreme-area pair?
2. At the same two-frame budget, does the Extreme-area pair outperform a random pair?
3. Does the hierarchy `Random single → Extreme pair → Full shuffled → Full ordered` show the same qualitative pattern with R3D-18?
4. Overall, how much evidence supports the claim that access to contrasting cardiac states matters more than exact chronological ordering for EF regression?

## 6. Final Conclusion for the Paper

Write one short paragraph stating the strongest conclusion supported by the complete results.

Do not force the original hypothesis if the new controls disagree with it.

---

# Interpretation Rules

## If matched minimum-area single remains clearly worse than Extreme pair

The paper may state:

> Access to both extreme ventricular states provides predictive information beyond a single informatively selected state under the tested R(2+1)D-18 setup.

Do not say that state contrast has been perfectly isolated as a causal mechanism.

## If matched minimum-area single approaches Extreme pair

The paper should state:

> State-aware single-frame training explains a substantial part of the apparent pair advantage.

Reduce the emphasis on cross-state information.

## If Extreme pair outperforms Random pair

The paper may state:

> At the same two-frame input budget, selecting strongly different LV-area states improves EF prediction relative to random frame selection.

## If Random pair approaches Extreme pair

The paper should state:

> Access to two distinct states may matter more than specifically selecting LV-area extrema.

## If R3D-18 reproduces the main hierarchy

The paper may state:

> The qualitative pattern was observed in two tested video CNN architectures.

Do not claim architecture independence or universal generalization.

## If R3D-18 does not reproduce the hierarchy

Report the architecture dependence directly.

Do not add another backbone to obtain the preferred result.

---

# Claims to Avoid

Do not write:

- “One image cannot predict EF.”
- “Two frames are sufficient for EF.”
- “78% of EF information comes from two states.”
- “The model explicitly calculates ED–ES contrast.”
- “Temporal order is irrelevant.”
- “The result is architecture-independent.”
- “This method reduces end-to-end computation to two images.”
- “Maximum/minimum-area frames are clinician-verified ED/ES.”

More appropriate wording is:

> Under matched training and evaluation, the tested models obtain most of their multi-frame performance from access to multiple informative cardiac states, while correct chronological ordering provides a smaller incremental benefit.

Adjust this sentence if the new controls do not support it.

---

# What Is Not Required for This EMBC Paper

Do **not** add:

- a second dataset
- EchoNet-Pediatric transfer
- CAMUS experiments
- a third video backbone
- 4 / 8 / 16-frame sweeps
- additional ED/ES phase bins
- subgroup analysis by EF
- new attention or temporal modules
- calibration experiments
- new segmentation models
- large hyperparameter searches
- full multi-seed training sweeps
- additional statistical hypothesis tests

A second dataset would introduce additional changes in population, acquisition domain, EF definition, and potentially segmentation behavior. It is not necessary for this focused EMBC mechanism study.

---

# Stop Rule

**Stop after the six required new training runs and the specified analyses are complete.**

Do not add experiments because a result is unexpected or because it weakens the original hypothesis.

The purpose of the final experiments is to determine the correct paper conclusion, not to guarantee a preferred conclusion.

After completing the final report, move directly to the IEEE EMBC manuscript.

---

# Expected EMBC Paper Structure

The final paper should focus only on the mechanism story from Phases 3–5 plus the final controls.

Do not include the earlier reliability/beat-weighting phases except as internal project history.

Suggested paper structure:

1. **Introduction**
   - Video models are widely used for EF regression.
   - It remains unclear which aspects of video information are necessary.
   - Study question: cardiac-state availability vs. chronological ordering.

2. **Methods**
   - EchoNet-Dynamic and common evaluation protocol.
   - Controlled input conditions.
   - R(2+1)D-18 targeted controls.
   - R3D-18 replication.
   - Paired bootstrap analysis.

3. **Results**
   - Frozen-order sensitivity vs. matched shuffled training.
   - Main R(2+1)D-18 information hierarchy.
   - Matched single and random-pair controls.
   - R3D-18 replication.

4. **Discussion / Conclusion**
   - What the results support.
   - What they do not establish.
   - Limitations: one dataset, two related video CNNs, predicted LV-area states, single training run per condition.

This scope is intentionally limited so the work remains a focused, preliminary, and complete EMBC study.
