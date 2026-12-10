# EchoNet-Dynamic Project

## Phase 2: Video-Level EF Reliability and Failure Detection

**Phase 2 Goal:** Determine whether internal EF prediction consistency and LV motion features can identify videos with large EF prediction errors.

Continue from Phase 1 using the original EchoNet-Dynamic dataset and official splits. **Keep the segmentation and EF regression models frozen. Do not retrain either backbone or change the EF predictions.** This phase predicts *whether an EF estimate may be unreliable*, not a corrected EF value.

## Research Question

Phase 1 found that beat-EF disagreement is weakly associated with video-level EF error, but beat weighting did not meaningfully improve EF accuracy.

**Can multiple video-level signals detect large EF prediction errors better than simple baselines, especially the predicted EF value alone?**

Use the **original Phase 0 all-clip video-level EF prediction** as the fixed EF estimate throughout Phase 2. Do not mix it with Phase 1 beat-mean EF when defining errors.

---

# Task 1. Prepare Video-Level Reliability Features and Error Labels

Reuse the saved Phase 1 outputs where possible. For every validation and test video with a valid original EF prediction, collect:

1. **Predicted EF:** original all-clip final EF estimate.
2. **All-clip EF disagreement:** standard deviation of the EF predictions across *all* available temporal clips.
3. **Beat-EF disagreement:** standard deviation of the Phase 1 beat-aligned EF predictions.
4. **Mean LV area change:** the Phase 1 segmentation-derived feature.
5. **Number of detected beats** and **number of available clips**.

Define the video-level absolute error as `abs(original predicted EF - ground-truth EF)`. Create two binary failure labels:

- **Error > 5 EF points** (primary task).
- **Error > 10 EF points** (secondary, more severe failures).

**Important implementation details for the coding agent:**

- Check that every feature is calculated only from information available at inference time. Ground-truth EF is used **only to create failure labels and evaluate results**.
- Confirm that “all-clip disagreement” uses the same clip predictions that contribute to the original video-level EF. Do not treat overlapping clips as independent patient samples.
- A video with only one beat or clip has undefined corresponding disagreement. Retain it using a missing-value indicator plus median imputation learned from the development-training subset; do **not** silently use zero. Report the number of such videos.
- Report videos with missing original EF predictions separately. Use a consistent evaluation population for every compared detector.

### Deliverable A: Dataset and Failure Summary

| Split | Videos with valid EF | Error > 5: n (%) | Error > 10: n (%) | Single/no beat | Single clip |
|---|---:|---:|---:|---:|---:|
| Validation | | | | | |
| Test | | | | | |

### Deliverable B: Feature Association (Validation Only)

| Feature | Spearman ρ vs. absolute EF error | AUROC for error > 5 (single-feature score) |
|---|---:|---:|
| All-clip EF disagreement | | |
| Beat-EF disagreement | | |
| Mean LV area change | | |
| Number of beats | | |

For single-feature AUROC, use the raw feature (and explicitly state score direction); this is exploratory, not a trained detector. Include **one scatter plot** comparing all-clip disagreement and absolute EF error. Briefly discuss whether it adds information beyond Phase 1 beat disagreement.

---

# Task 2. Train and Compare Simple Failure-Detection Models

Use the existing **validation split as development data**. Split validation videos **once** into 70% detector-training and 30% detector-validation using a fixed random seed, stratified by the **error > 5** label. Fit preprocessing and detectors on the 70% portion only. Select settings using the remaining 30%. **Do not use test data to fit models, impute values, choose thresholds, or tune settings.**

Implement **regularized logistic regression** (scikit-learn; standardized features) for the following comparisons:

1. **Predicted-EF-only:** predicted EF, as the essential baseline.
2. **Disagreement-only:** all-clip disagreement and beat disagreement.
3. **LV-motion-only:** mean LV area change.
4. **Combined:** predicted EF + both disagreement features + LV area change + beat/clip counts.

Use median imputation and missingness indicators consistently. Choose regularization from a **small fixed grid** on detector-validation (e.g., `C = {0.1, 1, 10}`). Fit separate classifiers for error > 5 and error > 10; keep the same development split. Do not add a large hyperparameter search or a deep neural network.

Evaluate AUROC and AUPRC. Always report **failure prevalence**, since AUPRC depends on prevalence. When a subgroup has only one class, report AUROC as undefined rather than forcing a number.

### Deliverable A: Detector-Validation Results

**Primary target: error > 5 EF points.**

| Model | AUROC | AUPRC | Selected C |
|---|---:|---:|---:|
| Predicted-EF-only | | | |
| Disagreement-only | | | |
| LV-motion-only | | | |
| Combined | | | |

Select the best **combined-model setting** based on detector-validation AUROC. Compare this fixed combined approach against the other baselines on test; do not select a different model after inspecting test results.

### Deliverable B: Final Test Results

| Model | Error > 5 AUROC | Error > 5 AUPRC | Error > 10 AUROC | Error > 10 AUPRC |
|---|---:|---:|---:|---:|
| Predicted-EF-only | | | | |
| Disagreement-only | | | | |
| LV-motion-only | | | | |
| Combined | | | | |

Include **one ROC plot** and **one precision-recall plot** for the primary error > 5 task, comparing all four models. Add a **paired 95% bootstrap confidence interval** for the test AUROC difference: `Combined − Predicted-EF-only`, resampling by video.

---

# Task 3. Evaluate Whether Reliability Scores Can Flag High-Risk Videos

A useful reliability score should rank videos so that cases judged *most reliable* have lower actual EF error.

Use the **fixed error > 5 combined logistic-regression model** from Task 2. Its predicted failure probability is the risk score. Sort test videos from lowest predicted risk to highest risk and evaluate:

- **100% coverage:** retain all videos.
- **90% coverage:** retain the 90% lowest-risk videos.
- **80% coverage:** retain the 80% lowest-risk videos.
- **70% coverage:** retain the 70% lowest-risk videos.

For comparison, repeat the same analysis using the **predicted-EF-only** detector. Report MAE of the original, unchanged EF predictions among the retained videos. Also report how many failure cases remain.

### Deliverable A: Risk-Coverage Results (Test Set)

| Coverage | Combined: retained-video MAE | EF-only: retained-video MAE | Combined: error > 5 rate | EF-only: error > 5 rate |
|---|---:|---:|---:|---:|
| 100% | | | | |
| 90% | | | | |
| 80% | | | | |
| 70% | | | | |

Include **one risk-coverage plot** (retained-video MAE vs. coverage) for the two detectors. State clearly that this is *selective prediction*: excluded videos are flagged for review, not corrected or counted as successful predictions.

### Deliverable B: EF Subgroup Analysis

Check whether detector performance is consistent across clinically relevant EF ranges, using **ground-truth EF only for evaluation subgrouping**:

| Test subgroup | n | Failure prevalence (> 5) | EF-only AUROC | Combined AUROC |
|---|---:|---:|---:|---:|
| EF < 40% | | | | |
| EF 40–49% | | | | |
| EF ≥ 50% | | | | |

Do not retrain a separate model for each subgroup. If a group is too small or contains only one outcome class, say so rather than overinterpreting its metric.

---

# Phase 2 Completion

Submit **one concise Markdown report** with the requested tables, plots, and short answers:

1. Can all-clip disagreement identify error-prone videos better than beat disagreement?
2. Does the combined detector outperform the **predicted-EF-only** baseline on unseen test videos? Is the AUROC gain supported by the paired confidence interval?
3. Does predicted reliability lead to lower retained-video MAE as coverage decreases, and does it outperform EF-only risk ranking?
4. Are there important differences across EF subgroups?

**Decision after Phase 2:** If combined signals provide a clear, reproducible improvement over EF-only prediction, we can consider a lightweight new reliability method. If they do not, report the negative result and reconsider the research direction. **Do not train new video backbones, change Phase 0 EF predictions, or add external datasets in this phase.**

## References

- Ouyang et al., *Video-based AI for beat-to-beat assessment of cardiac function*. Nature, 2020.
- Official EchoNet-Dynamic repository: https://github.com/echonet/dynamic
