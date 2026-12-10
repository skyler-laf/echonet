# EchoNet-Dynamic Project — Overall Summary (Phases 0–5)

**Student:** Skyler LaFisca (lafiscas@kean.edu)  
**Date:** November 18, 2026  
**Purpose:** summary of all results collected for the planned IEEE EMBC 2027 manuscript, for the Thursday meeting.

---

## Bottom line

**What information does a video model actually need to predict ejection fraction (EF) from an echocardiogram?**

1. **One static frame is not enough.** A model that sees a single frame has 63% higher error than the full-video model (test MAE 6.73 vs. 4.14 EF points).
2. **Two contrasting cardiac states recover most of the gap.** A model shown only the largest- and smallest-LV-area frames, in no physiological order, reaches test MAE 4.71. That closes 78% of the gap between one frame and the full ordered video.
3. **The benefit comes from the contrast, not from choosing a good frame.** Choosing the max-area or min-area frame on its own does not come close to the pair (test MAE 7.54 and 6.26 vs. 4.71). The min-area frame helps a little over a random frame; the max-area frame is worse than random.
4. **More states and correct order each add a little more.** All 32 frames without order: 4.37. All 32 frames in order: 4.14. These two steps together account for the last 22% of the gap.

In short: under this setup, the model's EF information comes mainly from **comparing contrasting ventricular states**. Broader state coverage and correct temporal order give smaller, measurable gains on top of that.

---

## How we got here

| Phase | Question | Result | What it meant for the project |
|---|---|---|---|
| **0** | Can we reproduce EchoNet-Dynamic? | Reproduced the EchoNet-Dynamic pipeline on the official split: R(2+1)D-18 EF model (test MAE 4.14, all clips) and DeepLabV3-ResNet50 LV segmentation. | Working baseline; frozen models used in every later phase. |
| **1** | Are some detected beats less reliable, and does reweighting them help? | Beat detection succeeds in >99.8% of videos. Reliability signals correlate only weakly with error (\|ρ\| ≤ 0.19). No aggregation method beats the plain mean (all within 0.05 EF points). | Negative result: beats in a hard video share the same bias, so reweighting cannot fix it. |
| **2** | Can internal consistency signals flag videos with large errors? | Best detector AUROC 0.62 vs. 0.60 for predicted-EF alone; paired CI includes zero. Failures concentrate in reduced-EF videos (mostly overestimates). | Negative result: led us to change direction from reliability to **what information the model uses**. |
| **3** | Does the model rely on cardiac phase coverage or on temporal order? | Restricting visible LV states hurts badly (+5 to +13 MAE). Reordering frames hurts a frozen model, but a model **trained** on shuffled frames nearly matches the ordered one (+0.23 MAE). | Coverage of cardiac states matters much more than order. |
| **4** | How much does each level of information contribute? | Single frame 6.73 → extreme pair 4.71 → full shuffled 4.37 → full ordered 4.14 (test MAE). | Most of the gain arrives with just two contrasting states. |
| **5** | Is the pair's advantage just from choosing informative frames? | Max-area single 7.54, min-area single 6.26, both clearly worse than the pair (4.71). | No: the contrast between two states adds information beyond frame selection. |

---

## Common setup (Phases 3–5)

- **Data:** EchoNet-Dynamic, official split. Evaluation population: 1,279 validation and 1,266 test videos (excluded: 9 validation and 11 test videos, too short for a full clip or missing a Phase 0 prediction; never excluded on EF or error).
- **Clips:** three fixed 32-frame / period-2 clips per video (beginning, middle, end). Video prediction = mean of the three clip predictions.
- **Model:** R(2+1)D-18, Kinetics-400 initialization, the same training recipe for every trained condition (45 epochs, SGD, lr 1e-4, batch 4, seed 0, best checkpoint by validation loss).
- **Frame selection:** max-/min-area frames come from the frozen DeepLabV3 LV segmentation (first occurrence on ties). They are not clinician-verified ED/ES frames.
- **Seeds:** conditions with random frame choice or random order are evaluated with three fixed seeds and reported as the mean; no seed was selected.
- **Statistics:** paired percentile bootstrap over videos (10,000 resamples), 95% CI on the difference in MAE. Validation was used to check each procedure; test was evaluated once.

---

## Main result: the information hierarchy

{{FIGURE}}

*Figure 1. Test EF MAE for all six input conditions on the same 1,266 test videos and clips. The dashed line marks the full ordered model. Single-frame conditions use one model (trained on random single frames); the other conditions each use their own trained model.*

| Condition | Distinct frames per clip | What the model sees | Correct order? | Val MAE | Test MAE | Test RMSE |
|---|---:|---|---|---:|---:|---:|
| Random single frame | 1 | One random state | — | 6.60 | 6.73 | 9.08 |
| Max-area single frame | 1 | Largest predicted LV area | — | 7.37 | 7.54 | 9.95 |
| Min-area single frame | 1 | Smallest predicted LV area | — | 6.14 | 6.26 | 8.81 |
| Extreme-area pair | 2 | Largest + smallest LV area | No | 4.52 | 4.71 | 6.39 |
| Full clip, shuffled | 32 | All states | No | 4.40 | 4.37 | 5.86 |
| Full clip, ordered | 32 | All states | Yes | 4.11 | 4.14 | 5.54 |

### Key paired comparisons (test, n = 1,266)

Difference = MAE of first condition − MAE of second (positive: first condition has higher error).

| Comparison | What it tests | Difference | 95% CI |
|---|---|---:|---:|
| Random single − Ordered | Is one frame enough? | +2.59 | [2.29, 2.89] |
| Random single − Pair | Value of two contrasting states | +2.02 | [1.75, 2.30] |
| Max-area single − Pair | Does the max-area frame alone explain the pair? | +2.84 | [2.50, 3.17] |
| Min-area single − Pair | Does the min-area frame alone explain the pair? | +1.55 | [1.30, 1.82] |
| Random single − Max-area single | Does choosing the max-area frame help? | −0.82 | [−0.99, −0.64] |
| Random single − Min-area single | Does choosing the min-area frame help? | +0.47 | [0.28, 0.66] |
| Pair − Full shuffled | Value of seeing more states | +0.34 | [0.17, 0.51] |
| Full shuffled − Ordered | Value of correct order | +0.23 | [0.06, 0.40] |

---

## Key findings

1. **Static appearance carries some EF information, but not enough.** A single repeated frame gives test MAE 6.73, clearly worse than the full video (+2.59 [2.29, 2.89]).
2. **Two contrasting states recover most of the full-video performance.** The extreme-area pair cuts error by 2.02 points and closes 78% of the single-frame → ordered gap, even though its two frames are presented in random order.
3. **Choosing one informative frame is not the explanation.** Showing the single-frame model only the min-area frame improves on a random frame by 0.47 points (23% of the random → pair gap); the max-area frame is 0.82 points *worse* than random. Both remain far behind the pair (+1.55 and +2.84).
4. **More cardiac states help a little more.** All 32 frames without order beat the pair by 0.34 points (13% of the gap).
5. **Correct temporal order adds a small but measurable benefit.** Ordered beats shuffled by 0.23 points (9% of the gap). Order is not irrelevant, but it matters much less than having contrasting states.
6. **A frozen model's sensitivity to frame order is mostly a format effect.** The ordered model degrades sharply on shuffled frames (Phase 3: +10.7 MAE), but a model trained on shuffled frames nearly matches it, so that sensitivity reflects unfamiliar input rather than a need for order.

---

## Overall conclusion

For EF regression with R(2+1)D-18 on EchoNet-Dynamic, most of the useful information in the video is the **contrast between different ventricular states**, which is roughly what a clinician does when comparing end-diastole and end-systole. One frame is not enough, and choosing the "right" single frame does not substitute for seeing two contrasting states. Seeing more states and seeing them in the correct order each add a smaller, measurable improvement.

Proposed EMBC framing: **contrasting cardiac-state information** explains most of what video models use for EF prediction; temporal order is a secondary contributor.

---

## Limitations to state in the paper

1. **Single training run per condition.** The confidence intervals cover test-set sampling only, not training-run variability. Small differences among the best conditions (pair, shuffled, ordered) should be described cautiously.
2. **The Phase 5 single-frame controls are diagnostic, not matched.** The max-/min-area frames were scored by a model trained on *random* single frames. A model trained on max- or min-area frames might do better, so Phase 5 does not isolate the causal effect of state contrast perfectly.
3. **Frame selection uses predicted, not clinician-labeled, states.** Max-/min-area frames come from the frozen segmentation model.
4. **The levels are a hierarchy, not a causal decomposition.** The percentages describe how the error gap closes across these specific conditions; they are not "X% of EF information comes from Y."
5. **One dataset and one backbone** (EchoNet-Dynamic, R(2+1)D-18).

---

## Points to discuss on Thursday

1. **Phase 5 outcome label.** The Phase 5 report classifies the result as **Outcome A** (pair clearly better than both selected single frames). Under the rule fixed in advance, the min-area frame's 23% recovery of the random → pair gap fell just below the 25% threshold for **Outcome C** ("both selection and contrast contribute"). The main conclusion is the same either way; the question is how strongly to word it.
2. **Max vs. min asymmetry.** The min-area frame helps and the max-area frame hurts. This is reported descriptively; per the Phase 5 stop rule, no further analysis was done.
3. **Are we ready to start writing?** All pre-specified analyses for Phases 3–5 are complete.

---

## Files

| Phase | Report |
|---|---|
| 1 | `phase1/EchoNet_Phase1_Report.md` |
| 2 | `phase2/EchoNet_Phase2_Report.md` |
| 3 | `phase3/Echonet_Phase3_Report.md` |
| 4 | `phase4/Echonet_Phase4_Report.md` |
| 5 | `phase 5/Echonet_Phase5_Report.md` |
| Summary | `summary/EchoNet_EMBC_Story_Summary.md` (this file; rebuilt by `summary/build_summary.py`) |
