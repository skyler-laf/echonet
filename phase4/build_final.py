"""Build phase4/Echonet_Phase4_Report.md: the Phase 4 instructions with every table, the figure and the
answers filled in from phase4/output/results.json. Narrative wording that depends on the outcome is chosen
by the fixed rules below (based on paired 95% bootstrap CIs), not tuned to the result.
The figure is embedded as a base64 PNG so the single .md file is self-contained (as in Phases 2-3).

Usage: python phase4/build_final.py
"""
import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
R = json.load(open(os.path.join(OUT, "results.json")))
V, T = R["val"], R["test"]
TR, ZR = R["training"], R["zero_range_resampling"]
P3 = json.load(open(os.path.join(HERE, "..", "phase3", "output", "results.json")))


def f2(x):
    return "{:.2f}".format(x)


def sg(x):
    return "{:+.2f}".format(x)


def ci(c):
    return "[{:.2f}, {:.2f}]".format(*c)


def rng(r):
    return "{}–{}".format(f2(r[0]), f2(r[1]))


def img(name, alt):
    with open(os.path.join(OUT, name), "rb") as fh:
        return "![{}](data:image/png;base64,{})".format(alt, base64.b64encode(fh.read()).decode())


def M(s, m):
    return s["models"][m]


def D(s, a, b):
    return s["diffs"]["{}_vs_{}".format(a, b)]


def dtxt(d):
    return "{} (95% CI {})".format(sg(d["diff"]), ci(d["ci"]))


def verdict(d):
    """'worse' / 'better' / 'similar' for model a vs b from the paired CI of (MAE_a - MAE_b)."""
    lo, hi = d["ci"]
    return "worse" if lo > 0 else ("better" if hi < 0 else "similar")


def seed_row(split_name, s, m, label):
    x = M(s, m)
    return "| {} | {} | {} | {} | {} | MAE {}; RMSE {} |".format(
        split_name, label, s["n"], f2(x["mae"]), f2(x["rmse"]), rng(x["mae_range"]), rng(x["rmse_range"]))


def hierarchy_rows():
    rows = []
    spec = [("Single", "Single-state repeated", 1, "No"), ("Pair", "Extreme-pair shuffled", 2, "No"),
            ("Shuffled", "Full shuffled", 32, "No"), ("Ordered", "Full ordered", 32, "Yes")]
    for m, label, k, order in spec:
        d = "0" if m == "Ordered" else dtxt(D(T, m, "Ordered"))
        rows.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            label, k, order, f2(M(V, m)["mae"]), f2(M(T, m)["mae"]), f2(M(T, m)["rmse"]), d))
    return "\n".join(rows)


# ---------------------------------------------------------------- narrative (rule-based)
s1, p2, sh, od = (M(T, m) for m in ["Single", "Pair", "Shuffled", "Ordered"])
gap_total = s1["mae"] - od["mae"]
steps = {"extreme-state comparison": s1["mae"] - p2["mae"],
         "broader cardiac-state diversity": p2["mae"] - sh["mae"],
         "correct temporal dynamics": sh["mae"] - od["mae"]}
v_single = verdict(D(T, "Single", "Ordered"))
v_pair_sh = verdict(D(T, "Pair", "Shuffled"))
v_single_pair = verdict(D(T, "Single", "Pair"))
v_sh_od = verdict(D(T, "Shuffled", "Ordered"))


def pct(x):
    return "{:.0f}%".format(100 * x / gap_total) if gap_total > 0 else "n/a"


def task1_text():
    t = ("On the {n} test videos, the single-state model reached a test MAE of {mae} EF points (RMSE {rmse}; "
         "range across the three frame-selection seeds {r}). Validation MAE was {vmae} (range {vr}). "
         "Compared with the full ordered model on the same videos and clips (test MAE {omae}), the difference is "
         "{d}. ").format(n=T["n"], mae=f2(s1["mae"]), rmse=f2(s1["rmse"]), r=rng(s1["mae_range"]),
                         vmae=f2(M(V, "Single")["mae"]), vr=rng(M(V, "Single")["mae_range"]), omae=f2(od["mae"]),
                         d=dtxt(D(T, "Single", "Ordered")))
    if v_single == "worse":
        t += ("Static appearance alone therefore carries real EF information, but the error is {:.0f}% higher than "
              "the full ordered model's, so it does not reach full-video accuracy.").format(100 * gap_total / od["mae"])
    else:
        t += "Within the precision of this test, static appearance alone reached full-video accuracy."
    t += (" The model was trained and evaluated on 32 copies of one frame, so it saw no within-clip motion; "
          "the video-level prediction still averages three clips (three different single frames).")
    return t


def task2_text():
    t = ("The extreme-pair model reached a test MAE of {mae} (RMSE {rmse}; range across the three permutation seeds "
         "{r}); validation MAE was {vmae} (range {vr}). Relative to the full ordered model the difference is {d}; "
         "relative to the full-shuffled model it is {ds}; relative to the single-state model it is {dsp}. ").format(
        mae=f2(p2["mae"]), rmse=f2(p2["rmse"]), r=rng(p2["mae_range"]), vmae=f2(M(V, "Pair")["mae"]),
        vr=rng(M(V, "Pair")["mae_range"]), d=dtxt(D(T, "Pair", "Ordered")), ds=dtxt(D(T, "Pair", "Shuffled")),
        dsp=dtxt(D(T, "Single", "Pair")))
    t += ("Training-time handling of invalid LV-area ranges: {e} clip loads (out of roughly {tot:,} train and "
          "validation loads over 45 epochs) had a zero LV-area range and were resampled to another clip from the "
          "same video; {nv} of these had no valid clip available. No sample was excluded on EF or prediction error. "
          "All {n} evaluation videos had a non-zero area range in every fixed clip (as established in Phase 3).").format(
        e=ZR["events"], tot=45 * (7460 + 1288), nv=ZR["no_valid_clip"], n=T["n"])
    return t


def hierarchy_text():
    return ("Seed ranges (test MAE): single-state {a}, extreme-pair {b}, full shuffled {c}; the full ordered model "
            "has one deterministic evaluation. Of the {g} EF-point gap between the single-state and full ordered "
            "models, {p1} closes when the extreme-area pair is supplied (single → pair: {s1}), {p2} when all 32 "
            "frames are supplied without order (pair → full shuffled: {s2}), and {p3} when correct order is added "
            "(full shuffled → ordered: {s3}). Paired differences between adjacent levels: single − pair {d1}; "
            "pair − full shuffled {d2}; full shuffled − ordered {d3}. These intervals describe uncertainty over the "
            "test population only; each condition is a single training run, so training-run variability is not "
            "measured.").format(
        a=rng(s1["mae_range"]), b=rng(p2["mae_range"]), c=rng(sh["mae_range"]), g=f2(gap_total),
        p1=pct(steps["extreme-state comparison"]), s1=sg(-steps["extreme-state comparison"]),
        p2=pct(steps["broader cardiac-state diversity"]), s2=sg(-steps["broader cardiac-state diversity"]),
        p3=pct(steps["correct temporal dynamics"]), s3=sg(-steps["correct temporal dynamics"]),
        d1=dtxt(D(T, "Single", "Pair")), d2=dtxt(D(T, "Pair", "Shuffled")), d3=dtxt(D(T, "Shuffled", "Ordered")))


def answers():
    a = []
    a.append("1. **No within-clip temporal information.** Test MAE {} EF points (RMSE {}; seed range {}), versus {} "
             "for the full ordered model ({}). {}".format(
                 f2(s1["mae"]), f2(s1["rmse"]), rng(s1["mae_range"]), f2(od["mae"]), dtxt(D(T, "Single", "Ordered")),
                 "EF can be estimated from static appearance alone, but with clearly higher error ({:.0f}% higher MAE than the "
                 "full ordered model).".format(100 * gap_total / od["mae"]) if v_single == "worse" else
                 "Within the precision of this test, static appearance was enough to match the full model."))
    q2 = {"similar": "Yes, within the precision of this test: the extreme-area pair and the full-shuffled model are "
                     "statistically indistinguishable on test ({}).",
          "worse": "They come close but not all the way. The extreme-pair model closes most of the gap between "
                   "single-state and ordered, but it remains worse than the full-shuffled model on test ({})." +
                   (" On validation the same comparison was smaller and not significant ({})."
                    .format(dtxt(D(V, "Pair", "Shuffled"))) if verdict(D(V, "Pair", "Shuffled")) == "similar" else ""),
          "better": "Yes, and it was slightly better than the full-shuffled model on test ({})."}[v_pair_sh]
    a.append("2. **Are the maximum-area and minimum-area frames alone sufficient?** " +
             q2.format(dtxt(D(T, "Pair", "Shuffled"))) +
             " Relative to the single-state model, the pair lowered test MAE by {:.2f} points (single − pair {}).".format(
                 steps["extreme-state comparison"], dtxt(D(T, "Single", "Pair"))))
    q3 = {"worse": "Yes. Seeing all 32 source frames (many cardiac states) improved test MAE beyond the extreme-area "
                   "pair by {:.2f} points ({}).",
          "similar": "Not measurably. The full-shuffled model was not clearly better than the extreme-area pair "
                     "(difference {:.2f} points in its favour; {}); the result is uncertain.",
          "better": "No. The extreme-area pair was actually better than all 32 shuffled frames ({:.2f} points; {})."}[v_pair_sh]
    a.append("3. **Does observing many different cardiac states help beyond the extreme pair?** " +
             q3.format(steps["broader cardiac-state diversity"], "pair − full shuffled " + dtxt(D(T, "Pair", "Shuffled"))))
    sod = D(T, "Shuffled", "Ordered")
    if v_sh_od == "worse":
        q4 = ("Not substantially. Correct order added a small but measurable improvement: full shuffled − ordered "
              "= {} on test (Phase 3 result, reused unchanged), {} of the single-state-to-ordered gap.").format(
            dtxt(sod), pct(steps["correct temporal dynamics"]))
        if sod["diff"] > 0.5 * gap_total:
            q4 = "Yes. Correct order accounted for most of the gap: full shuffled − ordered = {}.".format(dtxt(sod))
    else:
        q4 = "No measurable additional information: full shuffled − ordered = {}.".format(dtxt(sod))
    a.append("4. **Does correct chronological order add substantial information?** " + q4)

    if v_single != "worse" or gap_total < 0.3:
        best = ("**static appearance**: a single repeated frame already reached the accuracy of the full models, so "
                "multi-frame information added little measurable value")
    else:
        top = max(steps, key=steps.get)
        best = "**{}**: it accounts for the largest share ({}) of the single-state-to-ordered gap".format(top, pct(steps[top]))
        if top == "extreme-state comparison":
            best += (". Note the interpretation limit: the pair is chosen with segmentation, while the single frame is "
                     "random, so this step mixes the value of a state contrast with the value of informed frame "
                     "selection")
    if v_single != "worse" or gap_total < 0.3:
        a.append("5. **Overall.** The results best support **static appearance**: a single repeated frame already "
                 "reached the accuracy of the full models ({}).".format(dtxt(D(T, "Single", "Ordered"))))
        return "\n".join(a)
    top = max(steps, key=steps.get)
    lim = (" Interpretation limit: the pair is selected using segmentation, while the single frame is random, so "
           "this step mixes the value of comparing two states with the value of informed frame selection."
           if top == "extreme-state comparison" else "")
    a.append("5. **Overall.** The results best support **{top}** as the main source of multi-frame information. "
             "Static appearance alone gives a test MAE of {s1} (vs {od} for the full ordered model). Of that {g}-point "
             "gap, the extreme-area pair closes {p1}, broader cardiac-state diversity (all 32 frames, unordered) "
             "{p2}, and correct chronological order {p3}. Broader diversity and correct order each add a small but "
             "measurable improvement, but neither is the main source.{lim} The four conditions form an information "
             "hierarchy rather than isolated causal interventions; each is a single training run, so the small "
             "differences should be treated as uncertain until replicated.".format(
                 top=top, s1=f2(s1["mae"]), od=f2(od["mae"]), g=f2(gap_total),
                 p1=pct(steps["extreme-state comparison"]), p2=pct(steps["broader cardiac-state diversity"]),
                 p3=pct(steps["correct temporal dynamics"]), lim=lim))
    return "\n".join(a)


def methods():
    return "\n".join([
        "- **Population and clips.** The exact Phase 3 eligible population ({} validation, {} test videos) and the "
        "same three fixed 32-frame / period-2 clips per video (start = 0, middle, end). The Full-ordered and "
        "Full-shuffled rows reuse the saved Phase 3 clip predictions unchanged; nothing from Phase 3 was rerun.".format(
            V["n"], T["n"]),
        "- **Training (both new models).** Identical to the Phase 3 shuffled-training run (`echonet video` code "
        "path): Kinetics-400 initialization, SGD (lr 1e-4, momentum 0.9, weight decay 1e-4), step decay every 15 "
        "epochs, 45 epochs, batch 4, seed 0, random 32×2 clip per video per epoch, spatial pad-12 random-crop "
        "augmentation, Phase 0 training-set mean/std normalization, checkpoint = lowest validation loss "
        "(validation clips receive the same input transform). Best epochs: single-state {} (val loss {:.2f}), "
        "extreme-pair {} (val loss {:.2f}).".format(TR["Single"]["best_epoch"], TR["Single"]["best_val_loss"],
                                                     TR["Pair"]["best_epoch"], TR["Pair"]["best_val_loss"]),
        "- **Single-state input.** At every load, one of the clip's 32 source frames is drawn at random and "
        "repeated 32 times. Only real (non-padding) frames are eligible; 38 training videos are shorter than 64 "
        "frames and are zero-padded by the standard loader.",
        "- **Extreme-pair input.** Frame-level LV areas for the training split were generated with the same frozen "
        "DeepLabV3 segmentation model and code path as Phase 1 (`phase4/segment_train.py`); validation/test areas "
        "are the saved Phase 1 files. Within each clip the maximum-area and minimum-area frames (first occurrence "
        "on ties) are each repeated 16 times and the 32 positions receive a fresh random permutation at every load.",
        "- **Evaluation seeds.** Single-state: the frame position is fixed by (seed, video, clip). Extreme-pair: "
        "the permutation is the Phase 3 fixed shuffle permutation for (seed, video, clip). Seeds 0, 1, 2 are "
        "evaluated separately; each seed's three clip predictions are averaged per video; predictions are never "
        "averaged across seeds and no seed was selected.",
        "- **Statistics.** Paired percentile bootstrap (10,000 resamples of videos) of the mean per-video "
        "difference in absolute error; for a multi-seed condition the per-video absolute error is averaged over "
        "its three seeds first (as in Phase 3). Validation was examined first; the procedure was fixed before "
        "test was evaluated, and test was evaluated once.",
        "- **Code.** `phase4/segment_train.py`, `phase4/train_p4.py`, `phase4/run_eval.py`, `phase4/analyze.py`, "
        "`phase4/build_final.py`; outputs in `phase4/output/` and `output/{single_state,extreme_pair}_training/`.",
    ])


def main():
    lines = open(os.path.join(HERE, "EchoNet_Dynamic_Phase_4_Instructions.md")).read().split("\n")
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("| Split | Model / input |") and "frame-selection" in line:
            out += [line, lines[i + 1], seed_row("Validation", V, "Single", "Single-state repeated"),
                    seed_row("Test", T, "Single", "Single-state repeated"), "", "**Results:** " + task1_text()]
            i += 4
            continue
        if line.startswith("| Split | Model / input |") and "permutation" in line:
            out += [line, lines[i + 1], seed_row("Validation", V, "Pair", "Extreme-pair shuffled"),
                    seed_row("Test", T, "Pair", "Extreme-pair shuffled"), "", "**Results:** " + task2_text()]
            i += 4
            continue
        if line.startswith("| Training / evaluation condition |"):
            out += [line, lines[i + 1], hierarchy_rows(), "",
                    "MAE / RMSE in EF points; multi-seed conditions show the mean across seeds. Test MAE difference "
                    "vs. Ordered: paired 95% bootstrap CI in brackets.", "", "**Results:** " + hierarchy_text()]
            i += 6
            continue
        if line.startswith("Do not add additional figures unless needed"):
            out += [line, "", "**Figure 1. Test EF MAE across the information hierarchy.**", "",
                    img("test_information_hierarchy.png", "Test MAE by condition"), "",
                    "Bars: mean test MAE over the 3 fixed evaluation seeds; whiskers: range across seeds (the full ordered "
                    "model has one deterministic evaluation). Labels give the paired difference vs. the full ordered model.", ""]
            i += 1
            continue
        if line.startswith("## References"):
            out += ["## Answers", "", answers(), "", "## Methods and reproducibility", "", methods(), ""]
        out.append(line)
        i += 1
    body = "\n".join(out).replace("# EchoNet-Dynamic Project\n\n", "", 1)
    header = "# EchoNet-Dynamic Project — Phase 4 (FINAL)\n\n**Student:** Skyler LaFisca (lafiscas@kean.edu)  \n\n"
    with open(os.path.join(HERE, "Echonet_Phase4_Report.md"), "w") as fh:
        fh.write(header + body)
    print("wrote phase4/Echonet_Phase4_Report.md")


if __name__ == "__main__":
    main()
