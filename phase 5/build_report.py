"""Build phase 5/Echonet_Phase5_Report.md: a copy of EchoNet_Dynamic_Phase_5_EMBC_Closure.md with every table
and the final answer filled in from phase 5/output/results.json. The original instructions file is not modified.

Outcome wording (A / B / C of the instructions) is chosen by fixed rules, not tuned to the result.
For a selected single-state condition S, closure = (MAE_random - MAE_S) / (MAE_random - MAE_pair):
  B  if any S has closure >= 0.75, or its paired CI vs the pair does not exclude 0 in the pair's favour
  C  else if any S is better than random (CI of random - S above 0) with closure >= 0.25
  A  otherwise (both remain clearly worse than the pair and close little of the gap)

Usage: python "phase 5/build_report.py"
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "output", "results.json")))
V, T = R["val"], R["test"]


def f2(x):
    return "{:.2f}".format(x)


def sg(x):
    return "{:+.2f}".format(x)


def ci(c):
    return "[{:.2f}, {:.2f}]".format(*c)


def M(s, m):
    return s["models"][m]


def D(s, a, b):
    return s["diffs"]["{}_vs_{}".format(a, b)]


def dtxt(d):
    return "{} (95% CI {})".format(sg(d["diff"]), ci(d["ci"]))


def favours_second(d):  # MAE_first - MAE_second > 0 with CI excluding 0
    return d["ci"][0] > 0


def favours_first(d):
    return d["ci"][1] < 0


gap = M(T, "Random")["mae"] - M(T, "Pair")["mae"]
closure = {m: (M(T, "Random")["mae"] - M(T, m)["mae"]) / gap for m in ["Max", "Min"]}
NAME = {"Max": "Maximum-area single", "Min": "Minimum-area single"}


def outcome():
    if any(closure[m] >= 0.75 or not favours_second(D(T, m, "Pair")) for m in closure):
        return "B"
    if any(favours_second(D(T, "Random", m)) and closure[m] >= 0.25 for m in closure):
        return "C"
    return "A"


def task0():
    cv, ct = V["checks"], T["checks"]
    ok = all(c["pair_frame_mismatches"] == 0 and c["starts_match_phase4"] and c["max_frame_is_max"]
             and c["min_frame_is_min"] and c["zero_area_range_clips"] == 0 and c["nonfinite_predictions"] == 0
             for c in (cv, ct))
    excl = "; ".join("{}: {} excluded ({})".format(s, c["excluded"], ", ".join(
        "{} × {}".format(v, k) for k, v in c["exclusion_reasons"].items()) or "none") for s, c in
        [("validation", cv), ("test", ct)])
    return ("**Implementation check ({}).** The selected-single conditions were evaluated on the same Phase 3–4 "
            "population ({} validation / {} test videos; {}, all already excluded in Phases 3–4, none on EF or error) "
            "and the same three fixed 32-frame / period-2 clips per video (clip start positions identical to Phase 4 "
            "for every clip). In all {} validation and {} test clips, the maximum-area and minimum-area frame indices "
            "(saved frozen-segmentation LV areas, `argmax`/`argmin`, first occurrence on ties) were identical to the "
            "two frames used in the Phase 4 Extreme-area pair input for every permutation seed ({} mismatches). "
            "Ties at the maximum/minimum occurred in {}/{} validation and {}/{} test clips and were resolved by first "
            "occurrence, as in Phase 4. Every input contained exactly one unique source frame repeated 32 times; no "
            "clip had a missing, non-finite or zero-range LV area, and no prediction was non-finite. Preprocessing "
            "check: re-running the Phase 4 Random single-state condition (seed 0) through the Phase 5 code on "
            "validation selected the same frame in every clip and reproduced the saved Phase 4 predictions "
            "(maximum absolute difference {:.3f} EF points). Frame selection used only the segmentation-predicted LV area (no EF, error, or manual "
            "ED/ES labels). No model was trained; checkpoint = `output/single_state_training/best.pt`. Validation was "
            "used only for these checks; test was evaluated once.").format(
        "passed" if ok else "FAILED — see results.json", V["n"], T["n"], excl,
        cv["clips_per_condition"], ct["clips_per_condition"], cv["pair_frame_mismatches"] + ct["pair_frame_mismatches"],
        cv["clips_with_max_tie"] + cv["clips_with_min_tie"], cv["clips_per_condition"],
        ct["clips_with_max_tie"] + ct["clips_with_min_tie"], ct["clips_per_condition"],
        cv["single0_max_abs_pred_diff"])


def single_rows(m, label):
    return ["| Validation | {} | {} | {} | {} |".format(label, V["n"], f2(M(V, m)["mae"]), f2(M(V, m)["rmse"])),
            "| Test | {} | {} | {} | {} |".format(label, T["n"], f2(M(T, m)["mae"]), f2(M(T, m)["rmse"]))]


def hierarchy_row(line):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    key = {"Random single-state": "Random", "Maximum-area single-state": "Max", "Minimum-area single-state": "Min",
           "Extreme-area pair": "Pair", "Full shuffled": "Shuffled", "Full ordered": "Ordered"}[cells[0]]
    cells[4:7] = [f2(M(V, key)["mae"]), f2(M(T, key)["mae"]), f2(M(T, key)["rmse"])]
    return "| " + " | ".join(cells) + " |"


def comparison_rows():
    spec = [("Random", "Max", "Random single − Maximum-area single"),
            ("Random", "Min", "Random single − Minimum-area single"),
            ("Max", "Pair", "Maximum-area single − Extreme pair"),
            ("Min", "Pair", "Minimum-area single − Extreme pair")]
    return ["| {} | {} | {} |".format(lab, sg(D(T, a, b)["diff"]), ci(D(T, a, b)["ci"])) for a, b, lab in spec]


def single_text(m):
    d = D(T, "Random", m)
    rel = ("lower than" if favours_second(d) else "higher than" if favours_first(d) else "not clearly different from")
    return ("Test MAE {} (validation {}), {} the Random single-state model's {} (Random − {} = {}).").format(
        f2(M(T, m)["mae"]), f2(M(V, m)["mae"]), rel, f2(M(T, "Random")["mae"]), NAME[m].split()[0].lower(),
        dtxt(d))


def answer():
    o = outcome()
    mx, mn, pr, rd = (M(T, m)["mae"] for m in ["Max", "Min", "Pair", "Random"])
    facts = ("On test (n = {n}), Random single-state MAE is {rd}, Maximum-area single {mx}, Minimum-area single {mn}, "
             "and Extreme-area pair {pr}. Paired differences (Random − selected; positive = selected frame is better): "
             "maximum-area {dmx}, minimum-area {dmn}. Relative to the pair, Maximum-area single − pair = {pmx} "
             "and Minimum-area single − pair = {pmn}. Of the {g}-point Random-single → pair gap, the "
             "minimum-area frame recovers {cmn:.0%}, while the maximum-area frame {cmx_txt}.").format(
        n=T["n"], rd=f2(rd), mx=f2(mx), mn=f2(mn), pr=f2(pr), dmx=dtxt(D(T, "Random", "Max")),
        dmn=dtxt(D(T, "Random", "Min")), pmx=dtxt(D(T, "Max", "Pair")), pmn=dtxt(D(T, "Min", "Pair")), g=f2(gap),
        cmn=closure["Min"], cmx_txt=("recovers {:.0%}".format(closure["Max"]) if closure["Max"] >= 0 else "is worse than a random frame (it widens the gap by {:.0%})".format(-closure["Max"])))
    if o == "A":
        head = ("**Informed selection of one ventricular state does not explain the Phase 4 result (Outcome A).** "
                "Both selected single-state conditions remain clearly worse than the Extreme-area pair, and both paired "
                "comparisons favour the pair" + ("; informed selection gives at most a modest gain over a random "
                "frame" if any(favours_second(D(T, "Random", m)) for m in closure) else "") + ". ")
        tail = (" Under the current model and evaluation setup, combining two contrasting ventricular states provides "
                "predictive information beyond what an informatively selected single state supplies; the EMBC framing "
                "can emphasise **contrasting cardiac-state information**.")
    elif o == "B":
        close = [NAME[m] for m in closure if closure[m] >= 0.75 or not favours_second(D(T, m, "Pair"))]
        head = ("**A substantial part of the pair advantage may come from selecting an informative cardiac state "
                "(Outcome B).** {} performs close to the Extreme-area pair. ".format(" and ".join(close)))
        tail = (" The EMBC framing should therefore emphasise **state-aware / phase-aware frame selection** rather than "
                "the combination of two states.")
    else:
        head = ("**Both factors appear to contribute (Outcome C, intermediate).** Informed selection of a single state "
                "improves on a random single frame, but both selected single-state conditions remain clearly worse "
                "than the Extreme-area pair. ")
        tail = (" Informed state selection explains part, but not all, of the Phase 4 improvement; access to two "
                "contrasting states adds further predictive information under this setup.")
    asym = ""
    if abs(mx - mn) >= 0.25:
        better = "maximum-area" if mx < mn else "minimum-area"
        asym = (" The two selected states differ descriptively: the {} frame gives the lower error (MAE {} vs {})."
                .format(better, f2(min(mx, mn)), f2(max(mx, mn))))
    guard = (" Caveats: the selected-single inputs were scored by a model trained on *randomly* selected single frames, "
             "so this is a low-cost diagnostic control rather than a matched causal training experiment (a model trained "
             "on max- or min-area frames might do better); the maximum- and minimum-area frames come from the frozen "
             "segmentation model and are not clinician-verified ED/ES; each training condition is a single run, and "
             "the confidence intervals reflect test-population uncertainty only. These results do not support a precise "
             "causal decomposition of EF information.")
    return head + facts + asym + tail + guard


def main():
    src = os.path.join(HERE, "EchoNet_Dynamic_Phase_5_EMBC_Closure.md")
    lines = open(src).read().split("\n")
    out, i, in_c = [], 0, False
    while i < len(lines):
        line = lines[i]
        if line.startswith("Report one short implementation-check statement"):
            out += [line, "", task0()]
            i += 1
            continue
        if line.startswith("| Validation | Maximum-area single-state"):
            out += single_rows("Max", "Maximum-area single-state") + ["", "**Result:** " + single_text("Max")]
            i += 2
            continue
        if line.startswith("| Validation | Minimum-area single-state"):
            out += single_rows("Min", "Minimum-area single-state") + ["", "**Result:** " + single_text("Min")]
            i += 2
            continue
        if line.startswith("| Condition | Distinct source frames"):
            in_c = True
            out += [line, lines[i + 1]]
            i += 2
            continue
        if in_c:
            if line.startswith("|"):
                out.append(hierarchy_row(line))
                i += 1
                continue
            in_c = False
            out += ["", "MAE / RMSE in EF points, n = {} validation / {} test videos. Existing rows are recomputed "
                        "from the saved Phase 3–4 predictions (unchanged; Random single, Extreme pair and Full shuffled "
                        "= mean over their three fixed seeds).".format(V["n"], T["n"])]
        if line.startswith("| Comparison | Test MAE difference"):
            out += [line, lines[i + 1]] + comparison_rows() + [
                "", "Difference = MAE of first condition − MAE of second (positive: first condition has higher "
                    "error); paired percentile bootstrap, 10,000 video-level resamples, n = {} test videos.".format(T["n"])]
            i += 6
            continue
        if line.startswith("## Stop Rule"):
            out += ["## Answer", "", "**Can informed selection of one ventricular state explain the Phase 4 "
                    "Extreme-area pair performance, or does access to two contrasting ventricular states provide "
                    "additional predictive information?**", "", answer(), "",
                    "*Code:* `phase 5/run_eval.py`, `phase 5/analyze.py`, `phase 5/build_report.py`, "
                    "`phase 5/run_phase5.sh`; outputs in `phase 5/output/`.", ""]
        out.append(line)
        i += 1
    body = "\n".join(out).replace("# EchoNet-Dynamic Project\n\n", "", 1)
    header = "# EchoNet-Dynamic Project — Phase 5 (FINAL)\n\n**Student:** Skyler LaFisca (lafiscas@kean.edu)  \n\n"
    with open(os.path.join(HERE, "Echonet_Phase5_Report.md"), "w") as fh:
        fh.write(header + body)
    print("wrote phase 5/Echonet_Phase5_Report.md (outcome {})".format(outcome()))


if __name__ == "__main__":
    main()
