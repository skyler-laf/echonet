"""Build "phase3/Echonet_Phase3_Report.md": the Phase 3 instructions with every table, figure and
question filled in from phase3/output/results.json. Figures are embedded as base64 PNGs
(same as the Phase 2 report) so the single .md file is self-contained.

Usage: python phase3/build_final.py
"""
import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
R = json.load(open(os.path.join(OUT, "results.json")))
V, T = R["val"], R["test"]
HAS_T3 = "task3" in V and "task3" in T


def f2(x):
    return "{:.2f}".format(x)


def ci(c):
    return "[{:.2f}, {:.2f}]".format(*c)


def sgn(x):
    return "{:+.2f}".format(x)


def img(name, alt):
    with open(os.path.join(OUT, name), "rb") as fh:
        return "![{}](data:image/png;base64,{})".format(alt, base64.b64encode(fh.read()).decode())


def pop_row(name, s):
    p = s["population"]
    reasons = "; ".join("{} {}".format(v, k) for k, v in p["exclusion_reasons"].items()) or "none"
    return "| {} | {} | {} | {} ({}) | {} |".format(name, p["valid_ef"], p["eligible"], p["excluded"], reasons,
                                                   f2(p["original_mae"]))


def t1_rows(name, s):
    t = s["task1"]
    o, r, sh = t["Original"], t["Reverse"], t["Shuffle"]
    return "\n".join([
        "| {} | Original | {} | {} | 0 | 0 |".format(name, o["n"], f2(o["mae"])),
        "| {} | Reverse | {} | {} | {} {} | {} |".format(name, r["n"], f2(r["mae"]), sgn(r["diff"]), ci(r["ci"]),
                                                        f2(r["median_change"])),
        "| {} | Shuffle (mean across 3 seeds) | {} | {} (range {}–{}) | {} {} | {} (range {}–{}) |".format(
            name, sh["n"], f2(sh["mae"]), f2(sh["mae_range"][0]), f2(sh["mae_range"][1]), sgn(sh["diff"]),
            ci(sh["ci"]), f2(sh["median_change"]), f2(sh["median_change_range"][0]), f2(sh["median_change_range"][1])),
    ])


def t2_rows(name, s):
    t = s["task2"]
    out = []
    for c, label in [("Wide", "Wide coverage (16 × 2)"), ("ED", "ED-enriched (16 × 2)"), ("ES", "ES-enriched (16 × 2)")]:
        d = "0" if c == "Wide" else "{} {}".format(sgn(t[c]["diff"]), ci(t[c]["ci"]))
        out.append("| {} | {} | {} | {} | {} | {} |".format(name, label, t["n"], f2(t[c]["range_ratio"]),
                                                            f2(t[c]["mae"]), d))
    return "\n".join(out)


def t3_rows():
    if not HAS_T3:
        return ("| Ordered R(2+1)D / chronological frames | {} | {} | {} | 0 |\n"
                "| R(2+1)D / shuffled frames | *training in progress* | *pending* | *pending* | *pending* |").format(
            f2(V["task1"]["Original"]["mae"]), f2(T["task1"]["Original"]["mae"]),
            "*pending*")
    vo, vs, to, ts = V["task3"]["Ordered"], V["task3"]["Shuffled"], T["task3"]["Ordered"], T["task3"]["Shuffled"]
    return ("| Ordered R(2+1)D / chronological frames | {} | {} | {} | 0 |\n"
            "| R(2+1)D / shuffled frames (mean of 3 eval seeds) | {} (range {}–{}) | {} (range {}–{}) | {} (range {}–{}) | {} {} |").format(
        f2(vo["mae"]), f2(to["mae"]), f2(to["rmse"]),
        f2(vs["mae"]), f2(vs["mae_range"][0]), f2(vs["mae_range"][1]),
        f2(ts["mae"]), f2(ts["mae_range"][0]), f2(ts["mae_range"][1]),
        f2(ts["rmse"]), f2(ts["rmse_range"][0]), f2(ts["rmse_range"][1]),
        sgn(ts["diff"]), ci(ts["ci"]))


TEXT_PATH = os.path.join(HERE, "final_text.json")  # narrative paragraphs (written after reading the results)
TX = json.load(open(TEXT_PATH))


def t3_fields():
    """Numbers and outcome-dependent wording for the Task 3 text, chosen by fixed rules (not edited by hand)."""
    if not HAS_T3:
        return {}
    to, ts, vs, vo = T["task3"]["Ordered"], T["task3"]["Shuffled"], V["task3"]["Shuffled"], V["task3"]["Ordered"]
    lo, hi = ts["ci"]
    if lo > 0:
        verdict = ("No. The shuffle-trained model was worse than the ordered model on test by {d} MAE points "
                   "(paired 95% CI {ci}; the interval excludes zero)").format(d=f2(ts["diff"]), ci=ci(ts["ci"]))
        overall = "training on shuffled frames did not recover the ordered model's accuracy, so correct temporal order carries predictive information beyond the set of frames"
    elif hi < 0:
        verdict = ("No — it was better: the shuffle-trained model beat the ordered model on test by {d} MAE points "
                   "(paired 95% CI {ci})").format(d=f2(-ts["diff"]), ci=ci(ts["ci"]))
        overall = "a model given no temporal order learned EF at least as well, so the order sensitivity in Task 1 reflects unfamiliar inputs rather than order being necessary"
    else:
        verdict = ("Yes, within the precision of this test: the test MAE difference was {d} points "
                   "(paired 95% CI {ci}, which includes zero)").format(d=sgn(ts["diff"]), ci=ci(ts["ci"]))
        overall = "a model trained without temporal order reached similar accuracy, so the Task 1 order sensitivity is mostly explained by unfamiliar inputs rather than order being necessary"
    return dict(t3_verdict=verdict, t3_overall=overall, t3_test_shuf=f2(ts["mae"]), t3_test_ord=f2(to["mae"]),
                t3_val_shuf=f2(vs["mae"]), t3_val_ord=f2(vo["mae"]), t3_diff=sgn(ts["diff"]), t3_ci=ci(ts["ci"]),
                t3_range="{}–{}".format(f2(ts["mae_range"][0]), f2(ts["mae_range"][1])),
                t3_rmse_shuf=f2(ts["rmse"]), t3_rmse_ord=f2(to["rmse"]))


FIELDS = t3_fields()


def section(key):
    v = TX[key]
    if isinstance(v, dict):  # only the Task 3-dependent sections are templates
        return v["with_t3"].format(**FIELDS) if HAS_T3 else v["without_t3"]
    return v


def main():
    src = open(os.path.join(HERE, "EchoNet_Dynamic_Phase_3_Instructions.md")).read()
    lines = src.split("\n")
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("| Split | Videos with valid original EF"):
            out += [line, lines[i + 1], pop_row("Validation", V), pop_row("Test", T), "", section("task1_population")]
            i += 4
            continue
        if line.startswith("| Split | Input condition | Videos | EF MAE"):
            out += [line, lines[i + 1], t1_rows("Validation", V), t1_rows("Test", T)]
            i += 8
            continue
        if line.startswith("Report a **paired 95% bootstrap confidence interval** for each MAE difference"):
            out += [line, "", "**Results:**", "", section("task1_results"), "",
                    "**Figure 1. Per-video EF prediction change vs. Original (test set).**", "",
                    img("test_order_prediction_change.png", "Per-video prediction change, test"), "",
                    section("figure1")]
            i += 1
            continue
        if line.startswith("| Split | Input condition | Videos | Mean LV-area range ratio"):
            out += [line, lines[i + 1], t2_rows("Validation", V), t2_rows("Test", T)]
            i += 8
            continue
        if line.startswith("Report **paired 95% bootstrap confidence intervals** for the ED-enriched"):
            out += [line, "", "**Results:**", "", section("task2_results"), "",
                    "**Figure 2. Selected source-frame positions on the LV-area curve (example test video).**", "",
                    img("test_coverage_selection_example.png", "LV-area selection example, test"), "",
                    section("figure2")]
            i += 1
            continue
        if line.startswith("| Model / training input |"):
            out += [line, lines[i + 1], t3_rows()]
            i += 4
            continue
        if line.startswith("In a short paragraph, state whether the Shuffled-trained model"):
            out += [line, "", "**Results:**", "", section("task3_results")]
            i += 1
            continue
        if line.startswith("## References"):
            out += ["## Answers", "", section("answers"), "", "## Methods and reproducibility", "",
                    section("methods"), ""]
        out.append(line)
        i += 1
    header = ["# EchoNet-Dynamic Project — Phase 3 (FINAL)", "",
              "**Student:** Skyler LaFisca (lafiscas@kean.edu)  ", "", ""]
    body = "\n".join(out)
    body = body.replace("# EchoNet-Dynamic Project\n\n", "", 1)
    with open(os.path.join(HERE, "Echonet_Phase3_Report.md"), "w") as fh:
        fh.write("\n".join(header) + body)
    print("wrote Echonet_Phase3_Report.md (Task 3 {})".format("complete" if HAS_T3 else "pending"))


if __name__ == "__main__":
    main()
