"""Phase 5 analysis (CPU). Reads phase 5/output/{split}_clip_predictions.csv (MaxArea, MinArea) and reuses,
unchanged, the saved Phase 3-4 predictions on the same fixed clips via phase4/analyze.py:abs_errors
(Random single = Phase 4 Single0-2, Extreme pair = Phase 4 Pair0-2, Full shuffled, Full ordered).

Task 0 checks: population sizes / exclusions, max/min frame indices identical to the Phase 4 extreme-pair
frames for every clip, one unique frame per input, invalid LV-area ranges, ties, and (validation)
reproduction of the saved Phase 4 Single0 predictions.

Usage: python "phase 5/analyze.py" val test   -> phase 5/output/results.json
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "output")
P4 = os.path.join(ROOT, "phase4", "output")
sys.path.insert(0, os.path.join(ROOT, "phase3"))
import common  # noqa: E402

spec = importlib.util.spec_from_file_location("p4analyze", os.path.join(ROOT, "phase4", "analyze.py"))
p4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p4)
boot_ci, N_CLIPS = p4.boot_ci, p4.N_CLIPS

COMPARISONS = [("Random", "Max"), ("Random", "Min"), ("Max", "Pair"), ("Min", "Pair")]


def checks(split, c5):
    pop, area = common.population(split)
    excl = pop[pop["Excluded"].notna()]
    c4 = pd.read_csv(os.path.join(P4, "{}_clip_predictions.csv".format(split)))
    out = dict(eligible=int(pop["Excluded"].isna().sum()), excluded=int(len(excl)),
               exclusion_reasons={str(k): int(v) for k, v in excl["Excluded"].value_counts().items()},
               excluded_files=list(excl.index))
    # max/min frame identity with the Phase 4 extreme pair (Frames = sorted unique positions)
    mx = c5[c5["Condition"] == "MaxArea"].set_index(["Filename", "Clip"])
    mn = c5[c5["Condition"] == "MinArea"].set_index(["Filename", "Clip"])
    mism, n_clips = 0, 0
    for s in p4.SEEDS:
        pr = c4[c4["Condition"] == "Pair{}".format(s)].set_index(["Filename", "Clip"])
        assert set(pr.index) == set(mx.index) == set(mn.index), "clip sets differ"
        pair_sets = pr["Frames"].astype(str).str.split().apply(lambda v: frozenset(map(int, v)))
        ours = pd.Series([frozenset([a, b]) for a, b in zip(mx.loc[pr.index, "Frame"], mn.loc[pr.index, "Frame"])],
                         index=pr.index)
        mism += int((pair_sets != ours).sum())
        n_clips = len(pr)
    out["clips_per_condition"] = int(n_clips)
    out["pair_frame_mismatches"] = mism
    out["starts_match_phase4"] = bool((mx["Start"] == c4[c4["Condition"] == "Pair0"].set_index(
        ["Filename", "Clip"]).loc[mx.index, "Start"]).all())
    out["max_frame_is_max"] = bool(np.isclose(mx["Area"], mx["AreaMax"]).all())
    out["min_frame_is_min"] = bool(np.isclose(mn["Area"], mn["AreaMin"]).all())
    out["zero_area_range_clips"] = int((mx["AreaMax"] <= mx["AreaMin"]).sum())
    out["nonfinite_predictions"] = int((~np.isfinite(c5["Pred"])).sum())
    # ties (resolved by first occurrence) - informational
    ties_max = ties_min = 0
    for (f, k), r in mx.iterrows():
        a = area[f][r["Start"] + common.PERIOD * np.arange(common.FRAMES)]
        ties_max += int((a == a.max()).sum() > 1)
        ties_min += int((a == a.min()).sum() > 1)
    out["clips_with_max_tie"], out["clips_with_min_tie"] = ties_max, ties_min
    # reproduction of the saved Phase 4 random-single predictions (validation only)
    if (c5["Condition"] == "Single0").any():
        a = c5[c5["Condition"] == "Single0"].set_index(["Filename", "Clip"])
        b = c4[c4["Condition"] == "Single0"].set_index(["Filename", "Clip"]).loc[a.index]
        out["single0_frames_match"] = bool((a["Frame"].astype(str) == b["Frames"].astype(str)).all())
        out["single0_max_abs_pred_diff"] = float((a["Pred"] - b["Pred"]).abs().max())
    return out


def summarize(split):
    c5 = pd.read_csv(os.path.join(OUT, "{}_clip_predictions.csv".format(split)))
    res, n = p4.abs_errors(split)
    pop = pd.read_csv(os.path.join(p4.P3, "{}_population.csv".format(split)), index_col=0)
    sel = c5[c5["Condition"].isin(["MaxArea", "MinArea"])]
    assert (sel.groupby(["Filename", "Condition"]).size() == N_CLIPS).all()
    v = sel.pivot_table(index="Filename", columns="Condition", values="Pred", aggfunc="mean")  # mean of 3 clips
    idx = res["Ordered"].index
    assert set(v.index) == set(idx), "population differs from Phases 3-4"
    y = pop.loc[idx, "TrueEF"]
    res = {"Random": res["Single"], "Pair": res["Pair"], "Shuffled": res["Shuffled"], "Ordered": res["Ordered"],
           "Max": v.loc[idx, ["MaxArea"]].sub(y, axis=0), "Min": v.loc[idx, ["MinArea"]].sub(y, axis=0)}
    out = {"n": n, "checks": checks(split, c5), "models": {}, "diffs": {}}
    for m, r in res.items():
        maes = [float(r[c].abs().mean()) for c in r]
        rmses = [float(np.sqrt((r[c] ** 2).mean())) for c in r]
        out["models"][m] = dict(mae=float(np.mean(maes)), mae_range=[min(maes), max(maes)],
                                rmse=float(np.mean(rmses)), mean_signed_error=float(r.mean().mean()))
    e = {m: r.abs().mean(axis=1) for m, r in res.items()}  # per-video |error|, averaged over fixed seeds
    for a, b in COMPARISONS:
        d = e[a] - e[b]
        out["diffs"]["{}_vs_{}".format(a, b)] = dict(diff=float(d.mean()), ci=boot_ci(d))
    return out


def main(splits):
    path = os.path.join(OUT, "results.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    for s in splits:
        R[s] = summarize(s)
    json.dump(R, open(path, "w"), indent=2)
    print(json.dumps(R, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or ["val"])
