"""Final EMBC analysis (CPU). Usage (repo root): python "final experiment plan/analyze_final.py" val [test]

Inputs on the common Phase 3-5 population and the same fixed clips:
  new models     final experiment plan/output/{split}_clip_predictions.csv
  R(2+1)D-18     existing Phase 4 hierarchy via phase4/analyze.py abs_errors() (Single/Pair/Shuffled/Ordered)
  Phase 5        diagnostic max/min-area single (random-single-trained model), from phase 5/output/results.json

Per model: video prediction = mean of its 3 clip predictions (per evaluation seed); MAE/RMSE per seed, then
mean and range across seeds. Paired differences: per video, mean over that condition's evaluation seeds of
|error| (predictions are never averaged across seeds), minus the comparator's; 95% percentile bootstrap CI,
10,000 video-level paired resamples (same procedure and RNG seed as Phases 4-5).
Writes final experiment plan/output/results.json.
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
N_CLIPS, SEEDS = 3, [0, 1, 2]

spec = importlib.util.spec_from_file_location("p4analyze", os.path.join(ROOT, "phase4", "analyze.py"))
p4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p4)
boot_ci = p4.boot_ci  # identical bootstrap (N_BOOT = 10000, rng seed 0)

# key in results -> (Model column in our CSV, condition names)
NEW = {"R2_MinSingle": ("R2_MinSingle", ["MinSingle"]),
       "R2_RandPair": ("R2_RandPair", ["RandPair{}".format(s) for s in SEEDS]),
       "R3_Single": ("R3_Single", ["Single{}".format(s) for s in SEEDS]),
       "R3_Pair": ("R3_Pair", ["Pair{}".format(s) for s in SEEDS]),
       "R3_Shuffled": ("R3_Shuffled", ["Shuffle{}".format(s) for s in SEEDS]),
       "R3_Ordered": ("R3_Ordered", ["Original"])}
TRAIN_DIRS = {"R2_MinSingle": "r2p1_minsingle_training", "R2_RandPair": "r2p1_randpair_training",
              "R3_Single": "r3d_single_training", "R3_Pair": "r3d_pair_training",
              "R3_Shuffled": "r3d_shuffled_training", "R3_Ordered": "r3d_ordered_training"}
COMPARISONS = [("R2_MinSingle", "R2_Pair"), ("R2_RandPair", "R2_Pair"),
               ("R2_Single", "R2_Pair"), ("R2_Pair", "R2_Shuffled"), ("R2_Shuffled", "R2_Ordered"),
               ("R3_Single", "R3_Pair"), ("R3_Pair", "R3_Shuffled"), ("R3_Shuffled", "R3_Ordered"),
               ("R2_Single", "R2_MinSingle"), ("R2_Single", "R2_RandPair"), ("R2_RandPair", "R2_MinSingle"),
               ("R2_Single", "R2_Ordered"), ("R3_Single", "R3_Ordered"), ("R3_Pair", "R3_Ordered")]


def signed_errors(split):
    existing, n = p4.abs_errors(split)  # despite the name: signed errors, one column per seed
    res = {"R2_" + k: v for k, v in existing.items()}
    idx = res["R2_Ordered"].index
    pop = pd.read_csv(os.path.join(ROOT, "phase3", "output", "{}_population.csv".format(split)), index_col=0)
    y = pop.loc[idx, "TrueEF"]
    c = pd.read_csv(os.path.join(OUT, "{}_clip_predictions.csv".format(split)))
    for key, (model, conds) in NEW.items():
        m = c[(c["Model"] == model) & c["Condition"].isin(conds)]
        assert (m.groupby(["Filename", "Condition"]).size() == N_CLIPS).all(), key
        v = m.pivot_table(index="Filename", columns="Condition", values="Pred", aggfunc="mean")
        assert set(v.index) == set(idx) and list(sorted(v.columns)) == sorted(conds), key
        assert np.isfinite(v.to_numpy()).all(), key
        res[key] = v.loc[idx, conds].sub(y, axis=0)
    return res, n


def summarize(split):
    res, n = signed_errors(split)
    out = {"n": n, "models": {}, "diffs": {}}
    for m, r in res.items():
        maes = [float(r[c].abs().mean()) for c in r]
        rmses = [float(np.sqrt((r[c] ** 2).mean())) for c in r]
        out["models"][m] = dict(mae=float(np.mean(maes)), mae_range=[min(maes), max(maes)], mae_per_seed=maes,
                                rmse=float(np.mean(rmses)), rmse_range=[min(rmses), max(rmses)],
                                rmse_per_seed=rmses, n_eval_seeds=r.shape[1], mean_signed_error=float(r.mean().mean()))
    e = {m: r.abs().mean(axis=1) for m, r in res.items()}
    for a, b in COMPARISONS:
        d = e[a] - e[b]
        out["diffs"]["{}_vs_{}".format(a, b)] = dict(diff=float(d.mean()), ci=boot_ci(d))
    return out


def training_registry():
    reg = {}
    for key, d in TRAIN_DIRS.items():
        p = os.path.join(ROOT, "output", d, "log.csv")
        if not os.path.exists(p):
            continue
        rows = [l.strip().split(",") for l in open(p) if ",train," in l or ",val," in l]
        val = {int(r[0]): float(r[2]) for r in rows if r[1] == "val"}
        if not val:
            continue
        t = sum(float(r[4]) for r in rows)
        resumes = sum(1 for l in open(p) if l.startswith("Resuming"))
        b = min(val, key=val.get)
        reg[key] = dict(best_epoch=b, best_val_loss=val[b], epochs=max(val) + 1, train_hours=t / 3600,
                        resumes=resumes)
    zr = os.path.join(ROOT, "output", "r3d_pair_training", "zero_range_resamples.csv")
    if os.path.exists(zr) and os.path.getsize(zr):
        z = pd.read_csv(zr, header=None, names=["Split", "Filename", "Start", "NValid"])
        reg["R3_Pair_zero_range_resamples"] = dict(events=int(len(z)), videos=int(z["Filename"].nunique()),
                                                   no_valid_clip=int((z["NValid"] == 0).sum()))
    return reg


def main(splits):
    path = os.path.join(OUT, "results.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    for s in splits:
        R[s] = summarize(s)
    R["training"] = training_registry()
    R["phase4_training"] = json.load(open(os.path.join(ROOT, "phase4", "output", "results.json")))["training"]
    p5 = json.load(open(os.path.join(ROOT, "phase 5", "output", "results.json")))
    R["phase5"] = {s: {m: {k: p5[s]["models"][m][k] for k in ("mae", "rmse")} for m in ("Max", "Min")}
                   for s in ("val", "test")}
    json.dump(R, open(path, "w"), indent=2)
    print(json.dumps({s: {m: round(v["mae"], 3) for m, v in R[s]["models"].items()} for s in splits}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["val"])
