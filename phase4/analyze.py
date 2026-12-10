"""Phase 4 analysis (CPU). Reads phase4/output/{split}_clip_predictions.csv plus the Phase 3 reference
predictions on the same fixed clips:
  Full ordered  = phase3/output/{split}_clip_predictions.csv, Condition == Original (Phase 0 model)
  Full shuffled = phase3/output/{split}_task3_clip_predictions.csv, Shuffle0-2 (Phase 3 shuffle-trained model)
Writes phase4/output/results.json and phase4/output/test_information_hierarchy.png.

Usage: python phase4/analyze.py val test
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
P3 = os.path.join(HERE, "..", "phase3", "output")
N_BOOT, N_CLIPS, SEEDS = 10000, 3, [0, 1, 2]
ORDER = ["Single", "Pair", "Shuffled", "Ordered"]
LABEL = {"Single": "Single-state repeated", "Pair": "Extreme-pair shuffled", "Shuffled": "Full shuffled",
         "Ordered": "Full ordered"}


def boot_ci(d, seed=0):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def video_preds(path, conds):
    c = pd.read_csv(path)
    c = c[c["Condition"].isin(conds)]
    assert (c.groupby(["Filename", "Condition"]).size() == N_CLIPS).all(), path
    return c.pivot_table(index="Filename", columns="Condition", values="Pred", aggfunc="mean")  # mean of 3 clips


def abs_errors(split):
    """{model: DataFrame of per-video absolute errors, one column per evaluation seed} on a common population."""
    pop = pd.read_csv(os.path.join(P3, "{}_population.csv".format(split)), index_col=0)
    p4 = video_preds(os.path.join(OUT, "{}_clip_predictions.csv".format(split)),
                     ["Single{}".format(s) for s in SEEDS] + ["Pair{}".format(s) for s in SEEDS])
    p3o = video_preds(os.path.join(P3, "{}_clip_predictions.csv".format(split)), ["Original"])
    p3s = video_preds(os.path.join(P3, "{}_task3_clip_predictions.csv".format(split)),
                      ["Shuffle{}".format(s) for s in SEEDS])
    idx = p3o.index
    assert set(p4.index) == set(idx) == set(p3s.index), "populations differ"
    y = pop.loc[idx, "TrueEF"]
    res = {"Ordered": p3o.loc[idx, ["Original"]].sub(y, axis=0),
           "Shuffled": p3s.loc[idx, ["Shuffle{}".format(s) for s in SEEDS]].sub(y, axis=0),
           "Single": p4.loc[idx, ["Single{}".format(s) for s in SEEDS]].sub(y, axis=0),
           "Pair": p4.loc[idx, ["Pair{}".format(s) for s in SEEDS]].sub(y, axis=0)}
    return res, len(idx)


def summarize(split):
    res, n = abs_errors(split)
    out = {"n": n, "models": {}, "diffs": {}}
    for m, r in res.items():
        maes = [float(r[c].abs().mean()) for c in r]
        rmses = [float(np.sqrt((r[c] ** 2).mean())) for c in r]
        out["models"][m] = dict(mae=float(np.mean(maes)), mae_range=[min(maes), max(maes)], mae_per_seed=maes,
                                rmse=float(np.mean(rmses)), rmse_range=[min(rmses), max(rmses)],
                                mean_signed_error=float(r.mean().mean()))
    # Paired differences: per video, mean over that model's fixed seeds of |error|, minus the comparator's.
    e = {m: r.abs().mean(axis=1) for m, r in res.items()}
    for a, b in [("Single", "Ordered"), ("Pair", "Ordered"), ("Shuffled", "Ordered"),
                 ("Single", "Pair"), ("Pair", "Shuffled"), ("Single", "Shuffled")]:
        d = e[a] - e[b]
        out["diffs"]["{}_vs_{}".format(a, b)] = dict(diff=float(d.mean()), ci=boot_ci(d))
    return out


def resample_stats():
    """Zero/invalid LV-area-range resampling events logged during extreme-pair training (train + val loads)."""
    p = "output/extreme_pair_training/zero_range_resamples.csv"
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return dict(events=0, train_events=0, val_events=0, videos=0, no_valid_clip=0)
    d = pd.read_csv(p, header=None, names=["Split", "Filename", "Start", "NValid"])
    return dict(events=int(len(d)), train_events=int((d["Split"] == "TRAIN").sum()),
                val_events=int((d["Split"] == "VAL").sum()), videos=int(d["Filename"].nunique()),
                no_valid_clip=int((d["NValid"] == 0).sum()))


def best_epochs():
    out = {}
    for m, d in [("Single", "single_state_training"), ("Pair", "extreme_pair_training")]:
        rows = [l.strip().split(",") for l in open(os.path.join("output", d, "log.csv")) if ",val," in l]
        rows = {int(r[0]): float(r[2]) for r in rows}
        b = min(rows, key=rows.get)
        out[m] = dict(best_epoch=b, best_val_loss=rows[b], epochs=max(rows) + 1)
    return out


def figure(t):
    ms = t["models"]
    x = np.arange(len(ORDER))
    mae = [ms[m]["mae"] for m in ORDER]
    lo = [ms[m]["mae"] - ms[m]["mae_range"][0] for m in ORDER]
    hi = [ms[m]["mae_range"][1] - ms[m]["mae"] for m in ORDER]
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.bar(x, mae, width=0.56, color="#2e6fb5", zorder=2)
    ax.errorbar(x, mae, yerr=[lo, hi], fmt="none", ecolor="#1d2733", elinewidth=1.2, capsize=4, zorder=3)
    for xi, m in zip(x, ORDER):
        top = ms[m]["mae_range"][1]
        lab = "{:.2f}".format(ms[m]["mae"])
        if m != "Ordered":
            dd = t["diffs"]["{}_vs_Ordered".format(m)]
            lab += "\n{:+.2f} vs ordered".format(dd["diff"])
        ax.text(xi, top + 0.12, lab, ha="center", va="bottom", fontsize=8.5, color="#1d2733")
    names = ["Single-state\n(1 frame)", "Extreme-pair\n(2 frames)", "Full shuffled\n(32 frames)",
             "Full ordered\n(32 frames, in order)"]
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylabel("Test EF MAE (EF points)")
    ax.set_ylim(0, max(ms[m]["mae_range"][1] for m in ORDER) * 1.28)
    ax.set_title("Test EF MAE as more cardiac-state information becomes available (n = {} videos)".format(t["n"]),
                 fontsize=9.5, loc="left")
    ax.grid(axis="y", color="#e3e6ea", lw=0.8, zorder=0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "test_information_hierarchy.png"), dpi=150)
    plt.close()


def main(splits):
    path = os.path.join(OUT, "results.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    for s in splits:
        R[s] = summarize(s)
    R["training"] = best_epochs()
    R["zero_range_resampling"] = resample_stats()
    json.dump(R, open(path, "w"), indent=2)
    if "test" in R:
        figure(R["test"])
    print(json.dumps(R, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or ["val"])
