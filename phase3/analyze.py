"""Phase 3, Tasks 1-2 analysis (CPU only). Reads phase3/output/{split}_clip_predictions.csv.

Usage: python phase3/analyze.py val [test]
Writes phase3/output/results.json (merged per split) and the two required figures.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

N_BOOT = 10000
SEEDS = ["Shuffle{}".format(s) for s in common.SHUFFLE_SEEDS]


def boot_ci(d, seed=0):
    """Paired percentile bootstrap (resampling videos) of the mean of per-video differences d."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def video_table(split):
    clips = pd.read_csv(os.path.join(common.OUT_DIR, "{}_clip_predictions.csv".format(split)))
    pop = pd.read_csv(os.path.join(common.OUT_DIR, "{}_population.csv".format(split)), index_col=0)
    pred = clips.pivot_table(index="Filename", columns="Condition", values="Pred", aggfunc="mean")  # mean of 3 clips
    assert (clips.groupby(["Filename", "Condition"]).size() == common.N_CLIPS).all()
    rr = clips.pivot_table(index="Filename", columns="Condition", values="RangeRatio", aggfunc="mean")
    zero_range = clips[clips["Condition"] == "Wide"].groupby("Filename")["RangeRatio"].apply(lambda r: r.isna().any())
    return clips, pop, pred, rr, zero_range


def analyze(split):
    clips, pop, pred, rr, zero_range = video_table(split)
    y = pop.loc[pred.index, "TrueEF"]
    err = pred.sub(y, axis=0).abs()
    o = clips[clips["Condition"] == "Original"]
    chk = (o["Pred"] - o["Phase0Pred"]).abs()
    res = {"population": dict(valid_ef=int(len(pop)), eligible=int(len(pred)), excluded=int(pop["Excluded"].notna().sum()),
                              exclusion_reasons={k: int(v) for k, v in pop["Excluded"].value_counts().items()},
                              original_mae=float(err["Original"].mean())),
           "check_original_vs_phase0": dict(max_abs_diff=float(chk.max()), mean_abs_diff=float(chk.mean()))}

    # Task 1: temporal order
    t1 = {"Original": dict(n=len(err), mae=float(err["Original"].mean()), diff=0.0, median_change=0.0)}
    d = err["Reverse"] - err["Original"]
    t1["Reverse"] = dict(n=len(err), mae=float(err["Reverse"].mean()), diff=float(d.mean()), ci=boot_ci(d),
                         median_change=float((pred["Reverse"] - pred["Original"]).abs().median()))
    seed_mae = [float(err[s].mean()) for s in SEEDS]
    seed_med = [float((pred[s] - pred["Original"]).abs().median()) for s in SEEDS]
    d = err[SEEDS].mean(1) - err["Original"]  # mean over seeds of per-seed MAE difference (errors, not predictions)
    t1["Shuffle"] = dict(n=len(err), mae=float(np.mean(seed_mae)), mae_range=[min(seed_mae), max(seed_mae)],
                         mae_per_seed=seed_mae, diff=float(d.mean()), ci=boot_ci(d),
                         median_change=float(np.mean(seed_med)), median_change_range=[min(seed_med), max(seed_med)])
    # Direction of the change (does reordering bias predictions up or down?)
    t1["mean_signed_change"] = {"Reverse": float((pred["Reverse"] - pred["Original"]).mean()),
                                "Shuffle": float(np.mean([(pred[s] - pred["Original"]).mean() for s in SEEDS]))}
    res["task1"] = t1

    # Task 2: matched coverage (exclude videos with zero/invalid LV-area range in any clip)
    keep = ~zero_range.reindex(err.index).fillna(True)
    e2, r2 = err[keep], rr[keep]
    t2 = {"excluded_zero_range": int((~keep).sum()), "n": int(keep.sum())}
    for c in common.COVERAGE_CONDITIONS:
        d = e2[c] - e2["Wide"]
        t2[c] = dict(range_ratio=float(r2[c].mean()), mae=float(e2[c].mean()), diff=float(d.mean()))
        if c != "Wide":
            t2[c]["ci"] = boot_ci(d)
            t2[c]["frac_clips_ratio_below_wide"] = float(
                (clips.loc[clips["Condition"] == c, "RangeRatio"].to_numpy()
                 < clips.loc[clips["Condition"] == "Wide", "RangeRatio"].to_numpy()).mean())
    t2["Original_mae_same_videos"] = float(e2["Original"].mean())
    t2["mean_signed_change_vs_wide"] = {c: float((pred.loc[keep, c] - pred.loc[keep, "Wide"]).mean()) for c in ["ED", "ES"]}
    res["task2"] = t2

    fig_changes(split, pred)
    fig_selection(split, clips, pop)
    return res


def fig_changes(split, pred):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bins = np.arange(-40, 40.5, 1)
    ch = {"Reverse": pred["Reverse"] - pred["Original"]}
    for s in SEEDS:
        ch["Shuffle (seed {})".format(s[-1])] = pred[s] - pred["Original"]
    styles = {"Reverse": dict(color="#c0392b", lw=2)}
    for i, s in enumerate(SEEDS):
        styles["Shuffle (seed {})".format(s[-1])] = dict(color=["#1f4e79", "#2e86c1", "#85c1e9"][i], lw=1.3)
    for k, v in ch.items():
        ax.hist(v.clip(bins[0], bins[-1]), bins=bins, histtype="step", label="{} (median |Δ| {:.1f})".format(
            k, v.abs().median()), **styles[k])
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("Per-video EF prediction change vs. Original (EF points)")
    ax.set_ylabel("Videos")
    ax.set_title("{}: same 32 frames, reordered (n = {} videos)".format(split.capitalize(), len(pred)), fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(common.OUT_DIR, "{}_order_prediction_change.png".format(split)), dpi=150)
    plt.close()


def fig_selection(split, clips, pop):
    """Example: first eligible video (alphabetical) whose middle clip has a valid LV-area range.
    Chosen without looking at EF or error."""
    area = common.load_lv_area(split)
    mid = clips[(clips["Clip"] == 1) & (clips["Condition"] == "Wide") & clips["RangeRatio"].notna()]
    f = sorted(mid["Filename"])[0]
    s = int(mid.loc[mid["Filename"] == f, "Start"].iloc[0])
    src = s + common.PERIOD * np.arange(common.FRAMES)
    a = area[f][src]
    fig, axes = plt.subplots(3, 1, figsize=(7, 5.6), sharex=True)
    for ax, (c, col) in zip(axes, [("Wide", "#2e86c1"), ("ED", "#c0392b"), ("ES", "#27ae60")]):
        idx = np.unique(common.condition_indices(c, f, 1, a))
        ax.plot(src, area[f][src], color="0.55", lw=1, marker="o", ms=2.5, label="clip frames (32)")
        ax.plot(src[idx], a[idx], ls="none", marker="o", ms=6, color=col, label="selected (16, each ×2)")
        name = {"Wide": "Wide coverage", "ED": "ED-enriched", "ES": "ES-enriched"}[c]
        ax.set_title("{}: LV-area range ratio {:.2f}".format(name, common.range_ratio(idx, a)), fontsize=9, loc="left")
        ax.set_ylabel("LV area (px)", fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    axes[-1].set_xlabel("Source frame index ({}, middle clip, start frame {})".format(f, s))
    plt.tight_layout()
    plt.savefig(os.path.join(common.OUT_DIR, "{}_coverage_selection_example.png".format(split)), dpi=150)
    plt.close()


def task3(split):
    """Ordered model on chronological clips (Task 1 Original) vs shuffle-trained model on fixed shuffles."""
    _, pop, pred, _, _ = video_table(split)
    sh = pd.read_csv(os.path.join(common.OUT_DIR, "{}_task3_clip_predictions.csv".format(split)))
    assert (sh.groupby(["Filename", "Condition"]).size() == common.N_CLIPS).all()
    sp = sh.pivot_table(index="Filename", columns="Condition", values="Pred", aggfunc="mean")
    assert set(sp.index) == set(pred.index)
    sp = sp.loc[pred.index]
    y = pop.loc[pred.index, "TrueEF"]
    res_o = pred["Original"] - y
    out = {"n": int(len(y)), "Ordered": dict(mae=float(res_o.abs().mean()), rmse=float(np.sqrt((res_o ** 2).mean())))}
    maes = [float((sp[s] - y).abs().mean()) for s in SEEDS]
    rmses = [float(np.sqrt(((sp[s] - y) ** 2).mean())) for s in SEEDS]
    d = sum((sp[s] - y).abs() for s in SEEDS) / len(SEEDS) - res_o.abs()
    out["Shuffled"] = dict(mae=float(np.mean(maes)), mae_range=[min(maes), max(maes)], mae_per_seed=maes,
                           rmse=float(np.mean(rmses)), rmse_range=[min(rmses), max(rmses)],
                           diff=float(d.mean()), ci=boot_ci(d))
    return out


def main(splits):
    path = os.path.join(common.OUT_DIR, "results.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    t3 = "--task3" in splits
    splits = [s for s in splits if s != "--task3"]
    for split in splits:
        if t3:
            results.setdefault(split, {})["task3"] = task3(split)
        else:
            results[split] = {**analyze(split), **({"task3": results[split]["task3"]} if "task3" in results.get(split, {}) else {})}
    json.dump(results, open(path, "w"), indent=2)
    print(json.dumps({s: results[s] for s in splits}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or ["val"])
