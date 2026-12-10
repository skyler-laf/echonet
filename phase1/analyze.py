"""Phase 1, Tasks 1-3: beat reliability analysis and EF aggregation baselines.

Inputs (all from frozen Phase 0 models):
    phase1/output/{val,test}_size.csv           per-frame LV area + detected systole (segment_lv.py)
    output/full_training/{val,test}_predictions.csv   EF prediction for every clip start (period 2, 32 frames)
    ~/datasets/EchoNet-Dynamic/FileList.csv     ground-truth EF

Beat definition follows scripts/beat_by_beat_analysis.R: for each detected systole frame s,
the beat EF is the clip prediction starting at max(s - 32, 0) (dropped if no such clip exists).
"""
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats

DATA_DIR = os.path.expanduser("~/datasets/EchoNet-Dynamic")
PRED_DIR = "output/full_training"
OUT_DIR = "phase1/output"
RNG = np.random.default_rng(0)


# --------------------------------------------------
# Task 1: beat-level predictions and LV motion features
# --------------------------------------------------
def irregularity(area):
    # Mean absolute second difference of the max-normalized LV area curve
    a = area / area.max()
    return float(np.abs(np.diff(a, 2)).mean()) if len(a) >= 3 else np.nan


def build_beats(split):
    size = pd.read_csv(os.path.join(OUT_DIR, "{}_size.csv".format(split)))
    pred = pd.read_csv(os.path.join(PRED_DIR, "{}_predictions.csv".format(split)), header=None,
                       names=["Filename", "Start", "EF"])
    filelist = pd.read_csv(os.path.join(DATA_DIR, "FileList.csv"))
    filelist["Filename"] = filelist["FileName"].map(lambda f: f if f.endswith(".avi") else f + ".avi")
    filelist = filelist[filelist["Split"].str.upper() == split.upper()].set_index("Filename")
    # Videos without any Phase 0 EF prediction (e.g. non-112x112 videos) are excluded and reported separately
    excluded = [f for f in filelist.index if f not in set(pred["Filename"])]
    print(split, "excluded (no Phase 0 prediction):", excluded)
    filelist = filelist.drop(excluded)

    clip_pred = {k: dict(zip(g["Start"], g["EF"])) for k, g in pred.groupby("Filename")}
    curves = {k: g.sort_values("Frame") for k, g in size.groupby("Filename")}

    videos, beats = [], []
    for fname, row in filelist.iterrows():
        clips = clip_pred.get(fname, {})
        curve = curves.get(fname)
        area = curve["Size"].to_numpy().astype(float) if curve is not None else np.zeros(0)
        systole = np.flatnonzero(curve["ComputerSmall"].to_numpy() == 1) if curve is not None else []

        n = 0
        for k, s in enumerate(systole):
            start = max(s - 32, 0)
            if start not in clips:
                continue
            # Beat window: ED (max area) before and after this systole, bounded by neighbouring systoles
            lo = systole[k - 1] if k > 0 else 0
            hi = systole[k + 1] if k + 1 < len(systole) else len(area) - 1
            ed0 = lo + int(np.argmax(area[lo:s + 1]))
            ed1 = s + int(np.argmax(area[s:hi + 1]))
            window = area[ed0:ed1 + 1]
            beats.append(dict(Filename=fname, Systole=int(s), EF=clips[start], ED0=ed0, ED1=ed1,
                              Duration=ed1 - ed0,
                              AreaChange=(window.max() - window.min()) / window.max() if window.max() > 0 else np.nan,
                              Irregularity=irregularity(window)))
            n += 1

        videos.append(dict(Filename=fname, TrueEF=row["EF"], NumBeats=n,
                           FinalEF=np.mean(list(clips.values())) if clips else np.nan))

    videos = pd.DataFrame(videos).set_index("Filename")
    beats = pd.DataFrame(beats)
    g = beats.groupby("Filename")
    beats["EFDev"] = (beats["EF"] - g["EF"].transform("median")).abs()
    beats["DurDev"] = (beats["Duration"] - g["Duration"].transform("median")).abs()
    return videos, beats, curves


# --------------------------------------------------
# Task 3: aggregation methods
# --------------------------------------------------
def agg_mean(b, **_):
    return b["EF"].mean()


def agg_median(b, **_):
    return b["EF"].median()


def agg_trimmed(b, **_):
    ef = np.sort(b["EF"].to_numpy())
    return ef[1:-1].mean() if len(ef) >= 5 else ef.mean()


def weighted(b, w):
    if not np.all(np.isfinite(w)) or w.sum() <= 0:
        return b["EF"].mean()  # fallback: ordinary mean
    return float(np.sum(w * b["EF"]) / w.sum())


def agg_ef_consistency(b, tau, **_):
    # w = exp(-|EF_i - median EF| / tau)
    return weighted(b, np.exp(-b["EFDev"].to_numpy() / tau))


def agg_lv_quality(b, tau, lam, irr_ref, **_):
    # q_i = DurDev_i / median duration + lam * Irregularity_i / irr_ref ; w = exp(-q_i / tau)
    if len(b) < 2:
        return b["EF"].mean()
    q = b["DurDev"].to_numpy() / b["Duration"].median() + lam * b["Irregularity"].to_numpy() / irr_ref
    return weighted(b, np.exp(-q / tau))


METHODS = [("Mean (baseline)", agg_mean), ("Median", agg_median), ("Trimmed mean", agg_trimmed),
           ("EF-consistency weighted mean", agg_ef_consistency), ("LV-quality weighted mean", agg_lv_quality)]


def predict(videos, beats, fn, **kw):
    return beats.groupby("Filename").apply(lambda b: fn(b, **kw)).reindex(videos.index)


def mae(p, y):
    return float(np.nanmean(np.abs(p - y)))


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


# --------------------------------------------------
# Plots
# --------------------------------------------------
def plot_example(path, title, curve, vbeats, video):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(curve["Frame"], curve["Size"], color="k", lw=1)
    for _, b in vbeats.iterrows():
        ax.axvspan(b["ED0"], b["ED1"], color="tab:blue", alpha=0.08)
        ax.axvline(b["Systole"], color="tab:red", ls="--", lw=1)
        ax.annotate("{:.1f}".format(b["EF"]), (b["Systole"], curve["Size"].iloc[b["Systole"]]),
                    textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="tab:red")
    ax.set_xlabel("Frame")
    ax.set_ylabel("LV area (pixels)")
    ax.set_title("{}\n{} | beat EFs: {} | final EF {:.1f} | true EF {:.1f}".format(
        title, video.name, ", ".join("{:.1f}".format(e) for e in vbeats["EF"]),
        vbeats["EF"].mean(), video["TrueEF"]), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    results = {}
    data = {s: build_beats(s) for s in ["val", "test"]}

    # ---- Task 1A: dataset summary
    results["summary"] = {}
    for split, (videos, beats, _) in data.items():
        n = videos["NumBeats"]
        results["summary"][split] = dict(total=len(n), ge1=int((n >= 1).sum()), ge2=int((n >= 2).sum()),
                                         none=int((n == 0).sum()), mean_beats=float(n.mean()))
        beats.to_csv(os.path.join(OUT_DIR, "{}_beats.csv".format(split)), index=False)

    # ---- Task 2: video-level indicators (validation)
    def video_indicators(videos, beats):
        g = beats.groupby("Filename")
        ind = pd.DataFrame({"Disagreement": g["EF"].std(ddof=1), "MeanEFDev": g["EFDev"].mean(),
                            "MeanDurDev": g["DurDev"].mean(), "MeanAreaChange": g["AreaChange"].mean(),
                            "MeanIrregularity": g["Irregularity"].mean(), "BeatMeanEF": g["EF"].mean()})
        ind = ind.join(videos)
        ind["AbsErr"] = (ind["BeatMeanEF"] - ind["TrueEF"]).abs()
        return ind

    vval, bval, cval = data["val"]
    ind = video_indicators(vval, bval)
    multi = ind[ind["NumBeats"] >= 2]
    single = ind[ind["NumBeats"] == 1]
    results["single_beat_val"] = dict(n=len(single), mae=mae(single["BeatMeanEF"], single["TrueEF"]))
    results["spearman"] = {}
    for col in ["Disagreement", "MeanEFDev", "MeanDurDev", "MeanAreaChange", "MeanIrregularity"]:
        d = multi[[col, "AbsErr"]].dropna()
        rho, p = scipy.stats.spearmanr(d[col], d["AbsErr"])
        results["spearman"][col] = dict(rho=float(rho), p=float(p), n=len(d))

    q, edges = pd.qcut(multi["Disagreement"], 4, labels=False, retbins=True)
    results["quartile_edges_val"] = edges.tolist()
    results["quartiles_val"] = [dict(n=int((q == i).sum()), mae=float(multi.loc[q == i, "AbsErr"].mean()))
                                for i in range(4)]

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.scatter(multi["Disagreement"], multi["AbsErr"], s=6, alpha=0.5, color="k")
    ax.set_xlabel("Beat-EF disagreement (SD, EF %)")
    ax.set_ylabel("Absolute EF error (EF %)")
    ax.set_title("Validation (n={}), Spearman ρ={:.2f}".format(len(multi), results["spearman"]["Disagreement"]["rho"]),
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "scatter_disagreement_vs_error.png"), dpi=150)
    plt.close(fig)

    # ---- Task 1B: three validation examples
    cand = multi[multi["NumBeats"] >= 3]
    examples = {"low_disagreement": cand["Disagreement"].idxmin(),
                "high_disagreement": cand["Disagreement"].idxmax(),
                "irregular_area": cand["MeanIrregularity"].idxmax()}
    results["examples"] = {}
    for key, fname in examples.items():
        vb = bval[bval["Filename"] == fname]
        plot_example(os.path.join(OUT_DIR, "example_{}.png".format(key)), key.replace("_", " ").title(),
                     cval[fname], vb, vval.loc[fname])
        results["examples"][key] = dict(file=fname, beat_ef=[round(e, 1) for e in vb["EF"]],
                                        final_ef=float(vb["EF"].mean()), all_clip_ef=float(vval.loc[fname, "FinalEF"]),
                                        true_ef=float(vval.loc[fname, "TrueEF"]),
                                        disagreement=float(ind.loc[fname, "Disagreement"]),
                                        irregularity=float(ind.loc[fname, "MeanIrregularity"]))

    # ---- Task 3: hyperparameters chosen on validation only
    eligible_val = vval[vval["NumBeats"] >= 1]
    irr_ref = float(bval["Irregularity"].median())
    taus = [0.5, 1, 2, 3, 5, 8, 12, 20]
    grid_ef = {t: mae(predict(eligible_val, bval, agg_ef_consistency, tau=t), eligible_val["TrueEF"]) for t in taus}
    tau_ef = min(grid_ef, key=grid_ef.get)
    grid_lv = {(t, l): mae(predict(eligible_val, bval, agg_lv_quality, tau=t, lam=l, irr_ref=irr_ref),
                           eligible_val["TrueEF"])
               for t, l in itertools.product([0.1, 0.25, 0.5, 1, 2, 5], [0, 0.25, 0.5, 1, 2])}
    tau_lv, lam_lv = min(grid_lv, key=grid_lv.get)
    params = {"EF-consistency weighted mean": dict(tau=tau_ef),
              "LV-quality weighted mean": dict(tau=tau_lv, lam=lam_lv, irr_ref=irr_ref)}
    results["hyperparameters"] = dict(ef_consistency_tau=tau_ef, lv_tau=tau_lv, lv_lambda=lam_lv, irr_ref=irr_ref,
                                      grid_ef={str(k): v for k, v in grid_ef.items()},
                                      grid_lv={str(k): v for k, v in grid_lv.items()})

    preds = {}
    for split, (videos, beats, _) in data.items():
        elig = videos[videos["NumBeats"] >= 1]
        preds[split] = pd.DataFrame({name: predict(elig, beats, fn, **params.get(name, {})) for name, fn in METHODS})
        preds[split]["TrueEF"] = elig["TrueEF"]
        preds[split]["AllClipEF"] = elig["FinalEF"]
        y = elig["TrueEF"]
        results[split] = {name: dict(n=int(preds[split][name].notna().sum()), mae=mae(preds[split][name], y),
                                     rmse=rmse(preds[split][name], y)) for name, _ in METHODS}
        results[split]["phase0_all_clips_same_videos"] = dict(mae=mae(elig["FinalEF"], y), rmse=rmse(elig["FinalEF"], y))
        none = videos[videos["NumBeats"] == 0]
        results[split]["no_beat_videos"] = dict(n=len(none), no_prediction=int(none["FinalEF"].isna().sum()),
                                                all_clip_mae=mae(none["FinalEF"], none["TrueEF"])
                                                if none["FinalEF"].notna().any() else None)
        preds[split].to_csv(os.path.join(OUT_DIR, "{}_aggregated_predictions.csv".format(split)))

    # Selected method = best validation MAE among the non-baseline methods
    selected = min([m for m, _ in METHODS[1:]], key=lambda m: results["val"][m]["mae"])
    results["selected_method"] = selected

    # ---- Task 3C: difficult-video analysis on test, thresholds fixed from validation
    vtest, btest, _ = data["test"]
    dis_test = btest.groupby("Filename")["EF"].std(ddof=1)
    pt = preds["test"]
    err_base = (pt["Mean (baseline)"] - pt["TrueEF"]).abs()
    err_sel = (pt[selected] - pt["TrueEF"]).abs()
    high = dis_test.reindex(pt.index) > edges[3]  # single-beat videos (NaN) fall into "other"
    results["difficult"] = {
        "high": dict(n=int(high.sum()), base=float(err_base[high].mean()), sel=float(err_sel[high].mean())),
        "other": dict(n=int((~high).sum()), base=float(err_base[~high].mean()), sel=float(err_sel[~high].mean())),
    }

    def boot(diff, B=10000):
        idx = RNG.integers(0, len(diff), (B, len(diff)))
        s = diff[idx].mean(1)
        return float(diff.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

    d = (err_sel - err_base).to_numpy()
    results["bootstrap_all"] = boot(d)
    results["bootstrap_high"] = boot(d[high.to_numpy()])

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results.items() if k != "hyperparameters"}, indent=2))
    print("hyperparameters:", {k: v for k, v in results["hyperparameters"].items() if not k.startswith("grid")})


if __name__ == "__main__":
    main()
