"""Phase 2, Tasks 1-3: video-level EF reliability and failure detection.

Inputs (all from frozen Phase 0 models / saved Phase 1 outputs; nothing is retrained):
    output/full_training/{val,test}_predictions.csv   EF prediction for every clip start (period 2, 32 frames)
    phase1/output/{val,test}_beats.csv                beat-aligned EF predictions + LV area change per beat
    ~/datasets/EchoNet-Dynamic/FileList.csv           ground-truth EF (labels and evaluation only)

The fixed EF estimate is the original Phase 0 all-clip mean. Its clips are the same ones used for
all-clip disagreement, so both come from one table.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = os.path.expanduser("~/datasets/EchoNet-Dynamic")
PRED_DIR = "output/full_training"
PHASE1_DIR = "phase1/output"
OUT_DIR = "phase2/output"
SEED = 0
RNG = np.random.default_rng(SEED)

C_GRID = [0.1, 1, 10]
TARGETS = {"err5": 5, "err10": 10}
MODELS = {
    "Predicted-EF-only": ["PredEF"],
    "Disagreement-only": ["ClipSD", "BeatSD"],
    "LV-motion-only": ["AreaChange"],
    "Combined": ["PredEF", "ClipSD", "BeatSD", "AreaChange", "NumBeats", "NumClips"],
}
COVERAGES = [1.0, 0.9, 0.8, 0.7]


# --------------------------------------------------
# Task 1: video-level features and failure labels
# --------------------------------------------------
def build_features(split):
    pred = pd.read_csv(os.path.join(PRED_DIR, "{}_predictions.csv".format(split)), header=None,
                       names=["Filename", "Start", "EF"])
    beats = pd.read_csv(os.path.join(PHASE1_DIR, "{}_beats.csv".format(split)))
    filelist = pd.read_csv(os.path.join(DATA_DIR, "FileList.csv"))
    filelist["Filename"] = filelist["FileName"].map(lambda f: f if f.endswith(".avi") else f + ".avi")
    filelist = filelist[filelist["Split"].str.upper() == split.upper()].set_index("Filename")

    clips = pred.groupby("Filename")["EF"]
    b = beats.groupby("Filename")
    # Features use only model outputs; std is NaN (undefined) for a single clip / beat, never zero
    df = pd.DataFrame({"PredEF": clips.mean(), "ClipSD": clips.std(ddof=1), "NumClips": clips.size()})
    df = df.join(pd.DataFrame({"BeatSD": b["EF"].std(ddof=1), "AreaChange": b["AreaChange"].mean(),
                               "NumBeats": b.size()}))
    df["NumBeats"] = df["NumBeats"].fillna(0).astype(int)

    missing = [f for f in filelist.index if f not in df.index]
    df = df.join(filelist["EF"].rename("TrueEF"), how="inner")
    df["AbsErr"] = (df["PredEF"] - df["TrueEF"]).abs()
    for name, thr in TARGETS.items():
        df[name] = (df["AbsErr"] > thr).astype(int)
    return df, missing


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def auroc(y, s):
    # Undefined when only one outcome class is present
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None


def auprc(y, s):
    return float(average_precision_score(y, s)) if y.sum() > 0 else None


def make_detector(C):
    # Median imputation + missingness indicators, fitted on the detector-training subset only
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=5000))


def fig_to(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    results = {}
    data, missing = {}, {}
    for split in ["val", "test"]:
        data[split], missing[split] = build_features(split)
        data[split].to_csv(os.path.join(OUT_DIR, "{}_features.csv".format(split)))
    results["missing_prediction"] = missing

    # ---- Task 1A: dataset and failure summary
    results["summary"] = {}
    for split, df in data.items():
        results["summary"][split] = dict(
            n=len(df), err5=int(df["err5"].sum()), err10=int(df["err10"].sum()),
            single_or_no_beat=int((df["NumBeats"] < 2).sum()), no_beat=int((df["NumBeats"] == 0).sum()),
            single_clip=int((df["NumClips"] < 2).sum()), mae=float(df["AbsErr"].mean()))

    # ---- Task 1B: feature association (validation only)
    val, test = data["val"], data["test"]
    # Score direction fixed a priori: higher = riskier, except LV area change (weaker contraction = riskier, Phase 1)
    directions = {"ClipSD": 1, "BeatSD": 1, "AreaChange": -1, "NumBeats": 1}
    results["association"] = {}
    for col, sign in directions.items():
        d = val[[col, "AbsErr", "err5"]].dropna()
        rho, p = scipy.stats.spearmanr(d[col], d["AbsErr"])
        results["association"][col] = dict(rho=float(rho), p=float(p), n=len(d),
                                            auroc=auroc(d["err5"], sign * d[col]), sign=sign)

    # Does all-clip disagreement add information beyond beat disagreement?
    d = val[["ClipSD", "BeatSD", "AbsErr"]].dropna()
    r = d.rank()
    rho_cb = scipy.stats.spearmanr(d["ClipSD"], d["BeatSD"])[0]
    resid = lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b)
    partial = scipy.stats.pearsonr(resid(r["ClipSD"], r["BeatSD"]), resid(r["AbsErr"], r["BeatSD"]))
    results["clip_vs_beat"] = dict(spearman_clip_beat=float(rho_cb), partial_rho=float(partial[0]),
                                   partial_p=float(partial[1]), n=len(d))

    plt.figure(figsize=(4.5, 4))
    plt.scatter(val["ClipSD"], val["AbsErr"], s=6, alpha=0.5, color="k")
    plt.xlabel("All-clip EF disagreement (SD, EF %)")
    plt.ylabel("Absolute EF error (EF %)")
    plt.title("Validation (n={}), Spearman ρ={:.2f}".format(len(val), results["association"]["ClipSD"]["rho"]),
              fontsize=9)
    fig_to(os.path.join(OUT_DIR, "scatter_clip_disagreement_vs_error.png"))

    # ---- Task 2: detectors, 70/30 development split of validation (stratified by error > 5)
    dev_tr, dev_va = train_test_split(val.index, test_size=0.3, random_state=SEED, stratify=val["err5"])
    tr, va = val.loc[dev_tr], val.loc[dev_va]
    results["dev_split"] = dict(train=len(tr), val=len(va), train_err5=int(tr["err5"].sum()),
                                val_err5=int(va["err5"].sum()), train_err10=int(tr["err10"].sum()),
                                val_err10=int(va["err10"].sum()))

    detectors, results["detector_val"] = {}, {}
    for target in TARGETS:
        results["detector_val"][target] = {}
        for model, feats in MODELS.items():
            grid = {}
            for C in C_GRID:
                det = make_detector(C).fit(tr[feats], tr[target])
                grid[C] = dict(det=det, s=det.predict_proba(va[feats])[:, 1])
            # First C with the best detector-validation AUROC (grid is ordered from strongest regularization)
            best = max(C_GRID, key=lambda C: auroc(va[target], grid[C]["s"]))
            detectors[target, model] = grid[best]["det"]
            results["detector_val"][target][model] = dict(
                C=best, auroc=auroc(va[target], grid[best]["s"]), auprc=auprc(va[target], grid[best]["s"]),
                grid={str(C): auroc(va[target], g["s"]) for C, g in grid.items()})
        results["detector_val"][target]["prevalence"] = float(va[target].mean())

    # ---- Task 2B: final test evaluation of the fixed detectors
    risk = pd.DataFrame(index=test.index)
    results["test"] = {}
    for target in TARGETS:
        results["test"][target] = {"prevalence": float(test[target].mean())}
        for model, feats in MODELS.items():
            s = detectors[target, model].predict_proba(test[feats])[:, 1]
            risk["{}|{}".format(target, model)] = s
            results["test"][target][model] = dict(auroc=auroc(test[target], s), auprc=auprc(test[target], s))
    risk.join(test[["TrueEF", "PredEF", "AbsErr", "err5", "err10"]]).to_csv(os.path.join(OUT_DIR, "test_risk.csv"))

    plt.figure(figsize=(4.5, 4))
    for model in MODELS:
        fpr, tpr, _ = roc_curve(test["err5"], risk["err5|" + model])
        plt.plot(fpr, tpr, label="{} ({:.3f})".format(model, results["test"]["err5"][model]["auroc"]))
    plt.plot([0, 1], [0, 1], color="0.6", ls="--", lw=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Test ROC, error > 5 (n={})".format(len(test)), fontsize=9)
    plt.legend(fontsize=7, title="AUROC", title_fontsize=7)
    fig_to(os.path.join(OUT_DIR, "test_roc_err5.png"))

    plt.figure(figsize=(4.5, 4))
    for model in MODELS:
        prec, rec, _ = precision_recall_curve(test["err5"], risk["err5|" + model])
        plt.plot(rec, prec, label="{} ({:.3f})".format(model, results["test"]["err5"][model]["auprc"]))
    plt.axhline(test["err5"].mean(), color="0.6", ls="--", lw=1, label="Prevalence ({:.3f})".format(test["err5"].mean()))
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Test precision-recall, error > 5 (n={})".format(len(test)), fontsize=9)
    plt.legend(fontsize=7, title="AUPRC", title_fontsize=7)
    fig_to(os.path.join(OUT_DIR, "test_pr_err5.png"))

    # Paired bootstrap of AUROC(Combined) - AUROC(EF-only) on test, resampling videos
    y = test["err5"].to_numpy()
    sc, se = risk["err5|Combined"].to_numpy(), risk["err5|Predicted-EF-only"].to_numpy()
    diffs = []
    for _ in range(10000):
        i = RNG.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            diffs.append(roc_auc_score(y[i], sc[i]) - roc_auc_score(y[i], se[i]))
    results["bootstrap_auroc_diff"] = dict(diff=float(roc_auc_score(y, sc) - roc_auc_score(y, se)),
                                           lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)),
                                           B=len(diffs))

    # ---- Task 3A: risk-coverage (selective prediction) on test
    results["coverage"] = {}
    curves = {}
    for model in ["Combined", "Predicted-EF-only"]:
        order = np.argsort(risk["err5|" + model].to_numpy(), kind="stable")  # lowest risk first
        err, fail = test["AbsErr"].to_numpy()[order], test["err5"].to_numpy()[order]
        results["coverage"][model] = {}
        for c in COVERAGES:
            k = int(round(c * len(order)))
            results["coverage"][model][str(c)] = dict(n=k, mae=float(err[:k].mean()), err5_rate=float(fail[:k].mean()),
                                                      err5_n=int(fail[:k].sum()))
        cov = np.arange(1, len(order) + 1) / len(order)
        curves[model] = (cov, np.cumsum(err) / np.arange(1, len(order) + 1))

    plt.figure(figsize=(4.5, 4))
    for model, (cov, m) in curves.items():
        sel = cov >= 0.5
        plt.plot(cov[sel] * 100, m[sel], label=model)
    for c in COVERAGES:
        plt.axvline(c * 100, color="0.85", lw=0.8, zorder=0)
    plt.gca().invert_xaxis()
    plt.xlabel("Coverage (% of test videos retained)")
    plt.ylabel("Retained-video MAE (EF %)")
    plt.title("Test risk-coverage (n={})".format(len(test)), fontsize=9)
    plt.legend(fontsize=8)
    fig_to(os.path.join(OUT_DIR, "test_risk_coverage.png"))

    # ---- Task 3B: EF subgroups (ground-truth EF used only for grouping)
    groups = {"EF < 40%": test["TrueEF"] < 40,
              "EF 40-49%": (test["TrueEF"] >= 40) & (test["TrueEF"] < 50),
              "EF >= 50%": test["TrueEF"] >= 50}
    results["subgroups"] = {}
    for g, m in groups.items():
        yt = test.loc[m, "err5"]
        results["subgroups"][g] = dict(n=int(m.sum()), n_fail=int(yt.sum()), prevalence=float(yt.mean()),
                                       ef_only=auroc(yt, risk.loc[m, "err5|Predicted-EF-only"]),
                                       combined=auroc(yt, risk.loc[m, "err5|Combined"]))

    # Learned coefficients of the fixed combined error > 5 detector (standardized scale)
    det = detectors["err5", "Combined"]
    names = det[0].get_feature_names_out(MODELS["Combined"]).tolist()
    results["combined_err5_coef"] = dict(zip(names, det[-1].coef_[0].round(4).tolist()))

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
