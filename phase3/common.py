"""Phase 3 shared definitions: fixed clips, input conditions, model loading.

A clip is the Phase 0 input format: 32 frames, sampling period 2, so a clip starting at
source frame s covers frames s, s+2, ..., s+62. Phase 0 `{split}_predictions.csv` row
(filename, s) is the frozen-model prediction for exactly that clip.

Every condition is an index array of length 32 into the 32 clip frames (positions 0..31).
"""
import os
import zlib

import numpy as np
import pandas as pd
import torch
import torchvision

DATA_DIR = os.path.expanduser("~/datasets/EchoNet-Dynamic")
PRED_DIR = "output/full_training"
SHUF_DIR = "output/shuffled_training"  # Task 3 shuffle-trained model
PHASE1_DIR = "phase1/output"
OUT_DIR = "phase3/output"

FRAMES, PERIOD, N_CLIPS = 32, 2, 3
SPAN = (FRAMES - 1) * PERIOD + 1  # 63 source frames covered by one clip
SHUFFLE_SEEDS = [0, 1, 2]

ORDER_CONDITIONS = ["Original", "Reverse"] + ["Shuffle{}".format(s) for s in SHUFFLE_SEEDS]
COVERAGE_CONDITIONS = ["Wide", "ED", "ES"]
CONDITIONS = ORDER_CONDITIONS + COVERAGE_CONDITIONS


def clip_starts(n_frames):
    """Beginning, middle and end start positions (fixed; never chosen using EF or error).
    Returns None when the video is too short for a 32-frame / period-2 clip without padding."""
    n_starts = n_frames - SPAN + 1
    if n_starts < 1:
        return None
    return [0, (n_starts - 1) // 2, n_starts - 1]


def shuffle_perm(seed, fname, clip):
    """Fixed permutation for (seed, video, clip); identical in every run and in Task 3 evaluation."""
    rng = np.random.default_rng([seed, zlib.crc32(fname.encode()), clip])
    return rng.permutation(FRAMES)


def condition_indices(cond, fname, clip, area):
    """area: LV area of the 32 clip frames (chronological). Returns positions 0..31 (length 32)."""
    if cond == "Original":
        return np.arange(FRAMES)
    if cond == "Reverse":
        return np.arange(FRAMES)[::-1].copy()
    if cond.startswith("Shuffle"):
        return shuffle_perm(int(cond[len("Shuffle"):]), fname, clip)
    if cond == "Wide":
        sel = np.arange(0, FRAMES, 2)
    elif cond == "ED":
        sel = np.sort(np.argsort(-area, kind="stable")[:FRAMES // 2])  # 16 largest LV areas
    elif cond == "ES":
        sel = np.sort(np.argsort(area, kind="stable")[:FRAMES // 2])   # 16 smallest LV areas
    else:
        raise ValueError(cond)
    return np.repeat(sel, 2)  # chronological, each selected frame twice consecutively


def range_ratio(idx, area):
    total = area.max() - area.min()
    sel = area[np.unique(idx)]
    return (sel.max() - sel.min()) / total if total > 0 else np.nan


def load_lv_area(split):
    """{filename: per-frame LV area array} from the frozen Phase 1 segmentation."""
    df = pd.read_csv(os.path.join(PHASE1_DIR, "{}_size.csv".format(split)))
    return {f: g.sort_values("Frame")["Size"].to_numpy(np.float64) for f, g in df.groupby("Filename")}


def population(split):
    """Video table for a split: TrueEF, NumFrames, Starts (None if ineligible), ExclusionReason."""
    fl = pd.read_csv(os.path.join(DATA_DIR, "FileList.csv"))
    fl = fl[fl["Split"].str.upper() == split.upper()].copy()
    fl["Filename"] = [f if f.endswith(".avi") else f + ".avi" for f in fl["FileName"]]
    fl = fl.set_index("Filename")
    fl = fl[fl["EF"].notna()]
    phase0 = set(pd.read_csv(os.path.join(PRED_DIR, "{}_predictions.csv".format(split)), header=None)[0])
    area = load_lv_area(split)
    rows = []
    for f, r in fl.iterrows():
        reason, starts, n = None, None, int(r["NumberOfFrames"])
        if f not in phase0:
            reason = "not in Phase 0 predictions"
        elif f not in area or len(area[f]) != n or not np.all(np.isfinite(area[f])):
            reason = "missing LV area data"
        else:
            starts = clip_starts(n)
            if starts is None:
                reason = "shorter than one 32x2 clip"
        rows.append(dict(Filename=f, TrueEF=float(r["EF"]), NumFrames=n, Starts=starts, Excluded=reason))
    return pd.DataFrame(rows).set_index("Filename"), area


def build_model(device):
    try:
        model = torchvision.models.video.r2plus1d_18(weights=None)
    except TypeError:
        model = torchvision.models.video.r2plus1d_18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    return model.to(device)


def load_frozen(path, device):
    model = build_model(device)
    sd = torch.load(path, map_location=device, weights_only=False)["state_dict"]  # own Phase 0 checkpoint
    model.load_state_dict({k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()})
    return model.eval()


def train_mean_std():
    """Phase 0 normalization: Phase 0 seeded numpy with 0 and then drew 128 training videos."""
    import echonet
    np.random.seed(0)
    return echonet.utils.get_mean_and_std(echonet.datasets.Echo(root=DATA_DIR, split="train"))
