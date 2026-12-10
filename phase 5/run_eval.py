"""Phase 5 evaluation (no training): the existing Phase 4 Single-state repeated checkpoint
(output/single_state_training/best.pt) on the SAME fixed Phase 3 clips, with the single frame chosen
by the frozen-segmentation LV area instead of at random.

  MaxArea: the clip's maximum-LV-area source frame repeated 32 times
  MinArea: the clip's minimum-LV-area source frame repeated 32 times
  (np.argmax / np.argmin -> first occurrence on ties, exactly as the Phase 4 extreme-pair construction)

Validation only: also re-evaluates Single0 (the Phase 4 random-frame condition, seed 0) as a check that
loading, preprocessing and normalization reproduce the saved Phase 4 predictions.

Usage: python "phase 5/run_eval.py" val [test]
Writes phase 5/output/{split}_clip_predictions.csv: Filename, Clip, Start, Condition, Pred, Frame, Area, AreaMin, AreaMax
"""
import json
import os
import sys
import zlib

import numpy as np
import pandas as pd
import torch
import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "phase3"))
import common  # noqa: E402
import echonet  # noqa: E402

OUT_DIR = os.path.join(HERE, "output")
CHECKPOINT = "output/single_state_training/best.pt"


def single_pos(seed, fname, clip):  # identical to phase4/run_eval.py
    return int(np.random.default_rng([seed, zlib.crc32(fname.encode()), clip, 4]).integers(common.FRAMES))


def frame_pos(cond, fname, clip, area):
    if cond == "MaxArea":
        return int(np.argmax(area))
    if cond == "MinArea":
        return int(np.argmin(area))
    if cond == "Single0":
        return single_pos(0, fname, clip)
    raise ValueError(cond)


class ClipSet(torch.utils.data.Dataset):
    def __init__(self, pop, area, mean, std, conditions):
        self.pop, self.area, self.conditions = pop, area, conditions
        self.mean, self.std = mean.reshape(3, 1, 1, 1), std.reshape(3, 1, 1, 1)
        self.fnames = list(pop.index)

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, i):
        f = self.fnames[i]
        video = echonet.utils.loadvideo(os.path.join(common.DATA_DIR, "Videos", f)).astype(np.float32)
        assert video.shape[1] == self.pop.loc[f, "NumFrames"], f
        video = (video - self.mean) / self.std
        X, meta = [], []
        for k, s in enumerate(self.pop.loc[f, "Starts"]):
            src = s + common.PERIOD * np.arange(common.FRAMES)
            clip, area = video[:, src], self.area[f][src]
            for cond in self.conditions:
                p = frame_pos(cond, f, k, area)
                idx = np.full(common.FRAMES, p)
                assert len(idx) == common.FRAMES and len(np.unique(idx)) == 1
                X.append(clip[:, idx])
                meta.append((f, k, int(s), cond, p, float(area[p]), float(area.min()), float(area.max())))
        return torch.from_numpy(np.stack(X)), meta


def main(splits):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT_DIR, exist_ok=True)
    ms = json.load(open(os.path.join(common.OUT_DIR, "train_mean_std.json")))  # Phase 0 normalization
    mean, std = np.array(ms["mean"], np.float32), np.array(ms["std"], np.float32)
    model = common.load_frozen(CHECKPOINT, device)
    for split in splits:
        pop, area = common.population(split)
        elig = pop[pop["Excluded"].isna()]
        print(split, len(elig), "eligible videos;", int(pop["Excluded"].notna().sum()), "excluded", flush=True)
        conds = ["MaxArea", "MinArea"] + (["Single0"] if split == "val" else [])
        loader = torch.utils.data.DataLoader(ClipSet(elig, area, mean, std, conds), batch_size=None,
                                             num_workers=4, pin_memory=(device.type == "cuda"))
        rows = []
        with torch.no_grad():
            for X, meta in tqdm.tqdm(loader, mininterval=60):
                X = X.to(device, non_blocking=True)
                pred = torch.cat([model(X[j:j + 9]) for j in range(0, len(X), 9)]).view(-1).cpu().numpy()
                for (f, k, s, cond, fr, a, amin, amax), p in zip(meta, pred):
                    rows.append(dict(Filename=f, Clip=k, Start=s, Condition=cond, Pred=float(p), Frame=fr,
                                     Area=a, AreaMin=amin, AreaMax=amax))
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "{}_clip_predictions.csv".format(split)), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["val"])
