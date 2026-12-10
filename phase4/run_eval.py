"""Phase 4 evaluation: the two new models on the SAME fixed Phase 3 clips (phase3/common.py).

Usage: python phase4/run_eval.py val [test]

  Single{s}: Task 1 model; one of the clip's 32 source frames (fixed by seed s, video, clip) repeated 32 times.
  Pair{s}:   Task 2 model; max-area and min-area source frames (frozen Phase 1 segmentation), each x16,
             positions permuted with the fixed Phase 3 shuffle permutation for seed s.

Writes phase4/output/{split}_clip_predictions.csv: Filename, Clip, Start, Condition, Pred, Frames (selected positions).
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

OUT_DIR = "phase4/output"
SEEDS = common.SHUFFLE_SEEDS
MODELS = {"Single": "output/single_state_training/best.pt", "Pair": "output/extreme_pair_training/best.pt"}


def single_pos(seed, fname, clip):
    return int(np.random.default_rng([seed, zlib.crc32(fname.encode()), clip, 4]).integers(common.FRAMES))


def condition_indices(cond, fname, clip, area):
    seed = int(cond[-1])
    if cond.startswith("Single"):
        return np.full(common.FRAMES, single_pos(seed, fname, clip))
    imax, imin = int(np.argmax(area)), int(np.argmin(area))  # first occurrence on ties (as in training)
    assert area[imax] > area[imin], (fname, clip)
    return np.repeat([imax, imin], common.FRAMES // 2)[common.shuffle_perm(seed, fname, clip)]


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
                idx = condition_indices(cond, f, k, area)
                assert len(idx) == common.FRAMES and len(np.unique(idx)) == (1 if cond.startswith("Single") else 2)
                X.append(clip[:, idx])
                meta.append((f, k, int(s), cond, " ".join(map(str, np.unique(idx)))))
        return torch.from_numpy(np.stack(X)), meta


def main(splits):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT_DIR, exist_ok=True)
    ms = json.load(open(os.path.join(common.OUT_DIR, "train_mean_std.json")))  # Phase 0 normalization
    mean, std = np.array(ms["mean"], np.float32), np.array(ms["std"], np.float32)
    models = {m: common.load_frozen(p, device) for m, p in MODELS.items()}
    for split in splits:
        pop, area = common.population(split)
        elig = pop[pop["Excluded"].isna()]
        print(split, len(elig), "eligible videos (Phase 3 population)", flush=True)
        rows = []
        for m, model in models.items():
            conds = ["{}{}".format(m, s) for s in SEEDS]
            loader = torch.utils.data.DataLoader(ClipSet(elig, area, mean, std, conds), batch_size=None,
                                                 num_workers=4, pin_memory=(device.type == "cuda"))
            with torch.no_grad():
                for X, meta in tqdm.tqdm(loader, mininterval=60):
                    X = X.to(device, non_blocking=True)
                    pred = torch.cat([model(X[j:j + 9]) for j in range(0, len(X), 9)]).view(-1).cpu().numpy()
                    for (f, k, s, cond, fr), p in zip(meta, pred):
                        rows.append(dict(Filename=f, Clip=k, Start=s, Condition=cond, Pred=float(p), Frames=fr))
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "{}_clip_predictions.csv".format(split)), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["val"])
