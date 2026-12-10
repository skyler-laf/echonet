"""Final EMBC evaluation: the six new models on the SAME fixed Phase 3-5 clips (phase3/common.py population,
three fixed 32-frame / period-2 clips per video, Phase 0 normalisation).

Usage (repo root): python "final experiment plan/run_eval.py" val [test] [--smoke]

Conditions (model key -> evaluation conditions):
  R2_MinSingle : MinSingle      clip's minimum-area frame (np.argmin, first on ties) x32 (deterministic)
  R2_RandPair  : RandPair{s}    two distinct source frames fixed by (seed s, video, clip), each x16, positions
                                permuted with the fixed Phase 3 shuffle permutation for seed s
  R3_Single    : Single{s}      identical frame choice to phase4/run_eval.py
  R3_Pair      : Pair{s}        identical to phase4/run_eval.py (max/min area, Phase 3 permutation for seed s)
  R3_Shuffled  : Shuffle{s}     identical to phase3 Task 3 evaluation (common.shuffle_perm)
  R3_Ordered   : Original       chronological clip
Seeds s = 0, 1, 2 (fixed; none chosen on results).

Writes final experiment plan/output/{split}_clip_predictions.csv:
  Model, Filename, Clip, Start, Condition, Pred, Frames (unique selected positions)
--smoke: random-initialised models on 4 videos, written to output/smoke_{split}.csv (pipeline check only).
"""
import json
import os
import sys
import zlib

import numpy as np
import pandas as pd
import torch
import torchvision
import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "phase3"))
import common  # noqa: E402
import echonet  # noqa: E402

OUT_DIR = os.path.join(HERE, "output")
SEEDS = common.SHUFFLE_SEEDS
F = common.FRAMES
MODELS = {  # key: (backbone, checkpoint dir, condition prefix, seeded?)
    "R2_MinSingle": ("r2plus1d_18", "output/r2p1_minsingle_training", "MinSingle", False),
    "R2_RandPair": ("r2plus1d_18", "output/r2p1_randpair_training", "RandPair", True),
    "R3_Single": ("r3d_18", "output/r3d_single_training", "Single", True),
    "R3_Pair": ("r3d_18", "output/r3d_pair_training", "Pair", True),
    "R3_Shuffled": ("r3d_18", "output/r3d_shuffled_training", "Shuffle", True),
    "R3_Ordered": ("r3d_18", "output/r3d_ordered_training", "Original", False),
}


def conditions(key):
    _, _, pre, seeded = MODELS[key]
    return ["{}{}".format(pre, s) for s in SEEDS] if seeded else [pre]


def single_pos(seed, fname, clip):  # identical to phase4/run_eval.py
    return int(np.random.default_rng([seed, zlib.crc32(fname.encode()), clip, 4]).integers(F))


def randpair_pos(seed, fname, clip):
    return np.random.default_rng([seed, zlib.crc32(fname.encode()), clip, 5]).choice(F, 2, replace=False)


def condition_indices(cond, fname, clip, area):
    if cond == "Original":
        return np.arange(F)
    if cond == "MinSingle":
        return np.full(F, int(np.argmin(area)))
    seed = int(cond[-1])
    if cond.startswith("Shuffle"):
        return common.shuffle_perm(seed, fname, clip)
    if cond.startswith("Single"):
        return np.full(F, single_pos(seed, fname, clip))
    if cond.startswith("RandPair"):
        a, b = randpair_pos(seed, fname, clip)
        return np.repeat([int(a), int(b)], F // 2)[common.shuffle_perm(seed, fname, clip)]
    if cond.startswith("Pair"):
        imax, imin = int(np.argmax(area)), int(np.argmin(area))
        assert area[imax] > area[imin], (fname, clip)
        return np.repeat([imax, imin], F // 2)[common.shuffle_perm(seed, fname, clip)]
    raise ValueError(cond)


N_UNIQUE = {"Original": F, "Shuffle": F, "MinSingle": 1, "Single": 1, "RandPair": 2, "Pair": 2}


class ClipSet(torch.utils.data.Dataset):
    def __init__(self, pop, area, mean, std, conds):
        self.pop, self.area, self.conds = pop, area, conds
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
            src = s + common.PERIOD * np.arange(F)
            clip, area = video[:, src], self.area[f][src]
            for cond in self.conds:
                idx = condition_indices(cond, f, k, area)
                pre = cond.rstrip("012") if cond[-1].isdigit() else cond
                assert len(idx) == F and len(np.unique(idx)) == N_UNIQUE[pre], (cond, f, k)
                X.append(clip[:, idx])
                meta.append((f, k, int(s), cond, " ".join(map(str, np.unique(idx))) if N_UNIQUE[pre] < F else "all"))
        return torch.from_numpy(np.stack(X)), meta


def load_model(backbone, ckpt_dir, device, smoke):
    model = torchvision.models.video.__dict__[backbone](weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    if not smoke:
        sd = torch.load(os.path.join(ckpt_dir, "best.pt"), map_location=device, weights_only=False)["state_dict"]
        model.load_state_dict({k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()})
    return model.to(device).eval()


def main(args):
    smoke = "--smoke" in args
    splits = [a for a in args if not a.startswith("--")] or ["val"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT_DIR, exist_ok=True)
    ms = json.load(open(os.path.join(common.OUT_DIR, "train_mean_std.json")))  # Phase 0 normalisation
    mean, std = np.array(ms["mean"], np.float32), np.array(ms["std"], np.float32)
    for split in splits:
        pop, area = common.population(split)
        elig = pop[pop["Excluded"].isna()]
        if smoke:
            elig = elig.iloc[:4]
        print(split, len(elig), "eligible videos (Phase 3 population)", flush=True)
        rows = []
        for key, (bb, d, _, _) in MODELS.items():
            model = load_model(bb, d, device, smoke)
            loader = torch.utils.data.DataLoader(ClipSet(elig, area, mean, std, conditions(key)), batch_size=None,
                                                 num_workers=4, pin_memory=(device.type == "cuda"))
            with torch.no_grad():
                for X, meta in tqdm.tqdm(loader, mininterval=60, desc=key):
                    X = X.to(device, non_blocking=True)
                    pred = torch.cat([model(X[j:j + 9]) for j in range(0, len(X), 9)]).view(-1).cpu().numpy()
                    for (f, k, s, cond, fr), p in zip(meta, pred):
                        rows.append(dict(Model=key, Filename=f, Clip=k, Start=s, Condition=cond, Pred=float(p),
                                         Frames=fr))
            del model
        name = "smoke_{}.csv" if smoke else "{}_clip_predictions.csv"
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, name.format(split)), index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
