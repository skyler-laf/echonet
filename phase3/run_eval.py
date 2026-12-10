"""Phase 3, Tasks 1-2: frozen Phase 0 EF model on fixed clips under order / coverage conditions.

Usage: python phase3/run_eval.py val [test]
       python phase3/run_eval.py --task3 val test   # shuffle-trained model, fixed Shuffle seeds only

Writes phase3/output/{split}_clip_predictions.csv with one row per (video, clip, condition):
    Filename, Clip, Start, Condition, Pred, RangeRatio, Phase0Pred
Preprocessing is the Phase 0 pipeline (training-set mean/std normalization, no padding needed
because only videos long enough for an unpadded 32x2 clip are eligible).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import echonet  # noqa: E402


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
            src = s + common.PERIOD * np.arange(common.FRAMES)  # source frame of each clip position
            clip, area = video[:, src], self.area[f][src]
            for cond in self.conditions:
                idx = common.condition_indices(cond, f, k, area)
                assert len(idx) == common.FRAMES
                if cond in common.ORDER_CONDITIONS:  # same 32 source frames, only order changes
                    assert np.array_equal(np.sort(idx), np.arange(common.FRAMES)), (f, k, cond)
                else:  # 16 distinct frames, each twice consecutively, chronological
                    u = idx[::2]
                    assert len(np.unique(u)) == 16 and np.array_equal(idx[1::2], u) and np.all(np.diff(u) > 0)
                X.append(clip[:, idx])
                meta.append((f, int(k), int(s), cond, float(common.range_ratio(idx, area))))
        return torch.from_numpy(np.stack(X)), meta


def main(splits, task3=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(common.OUT_DIR, exist_ok=True)
    ms_path = os.path.join(common.OUT_DIR, "train_mean_std.json")
    if os.path.exists(ms_path):
        ms = json.load(open(ms_path))
        mean, std = np.array(ms["mean"], np.float32), np.array(ms["std"], np.float32)
    else:
        mean, std = common.train_mean_std()
        json.dump(dict(mean=mean.tolist(), std=std.tolist()), open(ms_path, "w"))
    print("Device", device, "mean", mean, "std", std, flush=True)

    ckpt = os.path.join(common.SHUF_DIR if task3 else common.PRED_DIR, "best.pt")
    model = common.load_frozen(ckpt, device)
    conditions = ["Shuffle{}".format(s) for s in common.SHUFFLE_SEEDS] if task3 else common.CONDITIONS
    tag = "_task3" if task3 else ""
    print("Checkpoint", ckpt, "conditions", conditions, flush=True)

    for split in splits:
        pop, area = common.population(split)
        if not task3:
            pop.drop(columns="Starts").to_csv(os.path.join(common.OUT_DIR, "{}_population.csv".format(split)))
        elig = pop[pop["Excluded"].isna()]
        print(split, len(pop), "valid-EF videos,", len(elig), "eligible", flush=True)
        p0 = pd.read_csv(os.path.join(common.PRED_DIR, "{}_predictions.csv".format(split)), header=None,
                         names=["Filename", "Start", "Pred"]).set_index(["Filename", "Start"])["Pred"]

        loader = torch.utils.data.DataLoader(ClipSet(elig, area, mean, std, conditions), batch_size=None,
                                             num_workers=4, pin_memory=(device.type == "cuda"))
        rows = []
        with torch.no_grad():
            for X, meta in tqdm.tqdm(loader, mininterval=30):
                X = X.to(device, non_blocking=True)
                pred = torch.cat([model(X[j:j + 12]) for j in range(0, len(X), 12)]).view(-1).cpu().numpy()
                for (f, k, s, cond, rr), p in zip(meta, pred):
                    rows.append(dict(Filename=f, Clip=k, Start=s, Condition=cond, Pred=float(p), RangeRatio=rr,
                                     Phase0Pred=float(p0[f, s]) if cond == "Original" and not task3 else np.nan))
        out = pd.DataFrame(rows)
        out.to_csv(os.path.join(common.OUT_DIR, "{}{}_clip_predictions.csv".format(split, tag)), index=False)
        if task3:
            continue
        o = out[out["Condition"] == "Original"]
        d = (o["Pred"] - o["Phase0Pred"]).abs()
        print(split, "Original vs Phase 0 checkpoint predictions: max |diff| {:.4f}, mean {:.4f}".format(d.max(), d.mean()),
              flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    task3 = "--task3" in args
    args = [a for a in args if a != "--task3"]
    main(args or ["val"], task3=task3)
