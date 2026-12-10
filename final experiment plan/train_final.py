"""Final EMBC experiments: train one condition with the exact Phase 0 / Phase 3 / Phase 4 recipe.

Usage (from the repo root):
    python "final experiment plan/train_final.py" <backbone> <mode> <output_dir>

  backbone: r2plus1d_18 | r3d_18     (torchvision, Kinetics-400 initialisation)
  mode:
    minsingle  clip's minimum-predicted-LV-area source frame (np.argmin, first occurrence on ties)
               repeated 32 times                                       [Task 1, R(2+1)D-18]
    randpair   two distinct source frames drawn uniformly without replacement (no LV area), each x16,
               32 positions randomly permuted; fresh draw every load   [Task 2, R(2+1)D-18]
    single     one source frame drawn at random, repeated 32 times; fresh draw every load
               (identical to phase4/train_p4.py single)                [Task 3A, R3D-18]
    pair       max-area and min-area source frames each x16, positions permuted every load
               (identical to phase4/train_p4.py pair, incl. zero-range resampling)  [Task 3B]
    shuffled   all 32 frames, fresh random permutation every load
               (identical to phase3/train_shuffled.py)                 [Task 3C]
    ordered    unmodified chronological clip (identical to Phase 0 `echonet video`)  [Task 3D]

Recipe (all six runs): `echonet video` with Kinetics init, 45 epochs, batch 4, SGD momentum 0.9, lr 1e-4,
weight decay 1e-4, StepLR step 15 (gamma 0.1), seed 0, pad 12, random 32x2 training clips, checkpoint =
lowest validation loss. Validation clips get the same transform as training so checkpoint selection uses the
model's own input format. No test evaluation here. Clip start and spatial crop use exactly the same numpy
calls as echonet.datasets.Echo (Phase 0 numpy stream unchanged); frame selection uses torch's RNG.
Only real (unpadded) frames are eligible for selection. Resumes from checkpoint.pt after a time-limit kill.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

import echonet

BACKBONE, MODE = sys.argv[1], sys.argv[2]
assert BACKBONE in ("r2plus1d_18", "r3d_18"), BACKBONE
assert MODE in ("minsingle", "randpair", "single", "pair", "shuffled", "ordered"), MODE
FRAMES, PERIOD = 32, 2
AREA_FILES = {"TRAIN": "phase4/output/train_size.csv", "VAL": "phase1/output/val_size.csv"}
USES_AREA = MODE in ("minsingle", "pair")
RESAMPLE_LOG = None  # set in main


def load_areas(split):
    df = pd.read_csv(AREA_FILES[split])
    return {f: g.sort_values("Frame")["Size"].to_numpy(np.float64) for f, g in df.groupby("Filename")}


class FinalEcho(echonet.datasets.Echo):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        # Only the 32-frame EF datasets built by video.run are transformed; the mean/std estimate
        # (default length 16) passes through unchanged so normalisation equals Phase 0.
        self.active = self.length == FRAMES and self.target_type == ["EF"]
        self.area = load_areas(self.split) if (self.active and USES_AREA) else None

    def __getitem__(self, index):
        if not self.active or MODE == "ordered":
            return super().__getitem__(index)
        if MODE == "shuffled":  # exactly phase3/train_shuffled.py
            video, target = super().__getitem__(index)
            perm = torch.randperm(video.shape[1]).numpy()
            return video[:, perm], target

        fname = self.fnames[index]
        video = echonet.utils.loadvideo(os.path.join(self.root, "Videos", fname)).astype(np.float32)
        video -= self.mean.reshape(3, 1, 1, 1)
        video /= self.std.reshape(3, 1, 1, 1)
        c, f_real, h, w = video.shape
        length = min(FRAMES, self.max_length)
        if f_real < length * PERIOD:
            video = np.concatenate((video, np.zeros((c, length * PERIOD - f_real, h, w), video.dtype)), axis=1)
        f = video.shape[1]
        n_starts = f - (length - 1) * PERIOD
        start = int(np.random.choice(n_starts, 1)[0])  # same call as Echo
        target = np.float32(self.outcome[index][self.header.index("EF")])

        if MODE in ("single", "randpair", "minsingle"):
            src = start + PERIOD * np.arange(length)
            real = np.flatnonzero(src < f_real)  # positions 0..31 holding real frames
            if MODE == "single":
                idx = np.full(length, int(real[torch.randint(len(real), (1,)).item()]))
            elif MODE == "randpair":
                a, b = real[torch.randperm(len(real))[:2].numpy()]
                idx = np.repeat([int(a), int(b)], length // 2)[torch.randperm(length).numpy()]
            else:  # minsingle
                area = self.area[fname]
                assert len(area) == f_real, fname
                idx = np.full(length, int(real[np.argmin(area[src[real]])]))
        else:  # pair: exactly phase4/train_p4.py
            a = self.area[fname]
            assert len(a) == f_real, fname

            def rng_of(s):
                src = s + PERIOD * np.arange(length)
                real = src[src < f_real]
                return a[real].max() - a[real].min()

            if not rng_of(start) > 0:
                valid = [s for s in range(n_starts) if rng_of(s) > 0]
                with open(RESAMPLE_LOG, "a") as g:
                    g.write("{},{},{},{}\n".format(self.split, fname, start, len(valid)))
                if valid:
                    start = valid[torch.randint(len(valid), (1,)).item()]
            src = start + PERIOD * np.arange(length)
            n_real = int((src < f_real).sum())
            imax, imin = int(np.argmax(a[src[:n_real]])), int(np.argmin(a[src[:n_real]]))
            idx = np.repeat([imax, imin], length // 2)[torch.randperm(length).numpy()]
        clip = video[:, start + PERIOD * idx]

        if self.pad is not None:  # same spatial augmentation as Echo
            temp = np.zeros((c, length, h + 2 * self.pad, w + 2 * self.pad), dtype=clip.dtype)
            temp[:, :, self.pad:-self.pad, self.pad:-self.pad] = clip
            i, j = np.random.randint(0, 2 * self.pad, 2)
            clip = temp[:, :, i:(i + h), j:(j + w)]
        return clip, target


echonet.datasets.Echo = FinalEcho  # video.run looks this up at call time

_torch_load = torch.load  # resume of our own checkpoints (numpy scalars) under torch>=2.6
torch.load = lambda *a, **k: _torch_load(*a, **{"weights_only": False, **k})

if __name__ == "__main__":
    out = sys.argv[3]
    os.makedirs(out, exist_ok=True)
    RESAMPLE_LOG = os.path.abspath(os.path.join(out, "zero_range_resamples.csv"))
    echonet.utils.video.run.callback(
        data_dir=os.path.expanduser("~/datasets/EchoNet-Dynamic"),
        output=out, task="EF", model_name=BACKBONE, pretrained=True, weights=None, run_test=False,
        num_epochs=45, lr=1e-4, weight_decay=1e-4, lr_step_period=15, frames=FRAMES, period=PERIOD,
        num_train_patients=None, num_workers=2, batch_size=4, device=None, seed=0)
