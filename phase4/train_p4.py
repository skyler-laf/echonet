"""Phase 4, Tasks 1-2: train R(2+1)D-18 with the exact Phase 0 / Phase 3 procedure on a modified input.

Usage: python phase4/train_p4.py single  output/single_state_training
       python phase4/train_p4.py pair    output/extreme_pair_training

Identical to phase3/train_shuffled.py (`echonet video`: Kinetics init, 45 epochs, batch 4, lr 1e-4, SGD,
step 15, seed 0, pad=12, random 32x2 clips, best-val-loss checkpoint), except for the frames inside each clip:

  single: one of the clip's 32 source frames is drawn at random and repeated 32 times (fresh draw every load).
  pair:   the clip's maximum-area and minimum-area frames (frozen-segmentation LV area) are each repeated
          16 times and the 32 positions are randomly permuted (fresh permutation every load).

Validation clips get the same transform, so checkpoint selection uses the model's own input format.
Clip start and spatial crop use exactly the same numpy calls as echonet.datasets.Echo, so Phase 0's numpy
random stream is unchanged; frame selection uses torch's RNG (as in Phase 3). Only real (unpadded) frames are
eligible for selection (38 training videos are shorter than 64 frames and are zero-padded by Echo).
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

import echonet

MODE = sys.argv[1]
assert MODE in ("single", "pair")
FRAMES, PERIOD = 32, 2
AREA_FILES = {"TRAIN": "phase4/output/train_size.csv", "VAL": "phase1/output/val_size.csv"}
RESAMPLE_LOG = None  # set in main


def load_areas(split):
    df = pd.read_csv(AREA_FILES[split])
    return {f: g.sort_values("Frame")["Size"].to_numpy(np.float64) for f, g in df.groupby("Filename")}


def pair_positions(area):
    """Positions (0..31) of the max-area and min-area frames (first occurrence on ties)."""
    return int(np.argmax(area)), int(np.argmin(area))


class P4Echo(echonet.datasets.Echo):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        # Only the 32-frame EF datasets built by video.run are transformed; the mean/std estimate
        # (default length 16, unnormalized) passes through unchanged so normalization equals Phase 0.
        self.active = self.length == FRAMES and self.target_type == ["EF"]
        self.area = load_areas(self.split) if (self.active and MODE == "pair") else None

    def __getitem__(self, index):
        if not self.active:
            return super().__getitem__(index)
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

        if MODE == "single":
            src = start + PERIOD * np.arange(length)
            real = np.flatnonzero(src < f_real)
            pos = int(real[torch.randint(len(real), (1,)).item()])
            idx = np.full(length, pos)
        else:
            a = self.area[fname]
            assert len(a) == f_real, fname

            def rng_of(s):
                src = s + PERIOD * np.arange(length)
                real = src[src < f_real]
                return a[real].max() - a[real].min()

            if not rng_of(start) > 0:  # invalid / zero LV-area range: resample another valid clip
                valid = [s for s in range(n_starts) if rng_of(s) > 0]
                with open(RESAMPLE_LOG, "a") as g:
                    g.write("{},{},{},{}\n".format(self.split, fname, start, len(valid)))
                if valid:
                    start = valid[torch.randint(len(valid), (1,)).item()]
            src = start + PERIOD * np.arange(length)
            n_real = int((src < f_real).sum())
            imax, imin = pair_positions(a[src[:n_real]])
            idx = np.repeat([imax, imin], length // 2)[torch.randperm(length).numpy()]
        clip = video[:, start + PERIOD * idx]

        if self.pad is not None:  # same spatial augmentation as Echo
            temp = np.zeros((c, length, h + 2 * self.pad, w + 2 * self.pad), dtype=clip.dtype)
            temp[:, :, self.pad:-self.pad, self.pad:-self.pad] = clip
            i, j = np.random.randint(0, 2 * self.pad, 2)
            clip = temp[:, :, i:(i + h), j:(j + w)]
        return clip, target


echonet.datasets.Echo = P4Echo  # video.run looks this up at call time

_torch_load = torch.load  # see phase3/train_shuffled.py (resume of our own checkpoints)
torch.load = lambda *a, **k: _torch_load(*a, **{"weights_only": False, **k})

if __name__ == "__main__":
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    RESAMPLE_LOG = os.path.abspath(os.path.join(out, "zero_range_resamples.csv"))
    echonet.utils.video.run.callback(
        data_dir=os.path.expanduser("~/datasets/EchoNet-Dynamic"),
        output=out, task="EF", model_name="r2plus1d_18", pretrained=True, weights=None, run_test=False,
        num_epochs=45, lr=1e-4, weight_decay=1e-4, lr_step_period=15, frames=FRAMES, period=PERIOD,
        num_train_patients=None, num_workers=2, batch_size=4, device=None, seed=0)
