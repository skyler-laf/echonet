"""Phase 1, Task 1: frozen LV segmentation on every frame of the VAL and TEST videos.

Writes phase1/output/{split}_size.csv with columns
    Filename,Frame,Size,ComputerSmall
using the same model, normalization and systole detection as Phase 0
(trace_segmentation.py / echonet.utils.segmentation).
"""
import os
import sys

import numpy as np
import pandas as pd
import scipy.signal
import torch
import torchvision
import tqdm

import echonet

DATA_DIR = os.path.expanduser("~/datasets/EchoNet-Dynamic")
WEIGHTS = "deeplabv3_resnet50_random.pt"
OUT_DIR = "phase1/output"

# Normalization values from the EchoNet training set (same as Phase 0)
MEAN = np.array([32.374207, 32.527596, 32.82678], dtype=np.float32)
STD = np.array([49.558495, 49.65591, 49.97534], dtype=np.float32)


def detect_systole(size):
    # Same systole detection used by EchoNet
    trim_min = sorted(size)[round(len(size) ** 0.05)]
    trim_max = sorted(size)[round(len(size) ** 0.95)]
    trim_range = trim_max - trim_min
    return set(scipy.signal.find_peaks(-size, distance=20, prominence=(0.50 * trim_range))[0])


def main(splits):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    model = torchvision.models.segmentation.deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=False)
    model.classifier[-1] = torch.nn.Conv2d(model.classifier[-1].in_channels, 1,
                                           kernel_size=model.classifier[-1].kernel_size)
    model = torch.nn.DataParallel(model)
    model.to(device)
    checkpoint = torch.load(WEIGHTS, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    filelist = pd.read_csv(os.path.join(DATA_DIR, "FileList.csv"))
    os.makedirs(OUT_DIR, exist_ok=True)

    for split in splits:
        names = filelist.loc[filelist["Split"].str.upper() == split.upper(), "FileName"].tolist()
        # Only videos the frozen Phase 0 EF model produced predictions for
        predicted = set(pd.read_csv("output/full_training/{}_predictions.csv".format(split), header=None, usecols=[0])[0])
        names = [n for n in names if (n if n.endswith(".avi") else n + ".avi") in predicted]
        out_path = os.path.join(OUT_DIR, "{}_size.csv".format(split))
        print(split, len(names), "videos ->", out_path, flush=True)

        with open(out_path, "w") as g, torch.no_grad():
            g.write("Filename,Frame,Size,ComputerSmall\n")
            for name in tqdm.tqdm(names, mininterval=30):
                fname = name if name.endswith(".avi") else name + ".avi"
                video = echonet.utils.loadvideo(os.path.join(DATA_DIR, "Videos", fname)).astype(np.float32)
                video = (video - MEAN.reshape(3, 1, 1, 1)) / STD.reshape(3, 1, 1, 1)
                x = torch.from_numpy(video.transpose(1, 0, 2, 3))

                logit = np.concatenate([model(x[i:i + 64].to(device))["out"].cpu().numpy()
                                        for i in range(0, x.shape[0], 64)])[:, 0]
                size = (logit > 0).sum((1, 2))
                systole = detect_systole(size)

                for frame, s in enumerate(size):
                    g.write("{},{},{},{}\n".format(fname, frame, int(s), 1 if frame in systole else 0))


if __name__ == "__main__":
    main(sys.argv[1:] or ["val", "test"])
