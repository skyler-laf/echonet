"""Phase 4, Task 2 prerequisite: frame-level LV area for every TRAIN video, using the SAME frozen
segmentation model, normalization and code path as Phase 1 (phase1/segment_lv.py). Not retrained.

Writes phase4/output/train_size.csv  (Filename,Frame,Size,ComputerSmall), same format as phase1/output/*_size.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import torchvision
import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase1"))
import segment_lv  # noqa: E402  (frozen model path, MEAN/STD, systole detection)
import echonet  # noqa: E402


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torchvision.models.segmentation.deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=False)
    model.classifier[-1] = torch.nn.Conv2d(model.classifier[-1].in_channels, 1,
                                           kernel_size=model.classifier[-1].kernel_size)
    model = torch.nn.DataParallel(model).to(device)
    model.load_state_dict(torch.load(segment_lv.WEIGHTS, map_location=device)["state_dict"])
    model.eval()

    fl = pd.read_csv(os.path.join(segment_lv.DATA_DIR, "FileList.csv"))
    names = [n if n.endswith(".avi") else n + ".avi" for n in fl.loc[fl["Split"].str.upper() == "TRAIN", "FileName"]]
    out_path = "phase4/output/train_size.csv"
    print("train", len(names), "videos ->", out_path, flush=True)
    mean, std = segment_lv.MEAN.reshape(3, 1, 1, 1), segment_lv.STD.reshape(3, 1, 1, 1)
    with open(out_path + ".tmp", "w") as g, torch.no_grad():
        g.write("Filename,Frame,Size,ComputerSmall\n")
        for fname in tqdm.tqdm(names, mininterval=60):
            video = echonet.utils.loadvideo(os.path.join(segment_lv.DATA_DIR, "Videos", fname)).astype(np.float32)
            x = torch.from_numpy(((video - mean) / std).transpose(1, 0, 2, 3))
            logit = np.concatenate([model(x[i:i + 64].to(device))["out"].cpu().numpy()
                                    for i in range(0, x.shape[0], 64)])[:, 0]
            size = (logit > 0).sum((1, 2))
            systole = segment_lv.detect_systole(size)
            for frame, s in enumerate(size):
                g.write("{},{},{},{}\n".format(fname, frame, int(s), 1 if frame in systole else 0))
    os.replace(out_path + ".tmp", out_path)


if __name__ == "__main__":
    main()
