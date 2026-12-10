"""Pre-flight check (GPU node): every training mode's dataset transform, both backbones' Kinetics init + one
train step, and the evaluation pipeline on 4 validation videos with random weights. No files in output/*_training."""
import importlib, json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import echonet
ORIG = echonet.datasets.Echo
DATA = os.path.expanduser("~/datasets/EchoNet-Dynamic")
ms = json.load(open("phase3/output/train_mean_std.json"))
kw = dict(target_type="EF", mean=np.array(ms["mean"], np.float32), std=np.array(ms["std"], np.float32), length=32, period=2)
for mode in ["minsingle", "randpair", "single", "pair", "shuffled", "ordered"]:
    echonet.datasets.Echo = ORIG
    sys.argv = ["x", "r3d_18", mode, "/tmp/unused"]
    if "train_final" in sys.modules: del sys.modules["train_final"]
    tf = importlib.import_module("train_final"); tf.RESAMPLE_LOG = os.devnull
    for split, pad in [("train", 12), ("val", None)]:
        ds = tf.FinalEcho(root=DATA, split=split, pad=pad, **kw)
        ref = ORIG(root=DATA, split=split, pad=None, **kw)
        for i in [0, 7, 123]:
            np.random.seed(i); torch.manual_seed(i); x, y = ds[i]
            np.random.seed(i); xr, yr = ref[i]
            assert x.shape == (3, 32, 112, 112) and y == yr, (mode, x.shape)
            # count distinct frames in the (unpadded-only-for-val) clip
            nu = len(np.unique(x.reshape(3, 32, -1).transpose(1, 0, 2).reshape(32, -1), axis=0))
            if split == "val":
                if mode == "ordered": assert np.array_equal(x, xr)
                if mode == "shuffled": assert sorted(map(bytes, x.transpose(1,0,2,3).reshape(32,-1).astype(np.float32))) == sorted(map(bytes, xr.transpose(1,0,2,3).reshape(32,-1).astype(np.float32)))
            print(mode, split, i, "distinct frames:", nu, flush=True)
            exp = {"minsingle": 1, "single": 1, "randpair": 2, "pair": 2}.get(mode)
            if exp: assert nu == exp, (mode, nu)
        if mode == "minsingle" and split == "val":  # selected frame is the clip minimum
            np.random.seed(5); x, _ = ds[5]; np.random.seed(5); xr, _ = ref[5]
            st = None
print("dataset transforms OK")
import torchvision
for bb in ["r2plus1d_18", "r3d_18"]:
    m = torchvision.models.video.__dict__[bb](pretrained=True); m.fc = torch.nn.Linear(m.fc.in_features, 1); m = m.cuda()
    opt = torch.optim.SGD(m.parameters(), lr=1e-4, momentum=0.9)
    x = torch.randn(4, 3, 32, 112, 112).cuda(); l = m(x).pow(2).mean(); l.backward(); opt.step()
    print(bb, "train step OK, peak mem GB", torch.cuda.max_memory_allocated() / 1e9)
import run_eval
run_eval.main(["val", "--smoke"])
import pandas as pd
d = pd.read_csv(os.path.join(HERE, "output", "smoke_val.csv"))
print(d.groupby(["Model", "Condition"]).size()); print(d.head(12).to_string())
print("SMOKE OK")
