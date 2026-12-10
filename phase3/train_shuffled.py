"""Phase 3, Task 3: train R(2+1)D-18 on frame-shuffled clips with the exact Phase 0 procedure.

Identical to `echonet video` as run by train_echonet.sh (Kinetics init, 45 epochs, batch 4, lr 1e-4,
step 15, seed 0, pad=12, random 32x2 clips), except that every clip returned by the dataset has its
32 frames randomly permuted (a fresh permutation each time it is loaded). Validation clips are shuffled
the same way, so checkpoint selection uses the model's own input format.

The built-in test-time evaluation is skipped; final evaluation uses the fixed Task 1 clips and fixed
shuffle seeds (phase3/run_eval.py --task3).
"""
import os
import sys

import torch

import echonet


class ShuffledEcho(echonet.datasets.Echo):
    def __getitem__(self, index):
        video, target = super().__getitem__(index)
        # torch RNG (seeded per DataLoader worker and epoch) so permutations differ across workers/epochs;
        # numpy's RNG is not reseeded in workers. Using torch also leaves Phase 0's numpy stream unchanged.
        perm = torch.randperm(video.shape[1]).numpy()
        return video[:, perm], target


echonet.datasets.Echo = ShuffledEcho  # video.run looks this up at call time

# video.run resumes from checkpoint.pt with a bare torch.load; torch>=2.6 defaults to weights_only=True,
# which rejects the numpy scalars stored in our own checkpoints. Only our own files are loaded here.
_torch_load = torch.load
torch.load = lambda *a, **k: _torch_load(*a, **{"weights_only": False, **k})

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "output/shuffled_training"
    echonet.utils.video.run.callback(
        data_dir=os.path.expanduser("~/datasets/EchoNet-Dynamic"),
        output=out, task="EF", model_name="r2plus1d_18", pretrained=True, weights=None, run_test=False,
        num_epochs=45, lr=1e-4, weight_decay=1e-4, lr_step_period=15, frames=32, period=2,
        num_train_patients=None, num_workers=2, batch_size=4, device=None, seed=0)
