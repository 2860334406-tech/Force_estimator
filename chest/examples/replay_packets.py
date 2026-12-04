"""Replay one real simulation feature fixture or another saved 139D sequence."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from g1_chest_estimator import ChestEstimator

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = ArgumentParser()
    p.add_argument("--weights", type=Path, default=ROOT/"weights/g1_chest_native8_20261204.pt")
    p.add_argument("--input", type=Path, default=ROOT/"fixtures/c_chest_push.npz")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = ChestEstimator(args.weights, device=args.device)
    with np.load(args.input, allow_pickle=False) as f:
        x = f["packets_5ms"]
    if x.ndim != 3 or x.shape[1:] != (4, 139):
        raise ValueError("NPZ key packets_5ms must be [T,4,139]")
    rows = np.stack([model.step(q[None]).cpu().numpy()[0] for q in x])
    hit = np.flatnonzero(rows[:, 0] > .5)
    print("frames", len(rows), "contact_frames", len(hit), "shape", rows.shape)
    if len(hit):
        i = int(hit[0])
        print("first_contact_tick", i, "native_8d", rows[i].tolist())
        print("interface_normal_force_N", float(rows[i, 1] * model.weight_N))
    if args.out:
        np.save(args.out, rows)


if __name__ == "__main__":
    main()
