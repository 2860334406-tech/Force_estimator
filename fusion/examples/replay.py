"""Replay three independent simulated streams and verify the recorded A100 output."""
from pathlib import Path

import numpy as np
import torch

from g1_fused_estimator import FusedEstimator

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(2)
    with np.load(ROOT / "fixtures/chest_shoulders.npz") as demo:
        packets = demo["body_5ms"]
        expected = torch.from_numpy(demo["expected10"])
    estimator = FusedEstimator(ROOT / "weights/V2-F-head.pt", batch_size=len(packets))
    output = torch.stack([estimator.step(packet) for packet in packets.swapaxes(0, 1)], dim=1)
    # 12 ticks to fill the TCN, then three full earlier latents for the force head.
    actual = output[:, 14:]
    torch.testing.assert_close(actual[..., [0, 8, 9]], expected[..., [0, 8, 9]], rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
    print("Verified A100 replay", tuple(actual.shape))
    for stream, values in zip(("chest", "left front", "right front"), actual, strict=True):
        force = values[:, 1] * estimator.weight_N
        print(f"{stream}: {int(values[:, 0].sum())} contact ticks, max {force.max():.3f} N")


if __name__ == "__main__":
    main()
