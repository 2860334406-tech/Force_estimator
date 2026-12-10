"""Smoke-test estimator → native 8D history → EXP-022 Actor on CPU."""

from pathlib import Path

import numpy as np
import torch

from g1_chest_estimator import ChestEstimator
from policy.actor import Exp022Actor

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    estimator = ChestEstimator(ROOT / "weights/g1_chest_native8_20261204.pt")
    actor = Exp022Actor()
    with np.load(ROOT / "fixtures/c_chest_push.npz", allow_pickle=False) as fixture:
        packets = fixture["packets_5ms"]

    # The replay fixture contains estimator features only. Use a dummy body observation
    # here to exercise the Actor input wiring, not to reproduce the recorded actions.
    body_obs = torch.zeros((1, 96))
    for packet in packets:
        estimator.step(packet[None])
        actor_obs = estimator.actor_input(body_obs)
        action = actor(actor_obs)
        if not torch.isfinite(action).all():
            raise RuntimeError("EXP-022 Actor returned a non-finite action")
    print(f"frames {len(packets)}, actor_input {tuple(actor_obs.shape)}, action {tuple(action.shape)}")


if __name__ == "__main__":
    main()
