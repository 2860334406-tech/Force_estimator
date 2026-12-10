"""Smoke-test CPU wiring with the upstream policy, not a motion evaluation."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from g1_shoulder_estimator import ShoulderEstimator
from policy.actor import Exp079Actor

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=ArgumentParser()
    p.add_argument('--policy',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    est=ShoulderEstimator(ROOT/'weights'/'g1_shoulder_exp079.pt')
    actor=Exp079Actor(args.policy)
    with np.load(ROOT/'fixtures'/'shoulder_ball_015.npz',allow_pickle=False) as f:
        samples=f['body_5ms']
    with torch.inference_mode():
        for features in samples:
            est.step(features[None])
            # Only the wiring is under test. Real closed loop must use the
            # native EXP-079 96D observation instead of this placeholder.
            a=est.actor_input(torch.zeros(1,96))
            cmd=actor(a)
            assert torch.isfinite(cmd).all()
    print(f'frames {len(samples)}, actor_input {tuple(a.shape)}, action {tuple(cmd.shape)}')


if __name__=='__main__':
    main()
