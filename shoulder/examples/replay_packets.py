"""Read a real simulation feature fixture and stream the released estimator."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from g1_shoulder_estimator import ShoulderEstimator

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=ArgumentParser()
    parser.add_argument('--input',type=Path,default=ROOT/'fixtures'/'shoulder_ball_015.npz')
    parser.add_argument('--weights',type=Path,default=ROOT/'weights'/'g1_shoulder_exp079.pt')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    est=ShoulderEstimator(args.weights,device=args.device)
    with np.load(args.input,allow_pickle=False) as src:
        x=src['body_5ms']
    y=np.stack([est.step(p[None]).cpu().numpy()[0] for p in x])
    print(f'frames {len(y)}, shape {y.shape}, contact frames {int(y[:,0].sum())}, '
          f'route active {int((y[:,8:].sum(-1)>0.).sum())}')
    if args.out is not None:
        np.save(args.out,y)


if __name__=='__main__':
    main()
