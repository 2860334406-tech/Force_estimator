"""Deterministic EXP-079 B2 Actor. It accepts the exact published SMP checkpoint."""
from hashlib import file_digest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from g1_shoulder_estimator import ACTOR_SHA256


class MirrorContextLinear(nn.Linear):
    """Keep the original 128D affine operation and separate 2D route projection."""

    def __init__(self):
        super().__init__(128,512)
        self.context_weight = nn.Parameter(torch.zeros((512,2)))

    def forward(self,x):
        return (F.linear(x[...,:128].contiguous(),self.weight,self.bias)
                + F.linear(x[...,128:].contiguous(),self.context_weight))


class Exp079Actor(nn.Module):
    def __init__(self, checkpoint: Path | str):
        super().__init__()
        p = Path(checkpoint)
        if not p.is_file():
            raise FileNotFoundError(f'Provide the original EXP-079 B2 policy.pt: {p}')
        with p.open('rb') as f:
            if file_digest(f,'sha256').hexdigest()!=ACTOR_SHA256:
                raise ValueError('Wrong checkpoint digest or Git LFS pointer. See policy/README.md.')
        record = torch.load(p,map_location='cpu',weights_only=True)
        if record['iter']!=10999:
            raise ValueError('Expected final EXP-079 B2 iteration 10999')
        state = record['actor_state_dict']
        self.register_buffer('mean96',state['obs_normalizer._mean'][:,:96].clone())
        self.register_buffer('std96',state['obs_normalizer._std'][:,:96].clone())
        self.mlp = nn.Sequential(MirrorContextLinear(),nn.ELU(),nn.Linear(512,256),nn.ELU(),
                                  nn.Linear(256,128),nn.ELU(),nn.Linear(128,29))
        self.mlp.load_state_dict({k.removeprefix('mlp.'):v for k,v in state.items()
                                  if k.startswith('mlp.')},strict=True)
        self.eval().requires_grad_(False)

    def forward(self, obs):
        if obs.ndim!=2 or obs.shape[1]!=130:
            raise ValueError('Expected [B,130]: original raw body96, force history32, mirror route2')
        x = (obs[:,:96]-self.mean96)/(self.std96+1e-2)
        return self.mlp(torch.cat((x,obs[:,96:]),dim=-1))
