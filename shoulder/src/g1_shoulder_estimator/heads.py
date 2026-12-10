"""Force and two-bit mirror-route heads, and the offline 10D teacher."""
import torch
from torch import nn
from torch.nn import functional as F

from .force_head import ForceHead, T1

WEIGHT_N = 327.07660302000005
FORCE_UNIT_N = 10.
CLIP = .4


class BallForceHead(ForceHead):
    def amplitude_n(self, raw):
        return FORCE_UNIT_N * F.softplus(raw)


class RouteT1(T1):
    """Encode a same-tick native 8D packet and two route bits into the shared 16D."""
    def __init__(self):
        super().__init__(WEIGHT_N)
        self.scale=torch.cat((self.scale,torch.ones(2)))
        self.scale[1]=FORCE_UNIT_N/WEIGHT_N
        self.linear=nn.Linear(10,16)
        self.net[0]=nn.Linear(10,64)

    def load_force_only(self,state):
        initial=dict(state)
        initial['scale']=self.scale.clone()
        for name in ('linear.weight','net.0.weight'):
            initial[name]=F.pad(initial[name],(0,2))
        self.load_state_dict(initial,strict=True)


class RouteHead(nn.Module):
    """Emit one of three valid route codes, with two bits at the Actor boundary."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,3))

    def forward(self,z):
        return self.net(z)

    @staticmethod
    def decode(logits):
        mode=logits.argmax(-1)
        return torch.stack((mode==1,mode==2),dim=-1).to(logits.dtype)


def build(device='cpu'):
    return (RouteT1().to(device),BallForceHead(WEIGHT_N,CLIP).to(device),RouteHead().to(device))
