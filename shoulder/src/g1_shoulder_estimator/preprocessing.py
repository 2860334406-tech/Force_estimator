"""Causal feature expansion and residual convolution block."""
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
 def __init__(self,w,d):
  super().__init__()
  self.pad=2*d
  self.conv=nn.Conv1d(w,w,3,dilation=d)
  self.norm=nn.LayerNorm(w)
 def forward(self,x):
  return x+F.silu(self.norm(self.conv(F.pad(x,(self.pad,0))).transpose(1,2))).transpose(1,2)

def pre(w):
 v=w[...,138]>0.
 state=w[...,:64]
 pair=v[...,1:]&v[...,:-1]
 d0=F.pad((state[...,1:,:]-state[...,:-1,:])*pair[...,None],(0,0,1,0))
 core=torch.cat((state,d0,w[...,64:122]),-1)
 ext=w[...,122:134]
 lev=ext[...,[5,10,11]]
 fh=torch.linalg.vector_norm(ext[...,6:8],dim=-1).clamp_min(15.)
 ex=torch.cat((ext,(lev/fh[...,None]).clamp(-.8,.8)),-1)
 gap=w[...,134:138]
 diff=F.pad((gap[...,1:,:]-gap[...,:-1,:])*pair[...,None],(0,0,1,0))
 return v,core,ex,gap,diff
