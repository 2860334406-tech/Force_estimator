"""Only the TCN is fitted. The public output is a single unstructured 16D vector."""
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

class DirectTCN(nn.Module):
 def __init__(self,core_mean,core_scale,ext_mean,ext_scale):
  super().__init__()
  for k,x in [('core_mean',core_mean),('core_scale',core_scale),('ext_mean',ext_mean),('ext_scale',ext_scale)]:
   self.register_buffer(k,x.clone())
  self.project=nn.Conv1d(210,64,1)
  self.blocks=nn.Sequential(*(Block(64,i) for i in (1,2,4,8)))
  self.head=nn.Linear(64,16)
 def assemble(self,w):
  assert w.ndim==3 and w.shape[1:]==(20,139)
  v,c,e,g,dg=pre(w);keep=v[...,None]
  c=((c-self.core_mean)/self.core_scale)*keep
  e=((e-self.ext_mean)/self.ext_scale)*keep
  c[:,0,64:128]=0.
  e[:,0,3:]=0.
  return torch.cat((c,keep,e,torch.tanh(g/.030)*keep,torch.tanh(dg/.008)),-1)
 def forward(self,w):
  x=self.assemble(w)
  h=self.blocks(F.silu(self.project(x.transpose(1,2))))
  return self.head(h[:,:,-1])
