"""T1 true-8D encoder and a single causal head producing the final Actor packet."""
import torch
from torch import nn
import torch.nn.functional as F

class T1(nn.Module):
 def __init__(self):
  super().__init__()
  self.register_buffer("scale",torch.tensor([1.,.024,1.,1.,1.,.20,.20,.20]))
  self.linear=nn.Linear(8,16)
  self.net=nn.Sequential(nn.Linear(8,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,16))
 def forward(self,y):
  assert y.shape[-1]==8
  x=y/self.scale
  return self.linear(x)+self.net(x)

class ForceHead(nn.Module):
 # Internal causal residual, three previous latent frames and the current frame.
 # The only public per-tick output is the native 8D packet.
 def __init__(self,force_floor,force_clip):
  super().__init__()
  self.force_floor=float(force_floor)
  self.force_clip=float(force_clip)
  self.linear=nn.Linear(16,9)
  self.net=nn.Sequential(nn.Linear(16,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,9))
  self.filter=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,9))
  with torch.no_grad():
   self.filter[-1].weight.zero_();self.filter[-1].bias.zero_()
 def raw(self,z):
  assert z.ndim==3 and z.shape[-1]==16
  prefix=F.pad(z,(0,0,3,0)).unfold(1,4,1).transpose(-1,-2).reshape(*z.shape[:2],64)
  bias=self.filter(prefix)
  # History is a causal correction, not a second EMA on the already-filtered labels.
  if self.training:
   use=(torch.rand(z.shape[0],1,1,device=z.device)>.15).to(z.dtype)
   bias=bias*use
  return self.linear(z)+self.net(z)+.20*bias
 def amplitude(self,x):
  return (self.force_floor+.024*F.softplus(x)).clamp_max(self.force_clip)
 def decode(self,q,soft_gradient=False):
  gate_score=q[...,0]
  geom_score=q[...,8]
  g=(gate_score>0).to(q.dtype);geo=(geom_score>0).to(q.dtype)
  if soft_gradient:
   r=gate_score.sigmoid();s=geom_score.sigmoid()
   g=g+(r-r.detach());geo=geo+(s-s.detach())
  amp=self.amplitude(q[...,1])
  direction=F.normalize(q[...,2:5],dim=-1,eps=1e-7)
  p=q[...,5:8]*.20
  geom=torch.cat((direction,p),-1)
  y=torch.cat((g[...,None],(amp*g)[...,None],geom*(g*geo)[...,None]),-1)
  return y,gate_score,geom_score,geom
 def forward(self,z):
  return self.decode(self.raw(z))[0]
 def step(self,z,state,reset=None):
  if reset is not None:state=state*~reset[:,None,None]
  w=torch.cat((state,z[:,None,:]),dim=1)
  y=self.forward(w)[:,-1]
  ns=w[:,1:]
  if reset is not None:y=y*~reset[:,None];ns=ns*~reset[:,None,None]
  return y,ns
