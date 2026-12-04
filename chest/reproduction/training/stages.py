"""Three isolated fits on the existing TCN/T1/ForceHead. No Actor or network topology changes."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import hashlib,json,math,os,sys,time
import torch
from torch.nn import functional as F
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import align as a
from model import DirectTCN
from native8_model import ForceHead

GR=a.GR
STUDENT0='6e62a012126a833af9f63f46650905cc7f995e89c52809c5620b381d51e374c3'
Q=ROOT/'out'
BUCKET={'on':14,'first':14,'hold':10,'weak':9,'pre':9,'release':9,'off':8,'dry':14,'dry_hard':12,'off_hard':7,'on_hard':8}
BASE_ALLOC=sum(BUCKET.values())
def current_device():return a.DEV
def n(x):return float(x.detach())
def avg(x,m):return (x*m).sum()/m.sum().clamp_min(1)
def robust(x,b=.28):return F.smooth_l1_loss(x,torch.zeros_like(x),beta=b,reduction='none')
def save(p,d):
 t=p.with_suffix('.tmp');torch.save(d,t);os.replace(t,p)
def state(p):
 return torch.load(p,map_location=a.DEV,weights_only=True)
def build_student(s):
 m=DirectTCN(*(s[k] for k in ('core_mean','core_scale','ext_mean','ext_scale'))).to(a.DEV)
 m.load_state_dict(s,strict=True)
 return m
def clone_head(head,st=None):
 h=ForceHead(head.force_floor,head.force_clip).to(a.DEV)
 h.load_state_dict(head.state_dict() if st is None else st,strict=True)
 return h.eval()
def same(lhs,rhs):
 return len(lhs)==len(rhs) and all(k in rhs and torch.equal(x,rhs[k]) for k,x in lhs.items())

def later(mask,n=2):
 out=mask.clone()
 for d in range(1,n+1):
  out|=F.pad(mask[:,:-d],(d,0),value=False)
 return out
def earlier(mask,n=3):
 out=mask.clone()
 for d in range(1,n+1):
  out|=F.pad(mask[:,d:],(0,d),value=False)
 return out

class Source:
 def __init__(self,parts,T,conf):
  self.partmeta=[p.meta for p in parts]
  for key in ('x','y','v','pk','dry'):setattr(self,key,torch.cat([getattr(p,key) for p in parts]))
  self.cfg=conf
  self.weight=conf['weight_N']
  self.on=self.v&(self.y[...,0]>.5)
  self.off=self.v&~self.on
  self.first=self.on&~a.prev(self.on)
  self.end=self.off&a.prev(self.on)
  self.before=self.off&earlier(self.first,1)
  self.pre=self.off&earlier(self.first,4)&~self.dry[:,None]
  self.release=self.off&later(self.end,5)&~self.dry[:,None]
  self.dryframe=self.off&self.dry[:,None]
  self.geo=self.on&(self.y[...,2:5].norm(dim=-1)>.5)
  self.samples={'dry':self.dryframe,'wet_off':self.off&~self.dry[:,None]}
  sets=dict(on=self.on,first=self.first,hold=self.on&~self.first&(self.pk<1e-5),weak=self.on&(self.pk<=30),
       pre=self.pre,release=self.release,off=self.samples['wet_off'],dry=self.dryframe)
  self.pool={k:torch.nonzero(v) for k,v in sets.items()}
  self.pool.update(dry_hard=self.pool['dry'],off_hard=self.pool['off'],on_hard=self.pool['on'])
  assert all(len(z)>0 for z in self.pool.values())
  with torch.no_grad():self.target=T(self.y)
  self.meta=dict(parts=self.partmeta,frames=int(self.v.sum()),positive=int(self.on.sum()),
   first=int(self.first.sum()),dry_frames=int(self.dryframe.sum()),high_z=int((self.geo&(self.y[...,7]>=.20)).sum()))
 windows=a.Data.windows
 def draw(self,num=BASE_ALLOC):
  ix=[]
  for k,alloc in BUCKET.items():
   bank=self.pool[k]
   ix.append(bank[torch.randint(len(bank),(max(1,round(alloc*num/BASE_ALLOC)),),device=a.DEV)])
  return torch.cat(ix)
 def span(self,ix,span=4):
  ids,now=ix.unbind(1)
  tick=now[:,None]+torch.arange(1-span,1,device=a.DEV)
  valid=tick>=0
  index=torch.stack((ids[:,None].expand_as(tick),tick.clamp_min(0)),dim=-1)
  return index,valid

def sources(data,T,c,more=False):
 sets=defaultdict(dict)
 for sp in ('train','dev'):
  for g in GR:
   parts=[a.Data(r,g,sp,c) for r in data]
   for p in parts:
    assert p.meta['seed'] in tuple(range(2626101,2626104))+tuple(range(2627101,2627104))+tuple(range(2627201,2627204))
   assert len({p.meta['seed'] for p in parts})==len(parts)
   sets[sp][g]=Source(parts,T,c)
 return sets

@torch.no_grad()
def session_z(M,d):
 M.eval()
 z=d.target.new_zeros(d.target.shape)
 ix=torch.nonzero(d.v)
 for j in ix.split(1024):z[j[:,0],j[:,1]]=M(d.windows(j))
 return z
@torch.no_grad()
def summary(M,T,H,d,scale,z=None):
 H.eval()
 if z is None:z=session_z(M,d)
 pred=H(z)
 y=d.y;v=d.v;on=d.on;geom=d.geo
 r=H.raw(z)
 diff=(pred-y).abs()
 forcem=(diff[...,1]*d.weight)
 h=((z-d.target)/scale).square().mean(-1).sqrt()
 est=v&(pred[...,0]>.5); positive_geom=pred[...,2:5].norm(dim=-1)>.5
 dryf=pred[...,1]*d.weight
 false=d.off&est; miss=on&~est
 stat=a.stat
 st={}
 for i,k in enumerate(a.CHANNELS):
  mask=v if i==0 else on if i==1 else geom
  mul=d.weight if i==1 else 1000 if i>=5 else 1
  st[k]=stat(diff[...,i][mask]*mul)
 valid_est=geom&positive_geom
 dp=(pred[...,5:8]-y[...,5:8]).norm(dim=-1)*1000
 pr=pred[...,2:5];tg=y[...,2:5]
 angle=torch.rad2deg(torch.atan2(torch.linalg.cross(pr,tg).norm(dim=-1),(pr*tg).sum(dim=-1)))
 b=d.dryframe&(dryf>10)
 ids=[]
 for lane in b.any(1).nonzero().flatten().tolist():
  ticks=b[lane].nonzero().flatten(); ids.append(dict(array_lane=lane,first_tick=int(ticks.min()),last_tick=int(ticks.max()),
    n=len(ticks),peak_N=float(dryf[lane].max())))
 return dict(counts={k:int(x.sum()) for k,x in dict(valid=v,on=on,off=d.off,first=d.first,geom=geom,miss=miss,
    first_miss=d.first&~est,false=false,pre_false=d.pre&est,pre_frames=d.pre,release_false=d.release&est,release_frames=d.release,
    geometry_missing=geom&~positive_geom,head_geometry_closed_despite_gate=geom&est&~positive_geom,
    dry_frames=d.dryframe,dry_false=d.dryframe&est,dry_over10=b,dry_over10_episodes=b.any(1),
    teacher_miss=on&(H(d.target)[...,0]<.5),teacher_false=d.off&(H(d.target)[...,0]>.5)).items()},
   latent={k:stat(h[m]) for k,m in dict(on=on,first=d.first,off=d.off,dry=d.dryframe,all=v).items()},
   channels=st, dry_N=stat(dryf[d.dryframe]),
   angle_deg_valid=stat(angle[valid_est]),point_l2_mm_valid=stat(dp[valid_est]),point_l2_mm_all=stat(dp[geom]),
   static_teacher_force_mae=stat(((H(d.target)[...,1]-y[...,1]).abs()*d.weight)[on]),
   dry_over10_runs=ids)

@torch.no_grad()
def refresh(M,H,data,scale,mode,cache=None):
 H.eval()
 records={}
 for g,d in data.items():
  z=cache[g] if cache is not None else session_z(M,d)
  latent=((z-d.target)/scale).square().mean(-1).sqrt()
  if mode==1:
   sc_pos=latent
   sc_off=latent
  else:
   q=H.raw(z)
   amp=H.amplitude(q[...,1])*d.weight
   sc_pos=latent+F.softplus(-q[...,0])+.5*F.softplus(-q[...,8])
   sc_off=latent+F.softplus(q[...,0])*(1.+amp*.15)
  for src,mask,score in [('dry_hard',d.dryframe,sc_off),('off_hard',d.off&~d.dry[:,None],sc_off),('on_hard',d.on,sc_pos)]:
   k=min(4096 if src=='dry_hard' else 1400 if src=='off_hard' else 1000,int(mask.sum()))
   i=torch.topk(score.masked_fill(~mask,-torch.inf).flatten(),k).indices
   ticks=mask.shape[1]
   d.pool[src]=torch.stack((i//ticks,i%ticks),1)
   records[f'{g}:{src}']=dict(n=k,max=n(score.masked_fill(~mask,-torch.inf).max()))
 return records

def passage(d,pick,M=None,cache=None,span=4):
 ind,va=d.span(pick,span)
 lt,tt=ind.unbind(-1)
 if cache is None:
  z=M(d.windows(ind.reshape(-1,2))).reshape(-1,span,16)*va[...,None]
 else:z=cache[lt,tt]*va[...,None]
 y=d.y[lt,tt]*va[...,None]; target=d.target[lt,tt]*va[...,None]
 return z,target,y,va

def latent_object(z,tar,valid,scale):
 e=(z-tar)/scale
 main=robust(e[:,-1]).mean()
 side=avg(robust(e[:,:-1]).mean(-1),valid[:,:-1])
 d=robust(e[:,1:]-e[:,:-1]).mean(-1)
 return main+.26*side+.16*avg(d,valid[:,1:]&valid[:,:-1])

def gate_object(H,z,y,d,pick):
 q=H.raw(z)[:,-1]
 on=y[:,-1,0]>.5
 geom=on&(y[:,-1,2:5].norm(dim=-1)>.5)
 i,j=pick.unbind(1)
 dry=d.dryframe[i,j]; pre=d.pre[i,j]; rel=d.release[i,j]
 amp=H.amplitude(q[:,1])*d.weight
 pos=avg(F.softplus(.35-q[:,0]),on)
 neg=avg(F.softplus(.4+q[:,0]),~on)
 hard_dry=avg(F.softplus(q[:,0]+.7)*(1.+.09*(amp-7).clamp(0,25)),dry)
 pre_l=avg(F.softplus(.25+q[:,0]),pre)
 rel_l=avg(F.softplus(.25+q[:,0]),rel)
 geo=avg(F.softplus(.25-q[:,8]),geom)+.14*avg(F.softplus(q[:,8]),~geom)
 mag=avg(robust((amp-y[:,-1,1]*d.weight)/4),on)
 return pos+neg+.70*hard_dry+.22*(pre_l+rel_l)+.65*geo+.13*mag,dict(gate_pos=pos,gate_neg=neg,dry=hard_dry,pre=pre_l,release=rel_l,geometry=geo)

def adapt_object(H,z,y,d,pick):
 q=H.raw(z)[:,-1]
 yt=y[:,-1]
 on=yt[:,0]>.5
 geo=on&(yt[:,2:5].norm(dim=-1)>.5)
 amp=H.amplitude(q[:,1])
 direc=F.normalize(q[:,2:5],dim=-1,eps=1e-7)
 point=q[:,5:8]*.20
 force=avg(robust((amp-yt[:,1])/.012),on)
 direction=avg(robust((direc-yt[:,2:5])/.15).mean(-1),geo)
 pt=avg(robust((point-yt[:,5:8])/.024).mean(-1),geo)
 go,parts=gate_object(H,z,y,d,pick)
 total=.28*go+.9*force+.9*direction+1.2*pt
 return total,parts|dict(force=force,direction=direction,point=pt)

def rate(c,k,d):return c[k]/max(1,c[d])
def latent_rank(eg):
 return np.mean([.40*v['latent']['on']['mae']+.25*v['latent']['first']['mae']+.17*v['latent']['dry']['mae']+
                  .12*v['latent']['off']['mae']+.06*v['latent']['on']['p95'] for v in eg.values()]).item()
def score_gate(eg):
 terms=[]; severe=[]
 for g,v in eg.items():
  c=v['counts']
  terms.append(1.6*rate(c,'miss','on')+2.5*rate(c,'first_miss','first')+.7*rate(c,'geometry_missing','geom')+
   62*rate(c,'dry_false','dry_frames')+18*rate(c,'false','off')+.2*rate(c,'pre_false','pre_frames')+.2*rate(c,'release_false','release_frames'))
  severe.append((4 if g=='C' else 2)*rate(c,'dry_over10','dry_frames'))
 return float(np.mean(terms)+.4*max(terms)+1.4*sum(severe))
def head_rank(eg):
 p=[.6*(e['channels']['force_N']['mae']/2)+.45*((e['point_l2_mm_valid']['mae'] or 300)/30)+
    .35*((e['angle_deg_valid']['mae'] or 180)/5) for e in eg.values()]
 return float(score_gate(eg)+np.mean(p))

def brief(E):
 return {g:[v['counts'][k] for k in ('miss','first_miss','false','dry_over10')] for g,v in E.items()}
def basis(E,mode):
 lr=latent_rank(E)
 if mode==1:return lr
 if mode==2:return score_gate(E)+.75*lr
 return head_rank(E)
def gate_ready(candidate,base):
 n=score_gate(candidate);o=score_gate(base)
 return n<o*.98 and candidate['C']['counts']['dry_over10']<=base['C']['counts']['dry_over10']

def train_stage(mode,M,T,H,sets,scale,steps,every,variant=0):
 torch.manual_seed(2627800+mode*100+variant)
 folder=Q/f'{mode:02d}'
 if variant:folder=Q/f'{mode:02d}_retry{variant}'
 folder.mkdir(parents=True,exist_ok=True)
 # Steps 1 and 2 freeze the truth branch; step 3 freezes TCN and trains head only.
 M.requires_grad_(mode!=3)
 H.requires_grad_(mode==3)
 assert not any(p.requires_grad for p in T.parameters())
 p=list(M.parameters() if mode!=3 else H.parameters())
 optim=torch.optim.AdamW(p,lr=.00035,weight_decay=2.e-5)
 cached={}
 if mode==3:
  for sp,group in sets.items():
   cached[sp]={g:session_z(M,d) for g,d in group.items()}
 start=time.monotonic()
 def validate():
  return {g:summary(M,T,H,d,scale,z=cached.get('dev',{}).get(g)) for g,d in sets['dev'].items()}
 base=validate()
 a.dump(folder/'BASE.json',base)
 a.append(folder/'MINING.jsonl',dict(step=0,state=refresh(M,H,sets['train'],scale,mode,cached.get('train'))))
 first_r=basis(base,mode); best=dict(update=0,rank=first_r,metrics=base)
 best_pos=None; fallback=None
 print('STAGE_BASE',mode,variant,round(first_r,5),brief(base),flush=True)
 for step in range(1,steps+1):
  g=GR[(step-1)%3]
  d=sets['train'][g]
  pick=d.draw(92 if mode==1 else 78 if mode==2 else 114)
  M.train(mode!=3);H.train(mode==3)
  z,tar,y,valid=passage(d,pick,M,cached.get('train',{}).get(g))
  if mode!=3:
   ell=latent_object(z,tar,valid,scale)
   if mode==1:L=ell;parts={'latent':ell}
   else:
    gl,parts=gate_object(H,z,y,d,pick)
    L=ell+(0.24 if variant==0 else .43)*gl
    parts|=dict(latent=ell,gate_object=gl)
  else:
   L,parts=adapt_object(H,z,y,d,pick)
   # Light true-latent rehearsal to preserve the previously validated 8D transfer.
   r,_=adapt_object(H,tar,y,d,pick)
   L=L+.16*r
   parts|=dict(replay=r)
  high=([0,.00052,.00034,.00018][mode] if variant==0 else .00029)
  lo=high*.16
  lr=lo+(high-lo)*(1+math.cos(math.pi*(step-1)/steps))/2
  for h in optim.param_groups:h['lr']=lr
  optim.zero_grad(set_to_none=True)
  before=[x.detach().clone() for x in p] if step==1 else None
  L.backward()
  gn=torch.nn.utils.clip_grad_norm_(p,7.)
  assert torch.isfinite(L) and torch.isfinite(gn)
  assert all(q.grad is None for q in T.parameters())
  assert all(q.grad is None for q in (H.parameters() if mode!=3 else M.parameters()))
  optim.step()
  if before is not None:
   assert any(not torch.equal(u,v) for u,v in zip(before,p))
   a.dump(folder/'UPDATE_AUDIT.json',dict(trainable_parameters=sum(v.numel() for v in p),
      nonzero_parameter_updates=sum(int((u!=v).sum()) for u,v in zip(before,p)),step=1))
  a.append(folder/'LOSS.jsonl',dict(step=step,grade=g,loss=n(L),lr=lr,grad=n(gn),elapsed_s=time.monotonic()-start,
     parts={k:n(v) for k,v in parts.items()}))
  if step==1 or step%100==0:
   a.dump(Q/'STATUS.json',dict(stage=mode,variant=variant,step=step,total=steps,grade=g,loss=n(L)))
  if step%every and step!=steps:continue
  E=validate()
  rank=basis(E,mode)
  row=dict(update=step,rank=rank,metrics=E)
  a.append(folder/'DEV.jsonl',row)
  print('STAGE_DEV',mode,variant,step,round(rank,5),brief(E),flush=True)
  # Gate-stage selection keeps latent alignment and penalizes regressions around no-ball and onset.
  feasible=(mode==1 or (mode==2 and latent_rank(E)<=1.30*latent_rank(base)) or
    (mode==3 and E['C']['counts']['dry_over10']<=base['C']['counts']['dry_over10'] and
    score_gate(E)<=1.11*score_gate(base)+.015))
  if feasible and rank<best['rank']:
   best=row;best_pos=step
   save(folder/'candidate.pt',dict(tcn_state=M.state_dict(),head_state=H.state_dict(),stage=mode,update=step,
       latent_scale=scale,teacher_sha=a.TEACHER_SHA))
   a.dump(folder/'SELECTED.json',row)
  if fallback is None or rank<fallback['rank']:
   fallback=row
   save(folder/'best_fitted.pt',dict(tcn_state=M.state_dict(),head_state=H.state_dict(),stage=mode,update=step,
       latent_scale=scale,teacher_sha=a.TEACHER_SHA))
  if step% (every*2)==0 and step<steps:
   a.append(folder/'MINING.jsonl',dict(step=step,state=refresh(M,H,sets['train'],scale,mode,cached.get('train'))))
 a.dump(folder/'DONE.json',dict(selected=best['update'],rank=best['rank'],fallback=fallback['update'],readiness=(gate_ready(best['metrics'],base) if mode==2 else None),
  candidate_sha=a.sha(folder/'candidate.pt') if best_pos else None))
 if best_pos is None:
  print('STAGE_NO_ACCEPTED_CANDIDATE',mode,variant,flush=True)
  return None,best,base
 return folder/'candidate.pt',best,base

@torch.no_grad()
def diagnose(M,T,H,old,scale,folder):
 rows={}
 for g,d in old.items():
  Z=session_z(M,d);tag=d.target; out=H(Z); truth=H(tag)
  R=H.raw(Z); rt=H.raw(tag)
  geom_miss=d.geo&(out[...,2:5].norm(dim=-1)<.5)
  miss=d.on&(out[...,0]<.5)
  false=d.off&(out[...,0]>.5)
  high=d.dryframe&(out[...,1]*d.weight>10)
  r={}
  lat=((Z-tag)/scale).square().mean(-1).sqrt()
  for name,mask in {'pose_invalid':geom_miss,'first_miss':miss&d.first,'miss':miss,'dry_false':false&d.dryframe,'dry_over10':high}.items():
   entries=[]
   for i,j in mask.nonzero().cpu().tolist():
    lane=int(d.partmeta[0]['each']);rid=i if i<lane else i-lane
    entries.append(dict(episode=rid,tick=j,t_s=.02*j,pred_gate=n(out[i,j,0]),gt_gate=n(d.y[i,j,0]),
       pred_gate_logit=n(R[i,j,0]),teacher_gate_logit=n(rt[i,j,0]),pred_geom_logit=n(R[i,j,8]),teacher_geom_logit=n(rt[i,j,8]),
       pred_force_N=n(out[i,j,1]*d.weight),teacher_force_N=n(truth[i,j,1]*d.weight),physical_gt_peak_N=n(d.pk[i,j]),
       normalized_latent_residual=n(lat[i,j])))
   r[name]=dict(n=len(entries),rows=entries)
  s=summary(M,T,H,d,scale,z=Z)
  rows[g]=dict(events=r,counts=s['counts'],latent=s['latent'])
 a.dump(folder/'DIAGNOSE_OLD_BLIND.json',rows)
 print('DIAGNOSE', {g:{k:e['n'] for k,e in r['events'].items()} for g,r in rows.items()},flush=True)

def get_paths(a0):
 origin=ROOT.parent
 old=origin/'data'
 work=ROOT/'data'
 # Align.Data expects fit data in a subdirectory named fit; these aliases do not duplicate files.
 extra1=ROOT/'wave1'
 extra2=ROOT/'wave2'
 for base,name in [(extra1,'fit'),(extra2,'fit_more')]:
  base.mkdir(exist_ok=True)
  alias=base/'fit'
  if not alias.exists():alias.symlink_to(work/name,target_is_directory=True)
 return [old,extra1,extra2],old,work

def main():
 p=ArgumentParser()
 p.add_argument('--teacher',type=Path,required=True)
 p.add_argument('--mode',choices=('diagnose','train','blind'),required=True)
 p.add_argument('--first',type=int,default=3000)
 p.add_argument('--gate',type=int,default=3000)
 p.add_argument('--head',type=int,default=2600)
 p.add_argument('--every',type=int,default=600)
 opts=p.parse_args()
 a.DEV='cuda:0'
 torch.set_num_threads(2)
 torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 Q.mkdir(exist_ok=True)
 paths,old,work=get_paths(opts)
 T,H,c=a.load_truth(opts.teacher)
 T_orig={k:x.clone() for k,x in T.state_dict().items()}
 H_orig={k:x.clone() for k,x in H.state_dict().items()}
 f0=ROOT.parent/'fit'/'student.pt'
 assert a.sha(f0)==STUDENT0
 old_weights=state(f0)
 assert old_weights['teacher_sha']==a.TEACHER_SHA
 M=build_student(old_weights['tcn_state'])
 scale=old_weights['latent_scale']
 if opts.mode=='diagnose':
  oldD={g:Source([a.Data(old,g,'blind',c)],T,c) for g in GR}
  diagnose(M,T,H,oldD,scale,Q)
  return
 if opts.mode=='train':
  D=sources(paths,T,c)
  a.dump(Q/'PREFLIGHT.json',dict(train={g:d.meta for g,d in D['train'].items()},dev={g:d.meta for g,d in D['dev'].items()},
   initial_tcn=STUDENT0,frozen_teacher=a.TEACHER_SHA,
   methods=['balanced T1 latent imitation','existing contact gate logits with fixed true interface','same head from frozen TCN latent to authentic 8D'],
   stage_order=[1,2,3],architecture_changed=False))
  for g in GR:
   for tr,val in zip(D['train'][g].partmeta,D['dev'][g].partmeta):
    assert set(tr['lanes']).isdisjoint(val['lanes']) and tr['seed']==val['seed']
  s1,v1,b1=train_stage(1,M,T,H,D,scale,opts.first,opts.every)
  assert same(H_orig,H.state_dict()) and same(T_orig,T.state_dict())
  if s1 is None:
   M=build_student(old_weights['tcn_state']);H=clone_head(H,H_orig)
   s1,v1,b1=train_stage(1,M,T,H,D,scale,opts.first,opts.every,variant=1)
  if s1 is None:
   a.dump(Q/'TRAIN_BLOCKED.json',dict(stage=1,reason='no latent improvement on development set compared to baseline'))
   raise RuntimeError('stage 1 lacks independently measured validation gain')
  m1=state(s1)
  M=build_student(m1['tcn_state']);H=clone_head(H,H_orig)
  s2,v2,b2=train_stage(2,M,T,H,D,scale,opts.gate,opts.every)
  assert same(H_orig,H.state_dict()) and same(T_orig,T.state_dict())
  if s2 is None or not gate_ready(v2['metrics'],b2):
   M=build_student(m1['tcn_state']);H=clone_head(H,H_orig)
   s2r,v2r,b2r=train_stage(2,M,T,H,D,scale,opts.gate,opts.every,variant=1)
   if s2r is not None and gate_ready(v2r['metrics'],b2r) and (s2 is None or not gate_ready(v2['metrics'],b2) or v2r['rank']<v2['rank']):
    s2,v2,b2=s2r,v2r,b2r
  if s2 is None or not gate_ready(v2['metrics'],b2):
   a.dump(Q/'TRAIN_BLOCKED.json',dict(stage=2,reason='no gate improvement without worsening C dry >10N'))
   raise RuntimeError('stage 2 gate not ready for head adaptation')
  m2=state(s2)
  M=build_student(m2['tcn_state']);H=clone_head(H,H_orig)
  s3,v3,b3=train_stage(3,M,T,H,D,scale,opts.head,opts.every)
  assert same(T_orig,T.state_dict()) and same(m2['tcn_state'],M.state_dict())
  if s3 is None:
   M=build_student(m2['tcn_state']);H=clone_head(H,H_orig)
   s3,v3,b3=train_stage(3,M,T,H,D,scale,opts.head,opts.every,variant=1)
   assert same(T_orig,T.state_dict()) and same(m2['tcn_state'],M.state_dict())
  if s3 is None:
   a.dump(Q/'TRAIN_BLOCKED.json',dict(stage=3,reason='no useful output gain without a gating regression',stage2=str(s2.relative_to(Q))))
   raise RuntimeError('stage 3 no permissible improvement')
  m3=state(s3)
  assert same(m1['head_state'],H_orig) and same(m2['head_state'],H_orig)
  assert same(m2['tcn_state'],m3['tcn_state'])
  assert not same(m3['head_state'],H_orig)
  final=m3|dict(t1_state=T.state_dict(),conf=c,architecture_changed=False,no_PPO=True)
  save(Q/'combined_candidate.pt',final)
  a.dump(Q/'TRAIN_DONE.json',dict(stage1=str(s1.relative_to(Q)),stage2=str(s2.relative_to(Q)),stage3=str(s3.relative_to(Q)),
   stages=[v1['update'],v2['update'],v3['update']],head_sha=a.sha(Q/'combined_candidate.pt'),
   tcn_frozen_stage3=True,t1_frozen=True,head_fixed_first2=True,actor_untouched=True))
  print('TRAIN_ALL_COMPLETE',flush=True)
  return
 assert opts.mode=='blind'
 done=a.read(Q/'TRAIN_DONE.json')
 assert a.sha(Q/'combined_candidate.pt')==done['head_sha']
 new={g:Source([a.Data(work,g,'blind',c)],T,c) for g in GR}
 assert all(v.partmeta[0]['each']==96 and v.partmeta[0]['seed'] in range(2627501,2627504) for v in new.values())
 all_weights=[(old_weights['tcn_state'],H_orig)]
 for i in range(1,4):
  s=state(Q/done[f'stage{i}'])
  all_weights.append((s['tcn_state'],s['head_state']))
 E={}
 for j,(s1,s2) in enumerate(all_weights):
  M=build_student(s1);H=clone_head(H,s2)
  E[str(j)]={g:summary(M,T,H,d,scale) for g,d in new.items()}
  print('BLIND_STAGE',j,brief(E[str(j)]),flush=True)
 a.dump(Q/'BLIND.json',dict(stages=E,source={g:d.meta for g,d in new.items()},checkpoints=done,
  same_fixed_orig_actor_trajectories=True,no_PPO=True,no_deploy=True,mode='native filtered 8D equivalent force'))
if __name__=='__main__':main()
