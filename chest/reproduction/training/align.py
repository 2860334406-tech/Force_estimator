from argparse import ArgumentParser
from pathlib import Path
import hashlib,json,math,os,time
import numpy as np
import torch
import torch.nn.functional as F
from model import DirectTCN,pre
from native8_model import T1,ForceHead

GR=('B1','B2','C')
CHANNELS=('contact','force_N','dir_x','dir_y','dir_z','point_x_mm','point_y_mm','point_z_mm')
TEACHER_SHA='3460224b54f4f62ef859d99210e1a47557c29501b02754134037b2bae0405c52'
ACTOR_SHA='82ddfe95ee383cd4cf62c65d6f080a46138ad43fbdd92f19e28d9272ea4e0d33'
DEV='cuda:0'
DT=.02
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,x):
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
 os.replace(tmp,p)
def append(p,x):
 with p.open('a') as f:f.write(json.dumps(x,allow_nan=False)+'\n')

def load_truth(path):
 assert sha(path)==TEACHER_SHA
 m=torch.load(path,map_location=DEV,weights_only=True)
 c=m['conf']
 t,h=T1().to(DEV),ForceHead(c['force_gate_N']/c['weight_N'],c['clip']).to(DEV)
 t.load_state_dict(m['t1_state'],strict=True)
 h.load_state_dict(m['head_state'],strict=True)
 return t.eval().requires_grad_(False),h.eval().requires_grad_(False),c

def prev(x):
 return F.pad(x[:,:-1],(1,0),value=False)

class Data:
 def __init__(self,root,g,sp,conf):
  path=root/('fit' if sp in ('train','dev') else sp)
  pair=read(path/f'{g}.pair.json')
  assert pair['matched_initial_and_action']
  n,seed=pair['n'],pair['seed']
  if sp in ('train','dev'):
   a=np.random.default_rng(seed+12874).permutation(n)
   ids=a[:n*3//4] if sp=='train' else a[n*3//4:]
  else:ids=np.arange(n)
  groups=[]
  for role in ('wet','dry'):
   p=path/f'{g}.{role}.npz'
   m=read(p.with_suffix('.json'))
   assert m['sha256']==sha(p) and m['seed']==seed and m['n']==n
   assert m['actor_sha']==ACTOR_SHA and m['original_native_actor'] and not m['driver_estimator'] and m['same_completed_tick']
   assert m['physics_ms']==5 and m['policy_ms']==20
   assert np.allclose([m['weight_N'],m['gate_N'],m['clip'],m['ema']],[conf[x] for x in ('weight_N','force_gate_N','clip','native_label_ema')],rtol=0,atol=1e-8)
   with np.load(p,allow_pickle=False) as a:
    x,y,v,pk=[a[k][ids] for k in ('packet','clean8','valid','peak')]
   assert x.shape==(len(ids),600,4,139) and y.shape==(len(ids),600,8)
   assert np.array_equal(x[...,138].astype(bool),np.broadcast_to(v[...,None],x.shape[:3]))
   assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(pk).all()
   upto=v&(np.cumsum((pk>200)&v,axis=1)==0)
   assert not ((~upto[:,:-1])&upto[:,1:]).any()
   if role=='dry':assert not np.any(y) and not np.any(pk)
   groups.append([x,y,upto,pk,np.full(len(ids),role=='dry',bool)])
  self.x,self.y,self.v,self.pk,self.dry=[torch.as_tensor(np.concatenate(x,0),device=DEV) for x in zip(*groups)]
  self.cfg=conf;self.on=self.v&(self.y[...,0]>.5);self.off=self.v&~self.on
  self.first=self.on&~prev(self.on);self.end=self.off&prev(self.on)
  self.before=self.off&F.pad(self.first[:,1:],(0,1),value=False)
  self.samples={
   'on':self.on, 'onset':self.first, 'weak':self.on&(self.pk<=30),
   'pre':self.before, 'end':self.end, 'wet_off':self.off&~self.dry[:,None],
   'dry':self.off&self.dry[:,None]
  }
  self.ids={k:torch.nonzero(x) for k,x in self.samples.items()}
  assert all(len(x) for x in self.ids.values()),(g,sp,{k:len(x) for k,x in self.ids.items()})
  self.meta=dict(grade=g,split=sp,seed=seed,each=len(ids),lanes=ids.tolist(),valid=int(self.v.sum()),
                 on=int(self.on.sum()),first=int(self.first.sum()),no_ball=int(self.samples['dry'].sum()),
                 data_hash={r:read((path/f'{g}.{r}.json'))['sha256'] for r in ('wet','dry')})
  self.weight=float(conf['weight_N'])
 def windows(self,ix):
  lane,tick=ix.unbind(1)
  t0=tick[:,None]+torch.arange(-4,1,device=DEV)
  sub=self.x[lane[:,None],t0.clamp_min(0)]*(t0>=0)[...,None,None]
  return sub.reshape(-1,20,139)
 def draw(self):
  counts=dict(on=26,onset=16,weak=12,pre=9,end=9,wet_off=10,dry=14)
  parts=[a[torch.randint(len(a),(counts[k],),device=DEV)] for k,a in self.ids.items()]
  ix=torch.cat(parts)
  return self.windows(ix),self.y[ix[:,0],ix[:,1]]

@torch.no_grad()
def training_stats(D,T):
 total=0;cs=es=cq=eq=0.;latent=[]
 for d in D.values():
  for j in range(30):
   w,y=d.draw();m,c,e,_,_=pre(w)
   c=c[:,4:][m[:,4:]].double();e=e[:,4:][m[:,4:]].double()
   cs+=c.sum(0);cq+=c.square().sum(0);es+=e.sum(0);eq+=e.square().sum(0);total+=len(c)
  latent.append(T(d.y[d.on]))
 cm,em=cs/total,es/total
 cstd=(cq/total-cm.square()).clamp_min(.0004).sqrt()
 estd=(eq/total-em.square()).clamp_min(.0004).sqrt()
 zero=T(torch.zeros((1,8),device=DEV))[0]
 scale=((torch.cat(latent)-zero).square().mean(0)).sqrt().clamp_min(.08)
 return tuple(z.float() for z in (cm,cstd,em,estd)),zero,scale

def stat(x):
 a=x.detach().reshape(-1).float().cpu().numpy()
 if not len(a):return dict(n=0,mae=None,p95=None,max=None)
 return dict(n=len(a),mae=float(np.mean(a,dtype=np.float64)),p95=float(np.quantile(a,.95)),max=float(a.max()))

@torch.no_grad()
def audit(M,T,H,data,scale):
 M.eval()
 y=data.y;v=data.v
 Z=torch.zeros((*v.shape,16),device=DEV)
 valid_ix=torch.nonzero(v)
 for ix in valid_ix.split(512):
  Z[ix[:,0],ix[:,1]]=M(data.windows(ix))
 yhat=H(Z)
 gt_z=T(y)
 teacher_y=H(gt_z)
 geom=data.on&(y[...,2:5].norm(dim=-1)>.5)
 pred_on=(yhat[...,0]>.5)&v
 pred_geo=yhat[...,2:5].norm(dim=-1)>.5
 dry=data.samples['dry']
 diff=(yhat-y).abs()
 count=lambda x:int(x.sum())
 checks=dict(valid=count(v),on=count(data.on),off=count(data.off),first=count(data.first),geom=count(geom),
  miss=count(data.on&~pred_on),first_miss=count(data.first&~pred_on),false=count(data.off&pred_on),
  pre_false=count(data.before&pred_on),release_false=count(data.end&pred_on),invalid_est_geo=count(geom&~pred_geo),
  dry_frames=count(dry),dry_false=count(dry&pred_on),dry_equiv_over10_frames=count(dry&(yhat[...,1]*data.weight>10.0)),
  dry_equiv_over10_episodes=count((dry&(yhat[...,1]*data.weight>10.0)).any(1)))
 a={}
 for k,name in enumerate(CHANNELS):
  mask=v if k==0 else data.on if k==1 else geom
  mul=data.weight if k==1 else 1000. if k>=5 else 1.
  a[name]=stat(diff[...,k][mask]*mul)
 n=((Z-gt_z)/scale).square().mean(-1).sqrt()
 forceerr=stat(diff[...,1][data.on]*data.weight)
 p=(yhat[...,5:8]-y[...,5:8]).norm(dim=-1)*1000
 u=yhat[...,2:5]; g=y[...,2:5]
 angle=torch.rad2deg(torch.atan2(torch.cross(u,g,dim=-1).norm(dim=-1),(u*g).sum(dim=-1)))
 angle=torch.where(pred_geo,angle,180.)
 c={k:stat(n[m]) for k,m in [('all',v),('on',data.on),('first',data.first),('off',data.off),('dry',dry)]}
 r={k:stat((Z[...,i]-gt_z[...,i]).abs()[v]) for i,k in enumerate(map(str,range(16)))}
 return dict(counts=checks,channels=a,latent_normalized_rmse=c,latent_per_dim_mae=r,
  direction_angle_deg_valid_prediction=stat(angle[geom&pred_geo]),point_3d_mm_all_valid_truth=stat(p[geom]),
  dry_equiv_N=stat(yhat[...,1][dry]*data.weight),
  teacher_gating_errors=count(v&(teacher_y[...,0]!=y[...,0])),
  truth_native_normal_N=stat(y[...,1][data.on]*data.weight),
  truth_physical_peak_N=stat(data.pk[v&(data.pk>0)]),
  no_ball_metric_contract='Actor native 8D equivalent filtered normal load, not instantaneous physical force')

@torch.no_grad()
def smoke(M,T,H,d):
 w,y=d.draw()
 assert M.assemble(w).shape==(96,20,210) and M(w).shape==(96,16) and T(y).shape==(96,16)
 assert torch.isfinite(M(w)).all()
 # Independently compare window gather to policy-rate history stacking.
 ex=d.ids['on'][:4]
 lane,tick=ex.unbind(1)
 for i,j,q in zip(lane.tolist(),tick.tolist(),d.windows(ex)):
  z=d.x[i,max(0,j-4):j+1].reshape(-1,139)
  torch.testing.assert_close(F.pad(z,(0,0,20-len(z),0)),q,atol=0,rtol=0)
 M.eval()
 x1=M.assemble(w)
 c1=M.blocks(F.silu(M.project(x1.transpose(1,2))))
 x2=x1.clone();x2[:,11:]+=1.
 c2=M.blocks(F.silu(M.project(x2.transpose(1,2))))
 torch.testing.assert_close(c1[:,:,:11],c2[:,:,:11],atol=0,rtol=0)
 z=M(w[:12]).unsqueeze(0);a=H(z);state=z.new_zeros((1,3,16));pred=[]
 for i in range(z.size(1)):
  q,state=H.step(z[:,i],state);pred.append(q)
 torch.testing.assert_close(a,torch.stack(pred,dim=1),atol=3e-6,rtol=4e-6)
 return dict(label_shape=[8,16],history_shape=[20,139,210],direct_output_dim=16,history_window_gather_exact=True,
  causal_tcn_prefix_exact=True,head_batch_stream_parity=float((a-torch.stack(pred,1)).abs().max()))

def fit(a,T,H,c):
 sp='smoke' if a.mode=='smoke' else 'train'
 G=('B2',) if sp=='smoke' else GR
 D={g:Data(a.data,g,sp,c) for g in G}
 Dv={g:Data(a.data,g,'dev',c) for g in G} if sp=='train' else D
 if sp=='train':
  assert all(set(D[g].meta['lanes']).isdisjoint(Dv[g].meta['lanes']) for g in G)
 stats,zero,scale=training_stats(D,T)
 M=DirectTCN(*stats).to(DEV)
 with torch.no_grad():M.head.bias.copy_(zero)
 smoke_test=smoke(M,T,H,D[G[0]])
 params=list(M.parameters())
 opt=torch.optim.AdamW(params,lr=.001,weight_decay=5e-5)
 assert {id(x) for x in params}.isdisjoint(id(x) for x in [*T.parameters(),*H.parameters()])
 out=a.out
 dump(out/'PREFLIGHT.json',dict(fit={g:d.meta for g,d in D.items()},dev={g:d.meta for g,d in Dv.items()},parity=smoke_test,
  teacher_sha=TEACHER_SHA,student_parameters=sum(x.numel() for x in params),loss='only balanced Huber on same-tick standardized T1 latent'))
 start=time.monotonic()
 best=None
 for j in range(1,a.steps+1):
  g=G[((j-1)//30)%len(G)]
  x,y=D[g].draw()
  with torch.no_grad():target=T(y)
  M.train()
  z=M(x)
  L=F.smooth_l1_loss((z-target)/scale,torch.zeros_like(target),beta=.4)
  lr=.00015+.00085*(1+math.cos(math.pi*(j-1)/a.steps))/2
  for p in opt.param_groups:p['lr']=lr
  opt.zero_grad(set_to_none=True);L.backward()
  gn=torch.nn.utils.clip_grad_norm_(params,6.)
  assert torch.isfinite(gn) and torch.isfinite(L)
  assert j!=1 or gn>0
  assert all(p.grad is None for p in [*T.parameters(),*H.parameters()])
  opt.step()
  append(out/'LOSS.jsonl',dict(update=j,grade=g,loss=float(L.detach()),gradient=float(gn),lr=lr,elapsed_s=time.monotonic()-start))
  if j==1 or j%a.every==0 or j==a.steps:
   row=dict(update=j,grade=g,loss=float(L.detach()),elapsed_s=time.monotonic()-start)
   dump(out/'STATUS.json',row);print('FIT',row,flush=True)
  if sp=='smoke' or (j%a.every and j!=a.steps):continue
  E={k:audit(M,T,H,d,scale) for k,d in Dv.items()}
  # Compare day-to-day loss by weighting contact, onset and both kinds of background equally.
  rank=sum(sum(E[g]['latent_normalized_rmse'][p]['mae'] for p in ('on','first','off','dry'))/4 for g in G)/len(G)
  row=dict(update=j,rank=rank,grades=E)
  append(out/'DEV.jsonl',row)
  print('DEV',j,rank,{k:{n:E[k]['counts'][n] for n in ('miss','false','dry_equiv_over10_frames')} for k in E},flush=True)
  if best is None or rank<best['rank']:
   best=row
   tmp=out/'student.tmp'
   torch.save(dict(tcn_state=M.state_dict(),latent_scale=scale,teacher_sha=TEACHER_SHA,update=j,
                   contract=dict(proprio_raw=139,feature=210,window=20,latent=16,physics_ms=5,action_ms=20)),tmp)
   os.replace(tmp,out/'student.pt')
   dump(out/'DEV_SELECTED.json',row)
 if sp=='smoke':dump(out/'DONE.json',dict(smoke=True,training_steps=a.steps,parity=smoke_test));return
 assert best
 dump(out/'DONE.json',dict(update=best['update'],total=a.steps,teacher_sha=TEACHER_SHA,student_sha=sha(out/'student.pt')))
 print('TRAIN_COMPLETE',best['update'],flush=True)

def test(a,T,H,c):
 out=a.out;done=read(out/'DONE.json');f=out/'student.pt'
 assert sha(f)==done['student_sha']
 m=torch.load(f,map_location=DEV,weights_only=True)
 assert m['teacher_sha']==TEACHER_SHA
 s=m['tcn_state']
 M=DirectTCN(*(s[k] for k in ('core_mean','core_scale','ext_mean','ext_scale'))).to(DEV)
 M.load_state_dict(s,strict=True)
 P=read(out/'PREFLIGHT.json')
 E={}
 for g in GR:
  q=Data(a.data,g,'blind',c)
  assert q.meta['seed']!=P['fit'][g]['seed'] and q.meta['each']==64
  E[g]=audit(M,T,H,q,m['latent_scale'])|dict(data=q.meta)
 dump(out/'BLIND.json',dict(grades=E,selected=m['update'],student_sha=done['student_sha'],
  teacher_sha=TEACHER_SHA,no_TCN_PPO=True,offline_fixed_original_Actor_trajectories=True))
 print('BLIND_COMPLETE',{g:{k:E[g]['counts'][k] for k in ('miss','false','dry_equiv_over10_frames')} for g in GR},flush=True)

if __name__=='__main__':
 p=ArgumentParser()
 for k in ('data','teacher','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--mode',choices=('smoke','fit','blind'),required=True)
 p.add_argument('--steps',type=int,default=3000);p.add_argument('--every',type=int,default=500)
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(2)
 torch.manual_seed(2626301)
 torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 t,h,c=load_truth(a.teacher)
 (test if a.mode=='blind' else fit)(a,t,h,c)
