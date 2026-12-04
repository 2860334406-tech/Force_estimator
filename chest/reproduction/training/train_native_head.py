"""Reconstruct native packets; no TCN, Actor training, or deployment."""
from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
import hashlib,json,math,os,time
import numpy as np
import torch
import torch.nn.functional as F
from native8_model import T1,ForceHead
GR=("B1","B2","C")
NAMES=("gate","normal_N","dir_x","dir_y","dir_z","point_x_mm","point_y_mm","point_z_mm")
LIMITS=dict(force_N=.30,dir=.025,point_mm=3.0)
TOTAL=3600
DT=.02
DEV="cuda:0"
def dump(p,d):
 t=p.with_suffix(".tmp");t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+"\n");os.replace(t,p)
def app(p,d):
 with p.open("a") as o:o.write(json.dumps(d,allow_nan=False)+"\n")
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def n(x):return float(x.detach())
def mean(loss,mask):
 return (loss*mask).sum()/mask.sum().clamp_min(1)
def prev(x):return F.pad(x[:,:-1],(1,0),value=False)

class Data:
 def __init__(self,source,g,sp):
  where=source/("blind" if sp=="blind" else "fit")
  info=read(where/f"{g}.pair.json")
  assert info["matched_initial_and_action"]
  count=info["n"];seed=info["seed"]
  ids=np.random.default_rng(seed+19001).permutation(count)
  if sp=="train":ids=ids[:count*3//4]
  elif sp=="dev":ids=ids[count*3//4:]
  else:ids=np.arange(count)
  X=[];truth=[];dry=[];co=set()
  for arm in ("wet","dry"):
   f=where/f"{g}.{arm}.npz";meta=read(f.with_suffix(".json"))
   assert meta["sha256"]==sha(f) and meta["original_native_actor"] and not meta["driver_estimator"] and meta["seed"]==seed
   co.add(tuple(meta[k] for k in ("gate_N","weight_N","clip","ema")))
   with np.load(f,allow_pickle=False) as r:
    x=r["clean8"][ids];v=r["valid"][ids];p=r["peak"][ids]
   cut=np.cumsum((p>200)&v,axis=1)>0
   v=v&~cut
   x=np.where(v[...,None],x,0)
   assert not np.any(x[(x[...,0]<.5)&v])
   if arm=="dry":assert not x.any() and not p.any()
   X.append(x);truth.append(v);dry.append(np.full(len(ids),arm=="dry",bool))
  assert len(co)==1;self.cfg=co.pop()
  self.x=torch.as_tensor(np.concatenate(X),device=DEV)
  self.v=torch.as_tensor(np.concatenate(truth),device=DEV,dtype=torch.bool)
  self.dry=torch.as_tensor(np.concatenate(dry),device=DEV,dtype=torch.bool)
  on=self.v&(self.x[...,0]>.5); geom=on&(self.x[...,2:5].norm(dim=-1)>.5)
  self.first=on&~prev(on);self.end=self.v&~on&prev(on)
  self.on_pool=torch.nonzero(on)
  self.first_pool=torch.nonzero(self.first)
  self.end_pool=torch.nonzero(self.end)
  self.neg_pool=torch.nonzero(self.v&~on&~self.dry[:,None])
  self.dry_pool=torch.nonzero(self.v&self.dry[:,None])
  self.meta=dict(grade=g,split=sp,seed=seed,each=len(ids),lane_ids=ids.tolist(),frames=int(self.v.sum()),
    contact=int(on.sum()),geom=int(geom.sum()),contact_with_invalid_geometry=int((on&~geom).sum()),
    first=int(self.first.sum()),dry_frames=int((self.v&self.dry[:,None]).sum()))
 def draw(self):
  # Keep three frames of actual causal history for every scored region.
  def take(p,k):
   return p[torch.randint(len(p),(k,),device=DEV)]
  ij=torch.cat((take(self.on_pool,30),take(self.first_pool,12),take(self.end_pool,10),
                take(self.neg_pool,8),take(self.dry_pool,4)))
  lane=ij[:,0]
  # Positive, onset, release and background each get their own sampled windows.
  base=ij[:,1]-torch.randint(0,5,(len(ij),),device=DEV)-3
  ticks=base[:,None]+torch.arange(18,device=DEV)
  q=ticks.clamp(0,self.x.shape[1]-1)
  v=self.v[lane[:,None],q]&(ticks>=0)&(ticks<self.x.shape[1])
  y=self.x[lane[:,None],q]*v[...,None]
  v=v.clone();v[:,:3]=False
  return y,v,self.first[lane[:,None],q]&v,self.end[lane[:,None],q]&v

def loss(t1,head,batch):
 y,v,first,end=batch
 z=t1(y)
 r=head.raw(z);out,gl,xgeo,_=head.decode(r,True)
 on=v&(y[...,0]>.5);off=v&~on
 geo=on&(y[...,2:5].norm(dim=-1)>.5)
 gate=F.binary_cross_entropy_with_logits(gl,y[...,0],reduction="none")
 g=mean(gate,on)+mean(gate,off)+.55*(mean(gate,first)+mean(gate,end))
 geo_bce=F.binary_cross_entropy_with_logits(xgeo,geo.float(),reduction="none")
 gg=mean(geo_bce,geo)+.36*mean(geo_bce,v&~geo)
 # Raw positive force and geometry help train before hard gating classifies every frame.
 # The actual eight-D packet still drives the direct loss.
 scale=y.new_tensor([1.,.024,1.,1.,1.,.20,.20,.20])
 diff=(out-y)/scale
 error=F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.035,reduction="none")
 f=mean(error[...,1],on)+.22*mean(error[...,1],off)+.22*mean(error[...,1],first)
 direct_geo=error[...,2:].mean(-1)
 rforce=head.amplitude(r[...,1])
 raw_f=F.smooth_l1_loss((rforce-y[...,1])/.024,torch.zeros_like(gl),beta=.035,reduction="none")
 raw_p=F.smooth_l1_loss(r[...,5:8],y[...,5:8]/.20,beta=.035,reduction="none").mean(-1)
 raw_d=F.smooth_l1_loss(F.normalize(r[...,2:5],dim=-1,eps=1.e-7),y[...,2:5],beta=.035,reduction="none").mean(-1)
 recon=(2.2*f+4.2*mean(direct_geo,geo)+.25*mean(direct_geo,off)
        +.55*mean(raw_f,on)+1.4*mean(raw_p+raw_d,geo))
 latent_size=.00020*mean(z.square().mean(-1),v)
 total=.65*g+.16*gg+recon+latent_size
 return total,dict(gate=g,geometry_gate=gg,force=f,reconstruction=recon,latent_regularizer=latent_size)

def stat(arr):
 x=np.concatenate(arr)
 assert np.isfinite(x).all()
 return dict(n=x.size,mae=float(x.mean(dtype=np.float64)) if x.size else None,
     p95=float(np.quantile(x,.95)) if x.size else None,max=float(x.max()) if x.size else None)

@torch.inference_mode()
def scores(t1,head,d):
 t1.eval();head.eval();metrics=defaultdict(list)
 p={k:0 for k in ("frames","on","off","miss","false","first","first_miss","end","end_false","dry_frames","dry_false","dry_ep","dry_over10_ep","geom","geom_pred_invalid")}
 for i in range(0,len(d.x),24):
  y=d.x[i:i+24];v=d.v[i:i+24];no=v&d.dry[i:i+24,None]
  z=t1(y);assert z.shape==(*y.shape[:2],16)
  pred=head(z);assert pred.shape==y.shape
  assert not (pred[...,1:][(pred[...,0]<.5)&v]!=0).any()
  on=v&(y[...,0]>.5);off=v&~on;est=v&(pred[...,0]>.5)
  first=d.first[i:i+24];end=d.end[i:i+24]
  geo=on&(y[...,2:5].norm(dim=-1)>.5)
  err=(pred-y).abs();force=pred[...,1]*d.cfg[1]
  measures={"gate":err[...,0][v],"normal_N":err[...,1][on]*d.cfg[1],"raw_no_ball_N":force[no]}
  for j,k in enumerate(NAMES[2:],2):measures[k]=err[...,j][geo]*(1000 if j>=5 else 1)
  dp=(pred[...,5:8]-y[...,5:8]).norm(dim=-1)*1000
  f=pred[...,2:5];t=y[...,2:5]
  a=torch.rad2deg(torch.atan2(torch.linalg.cross(f,t).norm(dim=-1),(f*t).sum(dim=-1)))
  a=torch.where(f.norm(dim=-1)>.5,a,180.)
  measures.update(point_l2_mm=dp[geo],direction_deg=a[geo])
  for k,w in measures.items():metrics[k].append(w.cpu().numpy())
  cc=dict(frames=v,on=on,off=off,miss=on&~est,false=off&est,first=first,first_miss=first&~est,
      end=end,end_false=end&est,dry_frames=no,dry_false=no&est,dry_ep=no.any(1),dry_over10_ep=(no&(force>=10)).any(1),
      geom=geo,geom_pred_invalid=geo&(f.norm(dim=-1)<.5))
  for k,w in cc.items():p[k]+=int(w.sum())
 p["metrics"]={k:stat(x) for k,x in metrics.items()}
 for k in NAMES[2:]:assert p["metrics"][k]["n"]==p["geom"]
 assert p["metrics"]["normal_N"]["n"]==p["on"] and p["metrics"]["gate"]["n"]==p["frames"]
 return p
def gates(d):
 s=d["metrics"]
 return dict(no_miss=d["miss"]==0,no_false=d["false"]==0,no_ball_packets=d["dry_false"]==0,
     normal=s["normal_N"]["p95"]<=LIMITS["force_N"],
     direction=all(s[k]["p95"]<=LIMITS["dir"] for k in NAMES[2:5]),
     point=all(s[k]["p95"]<=LIMITS["point_mm"] for k in NAMES[5:8]))
def rank(D):
 def line(d):
  ck=gates(d);x=d["metrics"]
  return sum(not a for a in ck.values()), (2*d["miss"]+d["false"]),     sum([(x[k]["p95"]/LIMITS["dir"]+.25*x[k]["mae"]/LIMITS["dir"]) for k in NAMES[2:5]])/3+     sum([(x[k]["p95"]/LIMITS["point_mm"]+.25*x[k]["mae"]/LIMITS["point_mm"]) for k in NAMES[5:8]])/3+     (x["normal_N"]["p95"]+.25*x["normal_N"]["mae"])/LIMITS["force_N"]
 a=[line(d) for d in D.values()]
 return sum(t[0] for t in a),int(sum(t[1] for t in a)),float(np.mean([t[2] for t in a])+.25*max(t[2] for t in a))
def setup(a,split):
 d={g:Data(a.data,g,split) for g in GR}
 cfg={v.cfg for v in d.values()};assert len(cfg)==1
 f,w,c,ema=next(iter(cfg))
 return d,T1().to(DEV),ForceHead(f/w,c).to(DEV),dict(force_gate_N=f,weight_N=w,clip=c,native_label_ema=ema)
def save(path,T,H,conf,k):
 t=path.with_suffix(".tmp")
 torch.save(dict(t1_state=T.state_dict(),head_state=H.state_dict(),conf=conf,
      contracts={"teacher_in":8,"latent":16,"head_out":8,"internal_latent_history":4},
      best_update=k,policy_unchanged=True,no_TCN=True),t)
 os.replace(t,path)
def full(T,H,D):return {g:scores(T,H,z) for g,z in D.items()}
def fit(a):
 train,T,H,conf=setup(a,"train")
 dev={g:Data(a.data,g,"dev") for g in GR}
 for g in GR:assert set(train[g].meta["lane_ids"]).isdisjoint(dev[g].meta["lane_ids"])
 opt=torch.optim.AdamW([*T.parameters(),*H.parameters()],lr=.0025,weight_decay=3.e-5)
 allparams=[*T.parameters(),*H.parameters()]
 assert set(id(q) for p in opt.param_groups for q in p["params"])==set(id(p) for p in allparams)
 dump(a.out/"PREFLIGHT.json",dict(train={g:d.meta for g,d in train.items()},dev={g:d.meta for g,d in dev.items()},
       conf=conf,t1_params=sum(p.numel() for p in T.parameters()),head_params=sum(p.numel() for p in H.parameters()),
       loss_contract="real unperturbed final native 8D",phase_checks=LIMITS))
 best=None;st=time.time();name=a.out/"t1_forcehead.pt"
 for j in range(1,a.steps+1):
  g=("B1","B2","C")[(j-1)%3]
  lr=.00018+.00232*(1+math.cos(math.pi*(j-1)/a.steps))/2
  for p in opt.param_groups:p["lr"]=lr
  T.train();H.train()
  L,terms=loss(T,H,train[g].draw())
  opt.zero_grad(set_to_none=True);L.backward()
  gt=float(sum(p.grad.square().sum() for p in T.parameters()).sqrt())
  gh=float(sum(p.grad.square().sum() for p in H.parameters()).sqrt())
  assert math.isfinite(gt) and math.isfinite(gh) and torch.isfinite(L)
  if j==1:
   assert gt>0 and gh>0
   dump(a.out/"GRADIENT_AUDIT.json",dict(t1=gt,head=gh))
  gn=torch.nn.utils.clip_grad_norm_(allparams,8.);assert torch.isfinite(gn)
  opt.step()
  app(a.out/"loss.jsonl",dict(update=j,grade=g,loss=n(L),lr=lr,
     encoder_gradient=gt,head_gradient=gh,parts={k:n(v) for k,v in terms.items()},elapsed_s=int(time.time()-st)))
  if j%a.every and j!=a.steps:continue
  D=full(T,H,dev);r=rank(D)
  row=dict(update=j,rank=r,metrics=D,checks={g:gates(x) for g,x in D.items()})
  app(a.out/"validation.jsonl",row);dump(a.out/"STATUS.json",row)
  print("DEV",j,r,{g:(x["miss"],x["false"],round(x["metrics"]["normal_N"]["p95"],3),round(x["metrics"]["point_l2_mm"]["p95"],3)) for g,x in D.items()},flush=True)
  if best is None or r<tuple(best["rank"]):
   save(name,T,H,conf,j);best=row;dump(a.out/"DEV_SELECTED.json",row)
 assert best
 dump(a.out/"DONE.json",dict(updates=a.steps,selected=best,checkpoint_sha=sha(name)))
 print("FIT_DONE",a.steps,best["update"],flush=True)

@torch.inference_mode()
def verify(T,H,model,d):
 T.eval();H.eval()
 # Parity on a contact-containing slice. Future values must not change any earlier output.
 idx=int(torch.argmax((d.x[...,0]>.5).sum(1)))
 xx=d.x[idx:idx+1]
 v=d.v[idx];last=int(v.sum())
 first=int((xx[0,:,0]>.5).nonzero().min());lo=max(0,first-8);hi=min(last,lo+95)
 y=xx[:,lo:hi].clone();z=T(y);a=H(z)
 state=z.new_zeros((1,3,16));ys=[]
 for i in range(z.shape[1]):
  q,state=H.step(z[:,i],state)
  ys.append(q)
 est=torch.stack(ys,1)
 torch.testing.assert_close(est,a,atol=3.e-6,rtol=4.e-6)
 mid=max(1,y.size(1)//2);z2=z.clone();z2[:,mid:]+=1
 torch.testing.assert_close(H(z2)[:,:mid],a[:,:mid],atol=0,rtol=0)
 yreset,sreset=H.step(z[:,0],z.new_ones((1,3,16)),reset=torch.ones((1,),dtype=torch.bool,device=DEV))
 assert not yreset.any() and not sreset.any()
 idxs=[max(0,lo-1),lo,hi-1]
 return dict(causal_prefix_equal=True,batch_vs_single_max_delta=n((est-a).abs().max()),reset_output_zero=True,
       actual_input8D=8,latent16D=z.shape[-1],actor_output8D=a.shape[-1],tested_frames=hi-lo)

def test(a):
 D,T,H,conf=setup(a,"blind");pf=read(a.fit/"PREFLIGHT.json")
 for g,z in D.items():
  assert z.meta["each"]==64 and all(z.meta["seed"]!=pf[s][g]["seed"] for s in ("train","dev"))
 assert conf==pf["conf"]
 f=a.fit/"t1_forcehead.pt";done=read(a.fit/"DONE.json")
 assert sha(f)==done["checkpoint_sha"]
 m=torch.load(f,map_location=DEV,weights_only=True)
 T.load_state_dict(m["t1_state"],strict=True);H.load_state_dict(m["head_state"],strict=True)
 R=full(T,H,D);checks={g:gates(x) for g,x in R.items()}
 parity={g:verify(T,H,m,d) for g,d in D.items()}
 dump(a.out/"SUMMARY.json",dict(grades=R,checks=checks,passed={g:all(x.values()) for g,x in checks.items()},
    inference_parity=parity,source={g:d.meta for g,d in D.items()},hparams=conf,quality_targets=LIMITS,
    checkpoint_sha=sha(f),selected=done["selected"]["update"],TCN_trained=False,Actor_trained=False))
 print("BLIND_DONE",{g:all(x.values()) for g,x in checks.items()},flush=True)
if __name__=="__main__":
 p=ArgumentParser()
 p.add_argument("--mode",choices=("fit","test"),required=True)
 for k in ("data","out","fit"):p.add_argument("--"+k,type=Path,required=True)
 p.add_argument("--steps",type=int,default=TOTAL);p.add_argument("--every",type=int,default=300)
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(2);torch.manual_seed(2624401);torch.set_float32_matmul_precision("highest")
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 (fit if a.mode=="fit" else test)(a)
