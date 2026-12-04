"""Point precision refinement using only the original fit/development partition."""
from pathlib import Path
import argparse,math,time
import torch
import torch.nn.functional as F
import train_native_head as m
GR=m.GR
if __name__=="__main__":
 p=argparse.ArgumentParser()
 for k in ("data","out","old"):p.add_argument("--"+k,type=Path,required=True)
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(2);torch.manual_seed(2624501);torch.set_float32_matmul_precision("highest")
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 tr,T,H,conf=m.setup(a,"train");dev={g:m.Data(a.data,g,"dev") for g in GR}
 old=a.old/"t1_forcehead.pt";info=m.read(a.old/"DONE.json");pf=m.read(a.old/"PREFLIGHT.json")
 assert m.sha(old)==info["checkpoint_sha"] and conf==pf["conf"]
 for g in GR:
  assert tr[g].meta==pf["train"][g] and dev[g].meta==pf["dev"][g]
 warm=torch.load(old,map_location=m.DEV,weights_only=True)
 T.load_state_dict(warm["t1_state"]);H.load_state_dict(warm["head_state"])
 pf=dict(pf,refine_from_sha=m.sha(old),stage1_updates=info["updates"],intent="improve point reconstruction from true native 8D only")
 m.dump(a.out/"PREFLIGHT.json",pf)
 stem=a.out/"t1_forcehead.pt"
 opt=torch.optim.AdamW([*T.parameters(),*H.parameters()],lr=.00048,weight_decay=1.e-5)
 z=m.full(T,H,dev)
 best=dict(update=0,cumulative_update=info["updates"],rank=m.rank(z),metrics=z,checks={g:m.gates(x) for g,x in z.items()})
 m.save(stem,T,H,conf,info["updates"])
 m.dump(a.out/"DEV_BASELINE.json",best)
 start=time.time();steps=2400
 for k in range(1,steps+1):
  key=("B1","B2","C")[(k-1)%3]
  T.train();H.train()
  for group in opt.param_groups:group["lr"]=.000065+.000415*(1+math.cos(math.pi*(k-1)/steps))/2
  batch=tr[key].draw();y,v,first,end=batch
  L,parts=m.loss(T,H,batch)
  zi=T(y);q=H.raw(zi);est=H.decode(q,True)[0]
  geo=v&(y[...,0]>.5)&(y[...,2:5].norm(dim=-1)>.5)
  d=(est[...,5:8]-y[...,5:8])/.018
  r=(q[...,5:8]*.20-y[...,5:8])/.018
  f=lambda r:F.smooth_l1_loss(r,torch.zeros_like(r),beta=.115,reduction="none")
  pt=m.mean(f(d).sum(-1),geo)+.45*m.mean(f(r).sum(-1),geo)+.12*m.mean(f(d).sum(-1),geo&first)
  Q=L+1.8*pt
  opt.zero_grad(set_to_none=True);Q.backward()
  gn=torch.nn.utils.clip_grad_norm_([*T.parameters(),*H.parameters()],8.)
  assert torch.isfinite(Q) and torch.isfinite(gn)
  opt.step()
  m.app(a.out/"loss.jsonl",dict(update=k,grade=key,main=m.n(L),point=m.n(pt),total=m.n(Q),gradient=m.n(gn),elapsed_s=int(time.time()-start)))
  if k%240 and k!=steps:continue
  v=m.full(T,H,dev);rank=m.rank(v)
  rec=dict(update=k,cumulative_update=info["updates"]+k,rank=rank,metrics=v,checks={g:m.gates(x) for g,x in v.items()})
  m.app(a.out/"validation.jsonl",rec)
  print("REFINE_DEV",k,rank,{g:[round(x["metrics"][k0]["p95"],3) for k0 in ("point_x_mm","point_y_mm","point_z_mm")] for g,x in v.items()},flush=True)
  if tuple(rank)<tuple(best["rank"]):
   best=rec;m.save(stem,T,H,conf,rec["cumulative_update"]);m.dump(a.out/"DEV_SELECTED.json",best)
 m.dump(a.out/"DONE.json",dict(updates=steps,selected=best,stage1_updates=info["updates"],checkpoint_sha=m.sha(stem)))
 print("REFINE_DONE",steps,best["update"],flush=True)
