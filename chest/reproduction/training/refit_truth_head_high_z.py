"""Read-only simulator labels. Refit just the two instantaneous Z readout rows."""
import argparse, hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
import train_native_head as ref
from native8_model import T1, ForceHead

KEYS=('linear.weight','linear.bias','net.4.weight','net.4.bias')
OLD_SHA='729c431d95913cbe317ff220a0bc98df54a4c9728cc4ef169434c033ea2a5031'
ACTOR_SHA='82ddfe95ee383cd4cf62c65d6f080a46138ad43fbdd92f19e28d9272ea4e0d33'
ALL=tuple(ref.GR)
CUTS=(190,195,200,210,220)

def wetmask(d):
 y=d.x
 return d.v & (y[...,0]>.5) & (torch.linalg.vector_norm(y[...,2:5],dim=-1)>.5)

def combine(pieces):
 out=SimpleNamespace(**{k:torch.cat([getattr(d,k) for d in pieces]) for k in ('x','v','dry')})
 assert len({p.cfg for p in pieces})==1
 out.cfg=pieces[0].cfg
 on=out.v&(out.x[...,0]>.5)
 out.first=on&~ref.prev(on)
 out.end=out.v&~on&ref.prev(on)
 out.seed_manifest=[p.meta for p in pieces]
 return out

def raw_data(path,g):
 pair=ref.read(path/f'{g}.pair.json')
 assert pair['matched_initial_and_action']
 packs=[]
 cfg=set()
 for arm in ('wet','dry'):
  f=path/f'{g}.{arm}.npz'
  md=ref.read(f.with_suffix('.json'))
  assert md['sha256']==ref.sha(f) and md['actor_sha']==ACTOR_SHA
  assert md['original_native_actor'] and not md['driver_estimator'] and md['seed']==pair['seed']
  cfg.add(tuple(md[k] for k in ('gate_N','weight_N','clip','ema')))
  with np.load(f,allow_pickle=False) as r:
   x,v,p=r['clean8'],r['valid'],r['peak']
  assert len(x)==pair['n'] and np.isfinite(x).all() and np.isfinite(p).all()
  v=v&(np.cumsum((p>200)&v,axis=1)==0)
  if arm=='dry':
   assert not x.any() and not p.any()
  assert not np.any(x[(x[...,0]<.5)&v])
  packs.append((np.where(v[...,None],x,0.),v,np.full(len(x),arm=='dry',bool)))
 assert len(cfg)==1
 q=SimpleNamespace(**{k:torch.as_tensor(np.concatenate(vals),device=ref.DEV) for k,vals in zip(('x','v','dry'),zip(*packs))})
 q.cfg=cfg.pop()
 q.meta=dict(seed=pair['seed'],grade=g,each=pair['n'],source=str(path.relative_to(HERE)))
 assert all(q.meta['seed']!=int(s) for s in (2624311,2624312,2624313,2624381,2624382,2624383,2624471,2624472,2624473))
 return q

def newer(group,g):
 return [raw_data(path,g) for path in sorted((HERE/'data'/group).glob('*')) if (path/f'{g}.pair.json').is_file()]

@torch.inference_mode()
def xy(T,H,d):
 chunks=defaultdict(list)
 for j in range(0,len(d.x),24):
  ys=d.x[j:j+24]; m=wetmask(d)[j:j+24]
  z=T(ys)
  q=H(z)
  h=H.net[:-1](z[m])
  one=torch.ones_like(z[m][:,:1])
  mat=torch.cat((z[m],one,h,one),dim=-1)
  assert (q[...,0][m]==1).all() and (q[...,2:5][m].norm(dim=-1)>.5).all()
  vals=(mat,(ys[...,7][m]-q[...,7][m])*1000,ys[...,7][m]*1000)
  for k,a in zip(('x','y','z'),vals):chunks[k].append(a.cpu().numpy().astype('float64'))
 return {k:np.concatenate(v) for k,v in chunks.items()}

def checkpoint(path):
 m=torch.load(path,map_location=ref.DEV,weights_only=True)
 c=m['conf']
 t=T1().to(ref.DEV).eval()
 h=ForceHead(c['force_gate_N']/c['weight_N'],c['clip']).to(ref.DEV).eval()
 t.load_state_dict(m['t1_state'],strict=True)
 h.load_state_dict(m['head_state'],strict=True)
 return t,h,m

def measurements(e,z):
 cuts=(-np.inf,*CUTS,np.inf)
 ans={}
 for lo,hi in [(-np.inf,np.inf),(200,np.inf),*zip(cuts,cuts[1:])]:
  mask=(lo<=z)&(z<hi)
  a=e[mask]
  row={'n':len(a),'above3':int((np.abs(a)>3).sum()),'above5':int((np.abs(a)>5).sum())}
  if len(a):
   row.update(mae=float(np.abs(a).mean()),bias=float(-a.mean()),p95=float(np.percentile(np.abs(a),95)),max=float(np.abs(a).max()))
  ans[f'{lo:g}:{hi:g}']=row
 return ans

@torch.inference_mode()
def coverage(d):
 mask=wetmask(d)
 z=d.x[...,7]*1000
 ans={'wet_episodes':int((~d.dry).sum()),'dry_episodes':int(d.dry.sum()),'frames':int(mask.sum()),
 'truth_z_min_mm':float(z[mask].min()),'truth_z_max_mm':float(z[mask].max())}
 for cut in CUTS:
  m=mask&(z>=cut)
  ans['gte'+str(cut)]={'frames':int(m.sum()),'episodes':int(m.any(1).sum()),'segments':int((m&~ref.prev(m)).sum())}
 return ans

def delta_to_head(H,coef):
 h=ForceHead(H.force_floor,H.force_clip).to(ref.DEV).eval()
 h.load_state_dict(H.state_dict())
 coef=torch.from_numpy(coef/200).to(ref.DEV,dtype=torch.float32)
 with torch.no_grad():
  h.linear.weight[7].add_(coef[:16])
  h.linear.bias[7].add_(coef[16])
  h.net[-1].weight[7].add_(coef[17:81])
  h.net[-1].bias[7].add_(coef[81])
 for k,p in h.state_dict().items():
  orig=H.state_dict()[k]
  if k in KEYS:
   assert torch.equal(torch.cat((p[:7],p[8:])),torch.cat((orig[:7],orig[8:])))
  else:assert torch.equal(orig,p)
 return h

def cands(train,dev):
 # Only train examples build the normal equations. Dev determines ridge and high-Z weight.
 X=np.concatenate([train[g]['x'] for g in ALL])
 Y=np.concatenate([train[g]['y'] for g in ALL])
 Z=np.concatenate([train[g]['z'] for g in ALL])
 std=np.maximum(X.std(0),.04)
 std[[16,81]]=1
 Q=X/std
 mat=[]
 for mult in [1.,2.,4.,8.,16.]:
  weights=np.where(Z>=200.,mult,np.where(Z>=195.,np.sqrt(mult),1.))
  Xw=Q*np.sqrt(weights[:,None])
  S=Xw.T@Xw
  b=Q.T@(weights*Y)
  diag=np.eye(S.shape[0])
  for lam in [1.e-7,3.e-7,1.e-6,3.e-6,1.e-5,3.e-5,1.e-4,3.e-4,1.e-3]:
   coef=np.linalg.solve(S+lam*len(X)*diag,b)/std
   P={g:measurements(dev[g]['y']-dev[g]['x']@coef,dev[g]['z']) for g in ALL}
   whole=[P[g]['-inf:inf'] for g in ALL];high=P['B2']['200:inf']
   fail=sum(p['p95']>3 for p in [*whole,high])
   rank=(fail, max(p['p95'] for p in [*whole,high]),sum(p['mae'] for p in whole)+high['mae'])
   mat.append(dict(mult=mult,lam=lam,rank=rank,metrics=P))
   yield mat[-1],coef

@torch.inference_mode()
def compare(T,H,J,d):
 sums=dict(n=0,other7_max=0.,above3_frames=0,above3_episodes=0,old_above3_episodes=0)
 for j in range(0,len(d.x),24):
  x=d.x[j:j+24]; valid=d.v[j:j+24]; geo=wetmask(d)[j:j+24]; z=T(x)
  p,q=H(z),J(z)
  diff=(p-q)[valid][:,:7].abs().max().item()
  assert diff==0.0, diff
  new=(((q[...,7]-x[...,7]).abs()*1000)>3)&geo
  old=(((p[...,7]-x[...,7]).abs()*1000)>3)&geo
  sums['n']+=valid.sum().item()
  sums['above3_frames']+=new.sum().item()
  sums['above3_episodes']+=new.any(1).sum().item()
  sums['old_above3_episodes']+=old.any(1).sum().item()
 return sums

def main():
 pa=argparse.ArgumentParser()
 pa.add_argument('--mode',required=True,choices=('fit','blind'))
 pa.add_argument('--original',type=Path,required=True)
 a=pa.parse_args()
 assert ref.sha(a.original)==OLD_SHA
 ref.DEV='cuda:0' if torch.cuda.is_available() else 'cpu'
 torch.set_num_threads(2)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 T,H,m=checkpoint(a.original)
 out=HERE/'out'
 out.mkdir(exist_ok=True)
 if a.mode=='fit':
  oldbase=BASE/'archive/data'
  if not oldbase.exists():oldbase=BASE/'data'
  parts={sp:{g:[ref.Data(oldbase,g,sp)] for g in ALL} for sp in ('train','dev')}
  parts['train']['B2']+=newer('fit','B2')
  parts['dev']['B2']+=newer('dev','B2')
  assert len(parts['train']['B2'])==5 and len(parts['dev']['B2'])==3
  D={sp:{g:combine(ps) for g,ps in group.items()} for sp,group in parts.items()}
  V={sp:{g:coverage(d) for g,d in group.items()} for sp,group in D.items()}
  print(json.dumps(V,ensure_ascii=False),flush=True)
  for sp in ('train','dev'):
   assert V[sp]['B2']['gte200']['episodes']>=3, V
  assert set(d.meta['seed'] for d in parts['train']['B2'][1:]).isdisjoint(d.meta['seed'] for d in parts['dev']['B2'][1:])
  X={sp:{g:xy(T,H,d) for g,d in group.items()} for sp,group in D.items()}
  rows=[]; best=None
  for row,c in cands(X['train'],X['dev']):
   rows.append(row)
   if best is None or row['rank']<best['rank']:
    best=row;coef=c
  J=delta_to_head(H,coef)
  torch.save(m|dict(head_state=J.state_dict(),repair='B2 high-Z, instantaneous Z readout rows only',parent_sha256=OLD_SHA),out/'candidate.pt')
  report=dict(coverage=V,selection=best,sweep=rows,checkpoint_sha=ref.sha(out/'candidate.pt'),baseline_sha=OLD_SHA,
   baseline_dev={g:measurements(x['y'],x['z']) for g,x in X['dev'].items()},
   after_dev={g:measurements(q['y'],q['z']) for g,d in D['dev'].items() if (q:=xy(T,J,d))},
   fitted_module='ForceHead instantaneous point-z output only',
   untouched=['T1','TCN','Actor','gate','EMA','history filtering','remaining seven outputs'])
  ref.dump(out/'FIT.json',report)
  print('FIT_DONE',best['rank'],flush=True)
 else:
  log=ref.read(out/'FIT.json')
  assert ref.sha(out/'candidate.pt')==log['checkpoint_sha']
  K,J,new=checkpoint(out/'candidate.pt')
  assert all(torch.equal(x,K.state_dict()[k]) for k,x in T.state_dict().items())
  parts={g:newer('blind',g) for g in ALL}
  assert [len(parts[g]) for g in ALL]==[1,2,1]
  D={g:combine(p) for g,p in parts.items()}
  audit={}
  for g,d in D.items():
   q=xy(T,H,d); r=xy(T,J,d)
   base=ref.scores(T,H,d); cand=ref.scores(T,J,d)
   audit[g]=dict(coverage=coverage(d),baseline=base,candidate=cand,baseline_point_z=measurements(q['y'],q['z']),
    candidate_point_z=measurements(r['y'],r['z']),pair=compare(T,H,J,d),parity=ref.verify(T,J,new,d),checks=ref.gates(cand),source=d.seed_manifest)
  # Same already-seen blind cohort only as a marked retrospective replay, not used in selection.
  old_path=BASE/'point_refine/archive/data/blind'
  if not old_path.exists(): old_path=BASE/'point_refine/data/blind'
  retrospective=None
  if old_path.exists():
   old=combine([ref.Data(old_path.parent,'B2','blind')])
   x=xy(T,H,old); y=xy(T,J,old)
   retrospective=dict(before=measurements(x['y'],x['z']),after=measurements(y['y'],y['z']),pair=compare(T,H,J,old))
  ref.dump(out/'BLIND.json',dict(audit=audit,retrospective_old_B2=retrospective,
    checkpoint_sha=log['checkpoint_sha'],baseline_sha=OLD_SHA))
  print('BLIND_DONE',{g:(data['checks'],data['candidate_point_z']['200:inf']) for g,data in audit.items()},flush=True)

if __name__=='__main__':
 main()
