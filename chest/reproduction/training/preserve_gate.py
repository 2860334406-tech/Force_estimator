"""Optional stage 3 revision with the existing gate and all shared hidden weights bitwise frozen."""
from argparse import ArgumentParser
import math,time
import torch
from torch.nn import functional as F
import stages as s
a=s.a
Q=s.Q
DIR=Q/'03_preserve_gate'
ROWNAMES=tuple(f'{x}.{y}' for x in ('linear','net.4','filter.2') for y in ('weight','bias'))

def constrain(H):
 H.eval().requires_grad_(False)
 opts=[]
 for k,v in H.named_parameters():
  if k in ROWNAMES:
   assert v.size(0)==9
   v.requires_grad_(True)
   mask=v.new_ones((9,)+(1,)*(v.ndim-1))
   mask[0]=0.;mask[8]=0.
   v.register_hook(lambda g,m=mask:g*m)
   opts.append(v)
 assert len(opts)==6
 return opts

def verify_mask(H,origin):
 for k,w in H.state_dict().items():
  q=origin[k]
  if k in ROWNAMES:
   assert torch.equal(w[[0,8]],q[[0,8]])
  else:assert torch.equal(w,q)
 assert any(not torch.equal(w,origin[k]) for k,w in H.state_dict().items())

def obj(H,z,y,d):
 q=H.raw(z)[:,-1]
 yt=y[:,-1]
 on=yt[:,0]>.5;ge=on&(yt[:,2:5].norm(dim=-1)>.5)
 amp=H.amplitude(q[:,1])*d.weight
 direc=F.normalize(q[:,2:5],dim=-1,eps=1.e-7)
 point=q[:,5:8]*.20
 yforce=yt[:,1]*d.weight
 force=s.avg(s.robust((amp-yforce)/2.5),on)
 excess=s.avg(s.robust((amp-H.force_floor*d.weight).clamp_min(0)/2.8),~on)
 high=s.avg(s.robust((amp-8.).clamp_min(0)/3),~on)
 ddir=s.avg(s.robust((direc-yt[:,2:5])/.10).mean(-1),ge)
 dp=s.avg(s.robust((point-yt[:,5:8])/.015).mean(-1),ge)
 total=force+.7*excess+.6*high+.85*ddir+1.4*dp
 return total,dict(force=force,off_force=excess,off_force_tail=high,direction=ddir,point=dp)

def no_regression_gates(before,after,force_guard=True):
 for g in a.GR:
  old=before[g]['counts'];new=after[g]['counts']
  for k in ('miss','first_miss','false','pre_false','release_false','dry_false','geometry_missing','head_geometry_closed_despite_gate'):
   assert old[k]==new[k],(g,k,old[k],new[k])
  if force_guard and new['dry_over10']>old['dry_over10']:return False
 return True

def metric(D):
 pc=[]
 for q in D.values():
  n=q['channels']['force_N']
  d=q['direction_angle_deg_valid'] if 'direction_angle_deg_valid' in q else q['angle_deg_valid']
  p=q['point_l2_mm_valid']
  pc.append(.8*n['mae']+.09*n['p95']+.055*d['mae']+.008*d['p95']+.022*p['mae']+.010*p['p95'])
 return sum(pc)/len(pc)

def fit(o,T,H,S,M,stage2,c,scale):
 paths,_,_=s.get_paths(o)
 D=s.sources(paths,T,c)
 M.requires_grad_(False).eval()
 origin={k:v.clone() for k,v in H.state_dict().items()}
 cached={sp:{g:s.session_z(M,d) for g,d in packs.items()} for sp,packs in D.items()}
 a.dump(DIR/'MINING.json',s.refresh(M,H,D['train'],scale,3,cached['train']))
 def scores():
  return {g:s.summary(M,T,H,d,scale,cached['dev'][g]) for g,d in D['dev'].items()}
 base=scores()
 a.dump(DIR/'BASE.json',base)
 oldscore=metric(base)
 best=oldscore
 opt=torch.optim.AdamW(constrain(H),lr=.00035,weight_decay=0.0)
 ps=[v for v in H.parameters() if v.requires_grad]
 closest=None
 at=0
 torch.manual_seed(2627793)
 start=time.monotonic()
 for j in range(1,o.steps+1):
  g=a.GR[(j-1)%3];d=D['train'][g]
  select=d.draw(114)
  z,gt,y,_=s.passage(d,select,None,cached['train'][g])
  L,info=obj(H,z,y,d)
  replay,_=obj(H,gt,y,d)
  total=L+.15*replay
  lr=.00006+.00032*(1+math.cos(math.pi*(j-1)/o.steps))/2
  for q in opt.param_groups:q['lr']=lr
  opt.zero_grad(set_to_none=True)
  total.backward()
  grad=torch.nn.utils.clip_grad_norm_(ps,5.)
  assert torch.isfinite(grad) and torch.isfinite(total)
  assert all(q.grad is None for q in T.parameters()) and all(q.grad is None for q in M.parameters())
  opt.step()
  if j==1:
   assert grad>0
   verify_mask(H,origin)
  row=dict(update=j,grade=g,loss=s.n(total),gradient=s.n(grad),elapsed_s=time.monotonic()-start,replay=s.n(replay),
   parts={k:s.n(v) for k,v in info.items()})
  a.append(DIR/'LOSS.jsonl',row)
  if j==1 or j%100==0:a.dump(DIR/'STATUS.json',row)
  if j%o.every and j!=o.steps:continue
  verify_mask(H,origin)
  R=scores();rank=metric(R);valid=no_regression_gates(base,R)
  also=R['C']['dry_N']['max']<=max(9.95,base['C']['dry_N']['max'])
  row=dict(update=j,rank=rank,retains_gates=valid,c_dry_guard=also,grades=R)
  a.append(DIR/'DEV.jsonl',row)
  print('PRESERVE_DEV',j,rank,valid,also,s.brief(R),flush=True)
  if valid and also and rank<best:
   best=rank;at=j;closest=row
   assert s.same(M.state_dict(),stage2['tcn_state'])
   s.save(DIR/'candidate.pt',dict(tcn_state=M.state_dict(),head_state=H.state_dict(),t1_state=T.state_dict(),conf=c,
       latent_scale=scale,stage=3,update=j,teacher_sha=a.TEACHER_SHA,architecture_changed=False,gate_preserved=True,no_PPO=True))
   a.dump(DIR/'SELECTED.json',row)
 if closest is None:raise RuntimeError('no gate-preserving improvement')
 a.dump(DIR/'DONE.json',dict(selected=at,score=best,base_score=oldscore,weight_sha=a.sha(DIR/'candidate.pt'),
  tcn_sha_in_stage2=a.sha(Q/S['stage2']),changed_rows=[1,2,3,4,5,6,7],unchanged_gate_rows=[0,8],train_step=o.steps))
 print('PRESERVE_FIT_DONE',at,flush=True)

@torch.no_grad()
def blind(o,T,H,S,M,stage2,c,scale):
 cand=s.state(DIR/'candidate.pt')
 assert a.sha(DIR/'candidate.pt')==a.read(DIR/'DONE.json')['weight_sha']
 assert s.same(M.state_dict(),cand['tcn_state'])
 present=s.clone_head(H,cand['head_state'])
 verify_mask(present,H.state_dict())
 old_arch=s.state(Q/S['stage3'])
 assert s.same(M.state_dict(),old_arch['tcn_state'])
 old_head=s.clone_head(H,old_arch['head_state'])
 start=s.state(s.ROOT.parent/'fit/student.pt')
 origM=s.build_student(start['tcn_state'])
 _,origH,_=a.load_truth(o.teacher)
 cases={'initial':(origM,origH),'gate_stage2':(M,H),'unconstrained_stage3':(M,old_head),'preserved_stage3':(M,present)}
 def cohorts(base):
  return {g:s.Source([a.Data(base,g,'blind',c)],T,c) for g in a.GR}
 data=cohorts(s.ROOT/'data_confirm')
 assert all(d.partmeta[0]['each']==64 and d.partmeta[0]['seed'] in range(2627701,2627704) for d in data.values())
 base_task={g:s.session_z(M,d) for g,d in data.items()}
 R={}
 for k,(m,h) in cases.items():
  R[k]={g:s.summary(m,T,h,d,scale,z=None if k=='initial' else base_task[g]) for g,d in data.items()}
  print('CONFIRM',k,s.brief(R[k]),flush=True)
 no_regression_gates(R['gate_stage2'],R['preserved_stage3'],False)
 single=s.Source([a.Data(s.ROOT.parent/'data','C','blind',c)],T,c)
 kc={}
 for k,(m,h) in cases.items():kc[k]=s.summary(m,T,h,single,scale)
 no_regression_gates({'B1':kc['gate_stage2'],'B2':kc['gate_stage2'],'C':kc['gate_stage2']},
  {'B1':kc['preserved_stage3'],'B2':kc['preserved_stage3'],'C':kc['preserved_stage3']},False)
 a.dump(DIR/'CONFIRM.json',dict(stages=R,source={g:d.meta for g,d in data.items()},replay_known_old_C=kc,
   candidate_sha=a.sha(DIR/'candidate.pt'),immutable_gate_checked=True,no_PPO=True))
 print('PRESERVE_CONFIRM_DONE',flush=True)

def main():
 p=ArgumentParser()
 p.add_argument('--mode',choices=('fit','blind'),required=True)
 p.add_argument('--teacher',required=True,type=s.Path)
 p.add_argument('--steps',default=2600,type=int)
 p.add_argument('--every',default=520,type=int)
 o=p.parse_args()
 torch.set_num_threads(2)
 torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 DIR.mkdir(exist_ok=True)
 T,H,c=a.load_truth(o.teacher)
 S=a.read(Q/'TRAIN_DONE.json')
 stage2=s.state(Q/S['stage2'])
 assert s.same(stage2['head_state'],H.state_dict())
 M=s.build_student(stage2['tcn_state'])
 scale=stage2['latent_scale']
 (fit if o.mode=='fit' else blind)(o,T,H,S,M,stage2,c,scale)
if __name__=='__main__':main()
