"""Explicit regression repair of a previously exposed C dry event. New C holdouts stay unseen."""
from argparse import ArgumentParser
from types import SimpleNamespace
import math,time
import torch
import torch.nn.functional as F
import stages as s
import preserve_gate as pg
a=s.a
R=s.ROOT
OUT=s.Q/'hard_c_repair'

def counts(g):
 return {k:v['counts'] for k,v in g.items()}

@torch.no_grad()
def known_stats(M,H,d):
 z=s.session_z(M,d)
 q=H(z); ix=d.partmeta[0]['each']+58
 m=d.v[ix]
 p=q[ix,:,1]*d.weight
 over=m&(p>10)
 return dict(seed=d.partmeta[0]['seed'],dry_lane=58,max_N=float(p[m].max()),over10=int(over.sum()),
   open=int((m&(q[ix,:,0]>.5)).sum()),labels_all_zero=not bool(d.y[ix,m].any()),target_frames=24)

def gate_metric(E):
 return s.score_gate(E)+.75*s.latent_rank(E)

def repair(o,T,H,M2,S2,c,scale):
 M=s.build_student(S2['tcn_state'])
 paths,old,_=s.get_paths(o)
 base=s.sources(paths,T,c)
 sp=R/'hard_train_source'
 sp.mkdir(exist_ok=True)
 q=sp/'fit'
 if not q.exists():q.symlink_to(R/'data_stress/stressfit',target_is_directory=True)
 extra={k:s.Source([a.Data(sp,'C',k,c)],T,c) for k in ('train','dev')}
 assert extra['train'].partmeta[0]['seed']==2628103
 assert set(extra['train'].partmeta[0]['lanes']).isdisjoint(extra['dev'].partmeta[0]['lanes'])
 ref=s.Source([a.Data(old,'C','blind',c)],T,c)
 lane=ref.partmeta[0]['each']+58
 assert ref.partmeta[0]['seed']==2626203 and ref.dry[lane] and not ref.y[lane].any() and not ref.pk[lane].any()
 ticks=torch.arange(98,161,device=a.DEV)
 ticks=ticks[ref.v[lane,ticks]]
 assert set(range(117,141)).issubset(ticks.tolist()) and not ref.on[lane,ticks].any()
 a.dump(OUT/'KNOWN_TRAIN_MASK.json',dict(seed=2626203,no_ball_lane=58,first=int(ticks.min()),last=int(ticks.max()),n=len(ticks)))
 ix=torch.stack((torch.full_like(ticks,lane),ticks),1)
 data=base['train']|{'C_extra':extra['train']}
 a.dump(OUT/'MINING.json',s.refresh(M,H,data,scale,2))
 M2.eval().requires_grad_(False)
 def validate():
  E={g:s.summary(M,T,H,d,scale) for g,d in base['dev'].items()}
  EC=s.summary(M,T,H,extra['dev'],scale)
  K=known_stats(M,H,ref)
  return E,EC,K
 B,BC,K0=validate()
 a.dump(OUT/'BASE.json',dict(dev=B,extra_dev=BC,known_training_case=K0))
 print('HARD_BASE',K0,s.brief(B),flush=True)
 best=None
 start=time.monotonic()
 for attempt in range(2):
  M.load_state_dict(S2['tcn_state'])
  opt=torch.optim.AdamW(M.parameters(),lr=.00013,weight_decay=2e-5)
  torch.manual_seed(2628237+attempt)
  for j in range(1,1601):
   M.train()
   g=('B1','B2','C','C_extra')[(j-1)%4];d=data[g]
   pick=d.draw(76)
   z,t,y,m=s.passage(d,pick,M)
   with torch.no_grad():anchor,_,_,_=s.passage(d,pick,M2)
   lag=s.latent_object(z,t,m,scale)
   keep=s.latent_object(z,anchor,m,scale)
   gl,_=s.gate_object(H,z,y,d,pick)
   ik=ix[torch.randint(len(ix),(18,),device=a.DEV)]
   zk,tk,yk,mk=s.passage(ref,ik,M)
   raw=H.raw(zk)[:,-1]
   hi=H.amplitude(raw[:,1])*ref.weight
   # Penalize the false opening as well as the spurious force-bearing latent.
   hard=(F.softplus(raw[:,0]+2.0)*(1+.06*(hi-5).clamp(0,30))).mean()+.35*s.latent_object(zk,tk,mk,scale)
   hard_w=.32 if attempt==0 else .57
   L=.76*lag+.82*keep+.16*gl+hard_w*hard
   lr=.000035+(.00013 if attempt==0 else .00016)*(1+math.cos(math.pi*(j-1)/1600))/2
   for group in opt.param_groups:group['lr']=lr
   opt.zero_grad(set_to_none=True);L.backward()
   grad=torch.nn.utils.clip_grad_norm_(M.parameters(),5.)
   assert torch.isfinite(grad) and torch.isfinite(L) and all(v.grad is None for v in H.parameters())
   if j==1:orig=M.head.weight.detach().clone()
   opt.step()
   if j==1:assert not torch.equal(orig,M.head.weight.detach())
   row=dict(attempt=attempt,update=j,grade=g,loss=s.n(L),latent=s.n(lag),anchor=s.n(keep),gate=s.n(gl),
    hard=s.n(hard),norm=s.n(grad),elapsed_s=time.monotonic()-start)
   a.append(OUT/'LOSS.jsonl',row)
   if j%100==0:a.dump(OUT/'STATUS.json',row)
   if j%400:continue
   E,EC,K=validate()
   rank=gate_metric(E)+.54*s.score_gate({'C':EC})
   guard=all(E[g]['counts']['dry_over10']<=B[g]['counts']['dry_over10'] for g in a.GR) and EC['counts']['dry_over10']<=BC['counts']['dry_over10']
   regress=all(E[g]['counts']['first_miss']<=B[g]['counts']['first_miss']+max(4,round(.025*B[g]['counts']['first'])) for g in a.GR)
   reasonable=gate_metric(E)<=1.18*gate_metric(B) and s.latent_rank(E)<=1.15*s.latent_rank(B)
   use=guard and regress and reasonable and K['over10']==0 and K['open']==0
   row=dict(update=j,attempt=attempt,rank=rank,pass_dev_guard=use,dev=E,extra_dev=EC,known_training_case=K)
   a.append(OUT/'DEV.jsonl',row)
   print('HARD_DEV',attempt,j,round(rank,5),use,K,s.brief(E),flush=True)
   if use and (best is None or rank<best['rank']):
    best=row
    s.save(OUT/'gate_candidate.pt',dict(tcn_state=M.state_dict(),head_state=H.state_dict(),latent_scale=scale,update=j,attempt=attempt,teacher_sha=a.TEACHER_SHA))
    a.dump(OUT/'SELECTED.json',row)
  if best is not None:break
 if best is None:
  a.dump(OUT/'DONE.json',dict(result='no admissible candidate'))
  raise RuntimeError('hard example repair not ready on development guards')
 a.dump(OUT/'DONE.json',dict(result='ok',update=best['update'],attempt=best['attempt'],sha=a.sha(OUT/'gate_candidate.pt')))
 print('HARD_GATE_COMPLETE',flush=True)

def holdouts(o,T,H,orig,final,c,scale):
 models={'initial':(s.build_student(orig['tcn_state']),H)}
 stage0=s.a.read(s.Q/'TRAIN_DONE.json')
 m2=s.state(s.Q/stage0['stage2'])
 p=s.state(s.Q/'03_preserve_gate/candidate.pt')
 h2=s.state(OUT/'gate_candidate.pt')
 models['prior_preserving']=(s.build_student(p['tcn_state']),s.clone_head(H,p['head_state']))
 models['hard_gate']=(s.build_student(h2['tcn_state']),s.clone_head(H,h2['head_state']))
 models['hard_head']=(s.build_student(final['tcn_state']),s.clone_head(H,final['head_state']))
 assert s.same(final['tcn_state'],h2['tcn_state']) and s.same(T.state_dict(),final['t1_state'])
 assert s.same(H.state_dict(),h2['head_state'])
 pg.verify_mask(models['hard_head'][1],H.state_dict())
 dir=R/'data_stress'
 paths=[]
 for name in ('stressblind_1','stressblind_2'):
  k=R/('redirect_'+name)
  k.mkdir(exist_ok=True)
  q=k/'blind'
  if not q.exists():q.symlink_to(dir/name,target_is_directory=True)
  paths.append(k)
 d=s.Source([a.Data(k,'C','blind',c) for k in paths],T,c)
 assert [p['seed'] for p in d.partmeta]==[2628203,2628303]
 assert [p['each'] for p in d.partmeta]==[256]*2
 old=s.Source([a.Data(R.parent/'data','C','blind',c)],T,c)
 previous=s.ROOT/'data_confirm'
 # Prior 64 per grade were already looked at, never used for optimizer or selection here.
 prior={g:s.Source([a.Data(previous,g,'blind',c)],T,c) for g in a.GR}
 z_hard=s.session_z(models['hard_gate'][0],d)
 z_prior={g:s.session_z(models['hard_gate'][0],x) for g,x in prior.items()}
 result={}
 for k,(m,h) in models.items():
  h.eval()
  z=z_hard if k in ('hard_gate','hard_head') else s.session_z(m,d)
  E=s.summary(m,T,h,d,scale,z)
  oldcase=known_stats(m,h,old)
  recheck={g:s.summary(m,T,h,x,scale,z_prior[g] if k in ('hard_gate','hard_head') else None) for g,x in prior.items()}
  result[k]=dict(new_C=E,old_C_training_case=oldcase,prior_confirm=recheck)
  print('HARD_FINAL',k,E['counts'],E['dry_N']['max'],oldcase,flush=True)
 same_gate=('miss','first_miss','false','dry_false','geometry_missing','pre_false','release_false')
 for key in same_gate:
  assert result['hard_gate']['new_C']['counts'][key]==result['hard_head']['new_C']['counts'][key],key
 a.dump(OUT/'STRESS_BLIND.json',dict(fresh_C=result,source=d.meta,
   prior_confirm_is_replay=True,known_old_case_used_in_hard_fit=True,final_sha=a.sha(OUT/'head/candidate.pt'),
   known_regression_data=a.read(OUT/'KNOWN_TRAIN_MASK.json')))

def main():
 p=ArgumentParser()
 p.add_argument('--teacher',type=s.Path,required=True)
 p.add_argument('--mode',choices=('gate','head','blind'),required=True)
 o=p.parse_args()
 torch.set_num_threads(2)
 torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 OUT.mkdir(exist_ok=True)
 T,H,c=a.load_truth(o.teacher)
 t=a.read(s.Q/'TRAIN_DONE.json')
 base=s.state(s.Q/t['stage2'])
 orig=s.state(R.parent/'fit/student.pt')
 M=s.build_student(base['tcn_state'])
 scale=base['latent_scale']
 if o.mode=='gate':
  return repair(o,T,H,M,base,c,scale)
 hard=s.state(OUT/'gate_candidate.pt')
 if o.mode=='head':
  pg.DIR=OUT/'head';pg.DIR.mkdir(exist_ok=True)
  m=s.build_student(hard['tcn_state'])
  opts=SimpleNamespace(steps=2100,every=420)
  sdone=dict(stage2=str((OUT/'gate_candidate.pt').relative_to(s.Q)))
  return pg.fit(opts,T,H,sdone,m,hard,c,scale)
 return holdouts(o,T,H,orig,s.state(OUT/'head/candidate.pt'),c,scale)
if __name__=='__main__':main()
