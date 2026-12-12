"""Run independently controlled, paired EXP-079 shoulder-ball simulations."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from g1_shoulder_estimator import ShoulderEstimator, ACTOR_SHA256, ESTIMATOR_SHA256

ARM=('truth','estimate')
FALL={'nonfoot_ground','root_height','torso_tilt'}
SPEEDS=(.12,.15)
HERE=Path(__file__).resolve().parents[1]

BUNDLE={
    'prior': ('prior.pt','70d48b25411b1bbb4590158854d6e8d248fbe68ea23d0a720d5c7f4abe843cdf'),
    'score_calibration': ('calibration.pt','8cea8b709b3c2c75856d97cb2f8c458ebd3172ea7a496255c6c282df56cfdfc6'),
    'action_reference': ('action_reference.json','ebe0fe2ba2e3627c0b8e65ececa94d0d821bb899cbfa578bffc49de33292485a'),
    'shared_score_reference': ('shared_reference.json','1c223d2ff19b5e6011b4d866be606a237532937f46b89eae82981cc63f8f31d9'),
    'gsi_pool': ('matched_evaluation_gsi.pt','f68acc1027855e0e46e0713aaad7ee58979910cc8105da3b9d4635d302f40fd9'),
}


def check(path,expected):
    with path.open('rb') as f:
        actual=file_digest(f,'sha256').hexdigest()
    if actual!=expected:
        raise ValueError(f"Incorrect bytes or Git LFS pointer: {path}")


@torch.inference_mode()
def record(env,vec,actor,cap,ball,worker,est,seed,arm,out,public_actor):
    import ball_benchmark as run
    n=env.num_envs
    h=env.max_episode_length
    assert (env.physics_dt,env.step_dt,h)==(.005,.02,600)
    rail=env._rail_controller
    speed=rail.cfg.reference_speed
    case=rail.case+(speed>.14).long()*4
    terms=list(env.termination_manager.active_terms)
    assert 'self_collision' in terms and 'emergency_force' not in terms
    now=monotonic()
    device=env.device
    obs,_=env.reset(seed=seed)
    obs=run.TensorDict(obs,batch_size=[n])
    inputs=torch.cat((env.sim.data.qpos._tensor,env.sim.data.qvel._tensor,rail.wait_left[:,None],obs['actor']),1)
    digest=sha256(inputs.cpu().numpy().tobytes()).hexdigest()
    active=torch.ones(n,dtype=torch.bool,device=device)
    complete=torch.zeros_like(active)
    unload=torch.zeros_like(active)
    hit=torch.zeros_like(active)
    event_time=torch.zeros(n,dtype=torch.long,device=device)
    end_time=event_time.clone()
    peak=torch.zeros(n,device=device)
    peak_shoulder=peak.clone()
    reasons=torch.zeros(n,len(terms),dtype=torch.bool,device=device)
    truth=torch.zeros(n,h,10,device=device)
    prediction=torch.zeros_like(truth)
    good=torch.zeros(n,h,dtype=torch.bool,device=device)
    hit_tick=torch.zeros_like(good)
    cache=dict()
    history=torch.zeros(n,4,8,device=device)
    route=torch.zeros(n,2,device=device)
    calls=0
    def hook(_module,args):
        nonlocal calls
        x,=args
        assert x.shape==(n,130) and torch.isfinite(x).all()
        assert torch.equal(x[:,96:128],cache['force']) and torch.equal(x[:,128:130],cache['route'])
        calls+=1
    hook_handle=actor.mlp[0].register_forward_pre_hook(hook)
    for k in range(h):
        aobs=obs['actor']
        if arm=='estimate':
            # Explicitly poison both native contact sources before creating the
            # Actor packet. The Policy sees a finite packet only after replacement.
            aobs=aobs.clone()
            aobs[:,96:128]=torch.nan
            poison=torch.full_like(route,torch.nan)
            used=obs.copy().set('actor',aobs).set('prior_context',poison)
            aobs[:,96:128]=history.flatten(1)
            used.set('prior_context',route)
            assert torch.equal(aobs[:,:96],obs['actor'][:,:96])
        else:
            used=obs.copy().set('prior_context',rail.context())
        cache.update(force=used['actor'][:,96:128],route=used['prior_context'])
        action=actor(used)
        if k in (0,100,300,500):
            other=public_actor(torch.cat((used['actor'],used['prior_context']),1))
            torch.testing.assert_close(action,other,rtol=2e-5,atol=2e-6)
        obs,_,done,_=vec.step(action)
        done=done.reshape(-1).bool()
        terminal=env.termination_manager.terminated
        end=active & done
        valid=active & ~terminal
        end_time[end]=k+1
        complete |= end & ~terminal & (k+1==h)
        if bool((end&terminal).any()):
            for i,name in enumerate(terms):
                reasons[:,i]|=end&terminal&env.termination_manager.get_term(name)
        obs_force=obs['actor'][:,120:128]
        torch.testing.assert_close(obs_force[valid],rail.contact_obs[valid],atol=1e-7,rtol=0.)
        truth[:,k]=torch.where(valid[:,None],torch.cat((obs_force,rail.context()),1),0.)
        good[:,k]=valid
        v,whole,tgt=ball.take()
        present=(tgt>1e-4) & active[:,None]
        hit |= present.any(1)
        first=present.any(1)&(event_time==0)
        event_time[first]=k+1
        if bool(present.any()):
            assert (v-speed[:,None]).abs()[present].max()<2e-5
        peak=torch.maximum(peak,torch.where(active,whole.amax(1),0.))
        peak_shoulder=torch.maximum(peak_shoulder,torch.where(active,tgt.amax(1),0.))
        hit_tick[:,k]=present.any(1)&valid
        unload |= active & rail.would_retract
        assert not bool((active&((rail.phase==int(run.controller.RailPhase.RETRACT))|
                               (rail.reference_vel<0.)|rail.travel_limit_reached)).any())
        raw=cap.take()
        raw[:,:,[36,73,109,145]]=0.
        features=worker.step(raw.cpu().numpy(),valid.cpu().numpy())
        predicted=est.step(torch.as_tensor(features,device=device),~valid)
        prediction[:,k]=predicted
        history=torch.cat((history[:,1:],predicted[:,None,:8]),1)
        history[done]=0.
        route=predicted[:,8:].masked_fill(done[:,None],0.)
        active &= ~done
        if (k+1)%100==0:
            print(arm,k+1,'active',int(active.sum()),'finished',int(complete.sum()),'seconds',round(monotonic()-now,1),flush=True)
        if not bool(active.any()): break
        if bool(done.any()):
            obs,_=env.reset(env_ids=done.nonzero().flatten())
            obs=run.TensorDict(obs,batch_size=[n])
    hook_handle.remove()
    assert calls==int(end_time.max()) and not bool(active.any())
    assert float(ball.check.max())<1e-4
    clip=lambda x:x.cpu().numpy()
    arrays=dict(case=clip(case),speed=clip(speed),completed=clip(complete),would_unload=clip(unload),
          hit=clip(hit),end_tick=clip(end_time),first_target_tick=clip(event_time),
          terminated=clip(reasons),peak_ball_N=clip(peak),peak_target_N=clip(peak_shoulder),
          valid=clip(good),truth10=clip(truth),estimate10=clip(prediction),target_hit_tick=clip(hit_tick))
    np.savez_compressed(out/f'{arm}.npz',**arrays)
    return arrays,dict(initial_state_sha256=digest,active_terminations=terms,actor_forward_audits=calls,
                       mass_kg=1.,ball_radius_m=.05,seed=seed,per_case=n//8,speeds=list(SPEEDS),
                       verified_native_contact_channels_replaced=(arm=='estimate'))


def stat(x):
    return dict(n=int(len(x)),MAE=float(x.mean()) if len(x) else None,
       P95=float(np.percentile(x,95)) if len(x) else None,
       max=float(x.max()) if len(x) else None)


def summarize(a,terms,mask):
    valid=a['valid']&mask[:,None]
    contact=valid&(a['truth10'][...,0]>.5)
    g=contact&(np.linalg.norm(a['truth10'][...,2:5],axis=-1)>.5)
    gp=(a['estimate10'][...,0]>.5)&(np.linalg.norm(a['estimate10'][...,2:5],axis=-1)>.5)
    first=np.zeros_like(contact)
    have=contact&a['target_hit_tick']
    rows=np.flatnonzero(have.any(1))
    first[rows,have[rows].argmax(1)]=True
    tc=(a['truth10'][...,8]+2*a['truth10'][...,9]).astype('int64')
    ec=(a['estimate10'][...,8]+2*a['estimate10'][...,9]).astype('int64')
    af=a['truth10'][...,1]
    ef=a['estimate10'][...,1]
    dt=a['truth10'][...,2:5]
    de=a['estimate10'][...,2:5]
    pa=a['truth10'][...,5:8]
    pe=a['estimate10'][...,5:8]
    d=contact&(af>0.)
    abs_force=327.07660302*np.abs(af-ef)
    denom=af[d].sum()
    both=g&gp
    angular=np.degrees(np.arccos((dt[both]*de[both]).sum(-1).clip(-1,1)))
    term=dict(zip(terms,map(int,a['terminated'][mask].sum(0)),strict=True))
    near=np.arange(valid.shape[1])[None,:]>=a['end_tick'][:,None]-11
    selfmask=a['terminated'][:,terms.index('self_collision')][:,None]&near
    successful = a['hit'] & a['would_unload']
    return dict(unload_success=int(successful[mask].sum()),
        unload_success_and_full=int((successful & a['completed'] & mask).sum()),
        n=int(mask.sum()),completed=int(a['completed'][mask].sum()),
        unload=int(a['would_unload'][mask].sum()),unload_and_full=int((mask&a['completed']&a['would_unload']).sum()),
        hit=int(a['hit'][mask].sum()),terms=term,
        falls=int(a['terminated'][mask][:,[i for i,t in enumerate(terms) if t in FALL]].any(1).sum()),
        valid=int(valid.sum()),force_N=stat(abs_force[d]),force_rel=float(np.abs(af-ef)[d].sum()/denom) if denom else None,
        angle_deg=stat(angular),point_mm=stat(np.linalg.norm((pa-pe)[both],axis=-1)*1000),
        force_first=[int((first&(ef>0.)).sum()),int(first.sum())],
        force_missed=int((d&(ef<=0.)).sum()),route_first=[int((first&(tc==ec)).sum()),int(first.sum())],
        route_wrong=int((valid&(tc>0)&(ec>0)&(tc!=ec)).sum()),route_false=int((valid&(tc==0)&(ec>0)).sum()),
        route_missed=int((valid&(tc>0)&(ec==0)).sum()),
        self_collision_preceding_200ms=dict(force_N=stat(abs_force[d&selfmask]),
            route_mismatch=int((valid&selfmask&(tc!=ec)).sum()),valid=int((valid&selfmask).sum())))


def main():
    cli=ArgumentParser()
    cli.add_argument('--policy-bundle',type=Path,required=True,
                     help='Authorized qc-1/smp policy/exp079_bounded_reload_v1 checkout with LFS materialized.')
    cli.add_argument('--policy',type=Path,default=HERE/'policy'/'policy.pt')
    cli.add_argument('--estimator', choices=('shoulder', 'fusion'), default='shoulder')
    cli.add_argument('--weights', type=Path, help='Override the selected checkpoint path')
    cli.add_argument('--per-case',type=int,default=2,help='Number of paired episodes per speed and shoulder side.')
    cli.add_argument('--seed',type=int,default=804192)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--workers',type=int,default=28)
    args=cli.parse_args()
    if min(args.per_case,args.workers)<1:
        cli.error('counts must be positive')
    bundle=args.policy_bundle.resolve()
    source=bundle/'source'
    policy=args.policy.resolve()
    check(policy,ACTOR_SHA256)
    if args.estimator == 'fusion':
        from g1_fused_estimator import CHECKPOINT_SHA256, FusedEstimator
        estimator_type = FusedEstimator
        checkpoint_digest = CHECKPOINT_SHA256
        weights = args.weights or HERE.parent / 'fusion/weights/V2-F-head.pt'
    else:
        estimator_type = ShoulderEstimator
        checkpoint_digest = ESTIMATOR_SHA256
        weights = args.weights or HERE / 'weights/g1_shoulder_exp079.pt'
    check(weights, checkpoint_digest)
    path={}
    for key,(filename,digest) in BUNDLE.items():
        check(bundle/filename,digest)
        path[key]=str(bundle/filename)
    os.environ.update(dict(SMP_TIMED_EXPERIMENT='65',SMP_TIMED_PHYSICS_DT='0.005',
         SMP_EXP063_STIFFNESS='1400',SMP_EXP067_ROUTING='mirror',SMP_EXP066_STAGE='b2',
         SMP_TETHER_RAMP_EXPERIMENT='79'))
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    if not (source/'src'/'smp').is_dir():
        raise FileNotFoundError("Cannot find the bundle's pinned source/src/smp.")
    sys.path[:0]=[str(source/'src'),str(source)]
    import ball_benchmark as run
    from features import Capture, Features, actor_for, save_ref
    sys.path.insert(0,str(HERE))
    from policy.actor import Exp079Actor

    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if any((out/f).exists() for f in ('truth.npz','estimate.npz','summary.json')):
        raise FileExistsError('Use a new --out directory to preserve existing results.')
    w=torch.load(policy,map_location='cpu',weights_only=True)
    assert w['iter']==10999
    ref=json.loads((bundle/'shared_reference.json').read_text())
    with patch.object(run.references,'_reference_identity',return_value=ref):
        if run.exp079.validate_state(w,policy):
            raise ValueError("Expected final EXP-079 weights, not a parent checkpoint")
    run.ROOT,run.SEED=out,args.seed
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    n=args.per_case*8
    base=run.ShoulderBall
    make_base=run.ManagerBasedRlEnv

    class SpeedBall(base):
        def __init__(self,cfg,env):
            super().__init__(cfg,env)
            v=torch.tensor(SPEEDS,device=env.device).repeat_interleave(4*args.per_case)
            self.cfg=replace(self.cfg,reference_speed=v)

    def make(cfg,device):
        assert {'self_collision','emergency_force'}<=set(cfg.terminations)
        # Keep all other native safety terminations including self-collision.
        del cfg.terminations['emergency_force']
        return make_base(cfg,device)

    result={}
    packets={}
    with (patch.object(run.references,'_reference_identity',return_value=ref),
          patch.object(run,'ManagerBasedRlEnv',make),patch.object(run,'ShoulderBall',SpeedBall),
          patch.object(run,'BALL',{**run.BALL,'sphere_mass':1.,'ramp_time':.005}),
          TemporaryDirectory(prefix='exp079_shoulder_') as tmp):
        feature_ref=Path(tmp)/'model'
        for arm in ARM:
            env=run.make_env(path,0.,n)
            worker=None
            try:
                vec,actor,_=actor_for(env,w)
                cap=Capture(env)
                ball=run.PrescribedBall(env)
                if arm=='truth': save_ref(cap,env,path,feature_ref)
                worker=Features(n,feature_ref,args.workers)
                est=estimator_type(weights, n, env.device)
                portable=Exp079Actor(policy).to(env.device)
                arr,meta=record(env,vec,actor,cap,ball,worker,est,args.seed,arm,out,portable)
                terms=meta['active_terminations']
                result[arm]=dict(metadata=meta,results={
                    str(v):{'all':summarize(arr,terms,arr['case']//4==i),**{
                            c:summarize(arr,terms,arr['case']==i*4+j) for j,c in enumerate(run.CASES)}}
                    for i,v in enumerate(SPEEDS)})
                packets[arm]=arr
                run.save_json(out/f'{arm}.json',result[arm])
            finally:
                if worker is not None: worker.close()
                env.close()
    a,b=(packets[m] for m in ARM)
    np.testing.assert_array_equal(a['case'],b['case'])
    assert result['truth']['metadata']['initial_state_sha256']==result['estimate']['metadata']['initial_state_sha256']
    run.save_json(out/'summary.json',dict(actor_sha256=ACTOR_SHA256,checkpoint_sha256=checkpoint_digest,estimator=args.estimator,
                 paired_reset=True,arms=result))
    print('verified paired benchmark',out)


if __name__=='__main__':
    main()
