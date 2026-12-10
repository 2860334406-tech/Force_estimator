"""Five-millisecond body-only feature capture and CPU worker bridge."""
import os
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
import json
import mujoco
import numpy as np
import torch

class Capture:
    """Capture causal robot signals at each actual 5 ms MuJoCo step."""
    def __init__(self,env):
        self.sim=env.sim
        model=self.sim.mj_model
        dofs=model.jnt_dofadr[model.actuator_trnid[:,0]]
        assert (model.nq,model.nv,model.nu)==(37,36,29)
        self.dofs=torch.as_tensor(dofs,device=env.device)
        self.names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_ACTUATOR,i).split('/')[-1] for i in range(model.nu)]
        imu=model.sensor('robot/imu_lin_acc')
        self.imu=slice(int(imu.adr[0]),int(imu.adr[0])+3)
        self.rows=[]
        original=self.sim.step

        def tap(*args,**kwargs):
            d=self.sim.data
            q0,v0,u=(getattr(d,key)._tensor.clone() for key in ('qpos','qvel','ctrl'))
            ret=original(*args,**kwargs)
            self.rows.append(torch.cat((q0,d.qpos._tensor,v0,d.qvel._tensor,u,
                            d.qfrc_actuator._tensor[:,self.dofs],d.sensordata._tensor[:,self.imu]),1))
            return ret

        self.sim.step=tap

    def take(self):
        assert len(self.rows)==4
        result=torch.stack(self.rows,1)
        self.rows.clear()
        return result


def save_ref(cap,env,artifacts,out):
    out.mkdir(parents=True,exist_ok=True)
    model=cap.sim.mj_model
    g=model.geom('rail_pusher/sphere')
    assert abs(float(model.body_mass[model.geom_bodyid[g.id]])-1.)<1e-6
    assert abs(float(model.geom_size[g.id,0])-.05)<1e-6
    assert int(model.joint('rail_pusher/rail_joint').qposadr[0])==36
    assert int(model.joint('rail_pusher/rail_joint').dofadr[0])==35
    rp=json.loads(Path(artifacts['action_reference']).read_text())
    scales=dict(zip(rp['joint_names'],rp['action_scale_rad_per_unit'],strict=True))
    meta=dict(actuator_order=cap.names,scales=scales,nq=model.nq,nv=model.nv,nu=model.nu)
    rail=env._rail_controller
    jnames=[name.rsplit('/',1)[-1] for name in rail.robot.joint_names]
    addr=model.jnt_qposadr[model.actuator_trnid[:,0]]
    nominal=rail.robot.data.default_joint_pos[0].cpu().numpy()[[jnames.index(k) for k in cap.names]]
    # Nominal positions are static robot joint offsets. Do not inherit old ball geometry.
    offsets=np.repeat(model.qpos0[None,:],24,axis=0)
    offsets[:,addr]=nominal
    np.save(out/'nominal_qpos_24.npy',offsets)
    from ball_benchmark import save_json
    save_json(out/'meta.json',meta)
    mujoco.mj_saveModel(model,str(out/'model.mjb'),None)


class Features:
    def __init__(self,n,model_dir,workers):
        self.temp=TemporaryDirectory(prefix='pack_',dir=Path(model_dir).parent)
        p=Path(self.temp.name)
        self.raw=np.memmap(p/'raw.bin','f',mode='w+',shape=(n,4,207))
        self.pack=np.memmap(p/'pack.bin','f',mode='w+',shape=(n,4,139))
        self.mask=np.memmap(p/'mask.bin','u1',mode='w+',shape=(n,))
        args=[sys.executable,'-u',str(Path(__file__).with_name('feature_worker.py')),str(model_dir/'model.mjb'),
              str(model_dir/'nominal_qpos_24.npy'),str(p),str(n),str(min(workers,n))]
        self.proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
                                   env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
        self.require('READY')

    def require(self,s):
        line=self.proc.stdout.readline().strip()
        if line!=s: raise RuntimeError(f'feature worker expected {s}, got {line!r}')

    def step(self,r,v):
        self.raw[:]=r
        self.mask[:]=v
        self.proc.stdin.write('step\n')
        self.proc.stdin.flush()
        self.require('OK')
        return self.pack

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.write('stop\n')
            self.proc.stdin.flush()
            self.proc.wait(timeout=15)
        self.temp.cleanup()


def actor_for(env,weights):
    import ball_benchmark as run
    ac=run.exp079.parent.original.agent_config()
    vec=run.RslRlVecEnvWrapper(env,clip_actions=ac.clip_actions)
    r=run.MjlabOnPolicyRunner(vec,run.asdict(ac),device=env.device)
    a=r.alg.get_policy().eval().requires_grad_(False)
    sl=run.contact_slice(env.observation_manager,a,'actor')
    assert (sl.start,sl.stop)==(96,128)
    a.obs_normalizer.register_forward_hook(run.FixedContactInput(sl))
    run.add_context(a,r.alg.optimizer)
    a.load_state_dict(weights['actor_state_dict'],strict=True)
    return vec,a,ac.clip_actions
