"""MuJoCo benchmark adapter for an authorized upstream EXP-079 policy bundle.

Import only after the CLI has added the bundle source and set its runtime variables.
"""
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json

from g1_shoulder_estimator import ACTOR_SHA256 as POLICY_SHA

ROOT = Path.cwd() / "outputs" / "shoulder"
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from scripts import run_shoulder_exp054_shared_reference_b1 as references
from scripts import shoulder_exp077_078_runtime as exp079
original = exp079.parent.original
from scripts.exp063_evaluation import share_eval_gsi_pool
from scripts.shoulder_exp067_runtime import add_context
from scripts.shoulder_exp6_fixed_contact_runtime import FixedContactInput, contact_slice
from scripts.shoulder_exp067_selector import physical_prior
from scripts.shoulder_exp070_controller import update_force_ema
from smp.rl.tasks.force_unloading import mdp
from smp.rl.tasks.force_unloading.conditional import conditional_env_cfg
from smp.rl.tasks.force_unloading.mdp import controller
from smp.rl.tasks.force_unloading.mdp.contact_sync import (
    SynchronizedRailPusherController, capture_sync_contact_geometry,
)
from tensordict import TensorDict

CASES = ('left_front', 'left_back', 'right_front', 'right_back')
SEED = 42051
HORIZON = 12.0
BALL = dict(sphere_radius=.05, sphere_mass=5., friction=.2, stiffness=700.,
            damping=118.32159566199232, max_force_weight_ratio=.10,
            max_travel=2.4, drive_at_physics_rate=False, ramp_time=.50,
            retract_speed=.15, start_surface_gap=.02, wait_range_s=(1., 3.),
            push_direction_mode='front_to_back',
            contact_force_sample_mode='control_average', ema_alpha=0.)
PHYSICS_DT=.005
SPEEDS=(.12,.15)


class ShoulderBall(SynchronizedRailPusherController):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.case = torch.arange(self.num_envs, device=self.device) % 4
        self.front = self.case % 2 == 1
        self.choice = torch.zeros_like(self.target)
        self.observation_force = torch.zeros_like(self.filtered_force)
        self.would_retract = torch.zeros_like(self.event_success)

    def reset(self, env_ids=None):
        ids = self._ids(env_ids)
        super().reset(ids)
        self.choice[ids] = 0
        self.target[ids] = 0
        self.observation_force[ids] = 0
        self.would_retract[ids] = False

    def _record_unload_success(self, success):
        # Retain the inherited release criterion as telemetry without changing phase.
        self.would_retract |= success

    def _start_event(self, ids):
        config = self.cfg
        canonical = controller.canonical_drive_direction
        try:
            for code in range(4):
                group = ids[self.case[ids] == code]
                if not group.numel():
                    continue
                self.cfg = replace(config, target_probabilities=(0., float(code < 2), float(code >= 2), 0.))
                sign = -1 if code % 2 else 1

                def drive(targets, mode):
                    return sign * canonical(targets, mode)

                with patch.object(controller, 'canonical_drive_direction', drive):
                    super()._start_event(group)
        finally:
            self.cfg = config

    def refresh_contact(self):
        if self._last_contact_step == int(self.env.common_step_counter):
            return
        super().refresh_contact()
        history = self.contact_sensor.data.force_history[..., 0].abs().sum(dim=1)
        self.observation_force.copy_(update_force_ema(self.observation_force, history))
        active = self.condition_state.ids
        self.contact_obs[:, 1] = torch.where(
            active > 0, (self.observation_force / self.weight).clamp(0., self.cfg.force_obs_clip), 0.)
        measured = (active == 1) | (active == 2)
        due = measured & (self.choice == 0)
        self.choice[due] = physical_prior(active[due], self.front[due])

    def context(self):
        active = torch.where(self.condition_state.ids > 0, self.choice, 0)
        return (active[:, None] == active.new_tensor((1, 2))).float()


class BallTelemetry:
    def __init__(self, env):
        self.sim = env.sim
        self.rail = env._rail_controller
        self.dof = int(self.rail.pusher.indexing.joint_v_adr[0])
        self.rows = []
        original = self.sim.step

        def step(*args, **kwargs):
            self.rows.append(self.sim.data.qvel[:, self.dof].clone())
            return original(*args, **kwargs)
        self.sim.step = step
        slots = self.rail.region_sensor.cfg.num_slots
        names = ('left_shoulder_yaw_collision', 'right_shoulder_yaw_collision')
        lookup = torch.as_tensor([self.rail.region_names.index(name) for name in names], device=env.device)
        group = lookup[self.rail.case // 2]
        self.indices = group[:, None] * slots + torch.arange(slots, device=env.device)[None, :]
        self.worlds = torch.arange(env.num_envs, device=env.device)[:, None]

    def take(self):
        assert len(self.rows) == 4
        velocity = torch.stack(self.rows, dim=1)
        self.rows.clear()
        raw = self.rail.contact_sensor.data.force_history[..., 0].abs().sum(dim=1).flip(-1)
        region = self.rail.region_sensor.data.force_history[..., 0]
        target = region[self.worlds, self.indices].abs().sum(dim=1).flip(-1)
        return velocity, raw, target


def make_env(artifacts, speed, n):
    data = {'selected': {'checkpoint': artifacts['prior'], 'calibration': artifacts['score_calibration']},
            'action_reference': {'path': artifacts['action_reference']}}
    cfg = original.environment(data, play=True)
    cfg.seed, cfg.scene.num_envs, cfg.auto_reset, cfg.episode_length_s = SEED, n, False, HORIZON
    cfg.events['share_eval_gsi_pool'] = EventTermCfg(
        func=share_eval_gsi_pool, mode='startup', params={'pool_path': artifacts['gsi_pool']})
    cfg.events['init_smp_state'].params['compile_model'] = False
    cfg.sim.nan_guard.output_dir = str(ROOT / 'nan_dumps')
    event = cfg.events['rail_pusher_controller']
    ball = replace(event.params['rail_cfg'], **BALL, reference_speed=speed)
    donor = conditional_env_cfg(play=True, rail_cfg=ball)
    cfg.scene.entities['rail_pusher'] = donor.scene.entities['rail_pusher']
    sensors = tuple(x for x in donor.scene.sensors if x.name in ('rail_pusher_contact', 'rail_contact_regions'))
    assert len(sensors) == 2
    for sensor in sensors:
        sensor.history_length = cfg.decimation
    cfg.scene.sensors += sensors
    cfg.actions.pop('rail_physics')
    cfg.events.pop('verify_small_ball_geometry')
    cfg.terminations['workspace'].func = mdp.workspace_failure
    event.func, event.params = ShoulderBall, {'rail_cfg': ball}
    cfg.rewards.clear()
    substep = cfg.metrics['sync_substep_geometry_available']
    cfg.metrics = {'sync_substep_geometry_available': replace(substep, func=capture_sync_contact_geometry)}
    assert not cfg.observations['actor'].enable_corruption
    return ManagerBasedRlEnv(cfg, device='cuda:0')


def save_json(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


class PrescribedBall(BallTelemetry):
    """Advance the finite-mass contact model along a prescribed rail trajectory."""
    def __init__(self,env):
        super().__init__(env)
        rail=self.rail
        self.phys_dt=env.physics_dt
        assert self.phys_dt==PHYSICS_DT
        joint=env.sim.mj_model.joint('rail_pusher/rail_joint')
        assert int(joint.dofadr[0])==self.dof
        qa=int(joint.qposadr[0])
        data=env.sim.data
        self.check=torch.zeros(env.num_envs,device=env.device)
        self.substeps=torch.zeros_like(self.check,dtype=torch.long)
        self.target_max=torch.zeros_like(self.check)
        self.alive=torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
        self.all_peak=torch.zeros_like(self.check)
        measure=self.sim.step
        phase=controller.RailPhase.DRIVE
        def step(*args,**kwargs):
            active=rail.phase==int(phase)
            rate=rail.cfg.reference_speed
            assert isinstance(rate,torch.Tensor)
            q=data.qpos._tensor[:,qa]
            v=data.qvel._tensor[:,self.dof]
            effort=data.qfrc_applied._tensor[:,self.dof]
            start=q.clone()
            v.copy_(torch.where(active,rate,v))
            effort.masked_fill_(active,0.)
            out=measure(*args,**kwargs)
            # Keep the integrated rail position and each boundary velocity on
            # the imposed path. Preserve the just-computed contact forces.
            next_q=start+rate*self.phys_dt
            q.copy_(torch.where(active,next_q,q))
            v.copy_(torch.where(active,rate,v))
            error=((q-start)/self.phys_dt-rate).abs()
            self.check.copy_(torch.maximum(self.check,torch.where(active&self.alive,error,0.)))
            self.substeps+=active&self.alive
            return out
        self.sim.step=step

    def take(self):
        v,raw,target=super().take()
        self.target_max.copy_(torch.maximum(self.target_max,torch.where(self.alive,target.amax(1),0.)))
        self.all_peak.copy_(torch.maximum(self.all_peak,torch.where(self.alive,raw.amax(1),0.)))
        self.alive &= ~self.rail.env.termination_manager.dones
        return v,raw,target
