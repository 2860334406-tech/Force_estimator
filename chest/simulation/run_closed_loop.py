"""Run paired native and estimated contact control in the EXP-022 MuJoCo task."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from gzip import open as gzip_open
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

SIM = Path(__file__).resolve().parent
CHEST = SIM.parent
SMP = SIM / "smp"
sys.path[:0] = [str(SMP / "src"), str(CHEST / "src"), str(CHEST)]
os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor.contact_sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import smp.rl.tasks  # Registers Smp-Force-Unloading-G1.
from smp.rl.tasks.force_unloading.mdp.controller import get_controller

from g1_chest_estimator import ChestEstimator
from policy.actor import Exp022Actor
from reproduction.sim.packet_io import FeaturePipe


TASK = "Smp-Force-Unloading-G1"
GRADES = {"B1": (0.05, 0.05, 1.0), "B2": (0.10, 0.10, 0.50), "C": (0.20, 0.15, 0.25)}
FALL_TERMS = ("nonfoot_ground", "root_height", "torso_tilt")
PRIOR_SHA = "2f9682f9d1e3e4a5298576f637736345e69fe9fea510992d4b9f7afd5f430dec"
ACTOR_SHA = "82ddfe95ee383cd4cf62c65d6f080a46138ad43fbdd92f19e28d9272ea4e0d33"


def check_hash(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def hash_tensors(*tensors):
    digest = sha256()
    for value in tensors:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def make_env(args, prior):
    speed, cap, ramp = GRADES[args.grade]
    cfg = load_env_cfg(TASK, play=False)
    cfg.scene.num_envs = args.n
    cfg.seed = args.seed
    cfg.auto_reset = True
    cfg.events["init_smp_state"].params.update(
        ckpt_path=str(prior), gsi_max_root_planar_speed=0.15, compile_model=False
    )
    params = cfg.events["rail_pusher_controller"].params
    params["rail_cfg"] = replace(
        params["rail_cfg"], sphere_radius=0.10, reference_speed=speed,
        max_force_weight_ratio=cap, ramp_time=ramp, wait_range_s=(1.0, 3.0),
        stationary_speed_scale=10.0, stationary_reward_weight=0.1,
        target_probabilities=(1.0, 0.0, 0.0), push_direction_mode="front_to_back",
    )
    rail = cfg.scene.entities["rail_pusher"]
    source_spec = rail.spec_fn

    def rail_spec():
        spec = source_spec()
        next(geom for geom in spec.geoms if geom.name == "sphere").size[0] = 0.10
        return spec

    rail.spec_fn = rail_spec
    cfg.scene.sensors = (*(cfg.scene.sensors or ()), ContactSensorCfg(
        name="chest_force_for_metrics",
        primary=ContactMatch("geom", "^torso_collision$", "robot"),
        secondary=ContactMatch("geom", "sphere", "rail_pusher"),
        fields=("found", "force", "pos", "normal", "tangent"),
        reduce="maxforce", num_slots=4, global_frame=True,
    ))
    cfg.sim.nan_guard.enabled = True
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    model = env.sim.mj_model
    sphere = model.geom("rail_pusher/sphere").id
    if not (
        np.isclose(model.geom_size[sphere, 0], 0.10)
        and np.isclose(model.body_mass[model.geom_bodyid[sphere]], 5.0)
        and np.allclose(model.geom_solref[sphere], [0.01, 1.0])
        and np.isclose(env.physics_dt, 0.005)
        and np.isclose(env.step_dt, 0.02)
        and env.max_episode_length == 600
    ):
        env.close()
        raise RuntimeError("The compiled scene or control timing does not match EXP-022")
    return RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(TASK).clip_actions)


def check_model(model, feature):
    reference = mujoco.MjModel.from_binary_path(str(feature))
    if (model.nq, model.nv, model.nu) != (37, 36, 29):
        raise RuntimeError("Expected the 29-joint G1 model")
    assert (reference.nq, reference.nv, reference.nu) == (37, 36, 29)
    assert [model.actuator(i).name for i in range(29)] == [reference.actuator(i).name for i in range(29)]
    joints = model.actuator_trnid[:, 0]
    ref_joints = reference.actuator_trnid[:, 0]
    np.testing.assert_array_equal(model.jnt_qposadr[joints], reference.jnt_qposadr[ref_joints])
    np.testing.assert_array_equal(model.jnt_dofadr[joints], reference.jnt_dofadr[ref_joints])
    return model.jnt_dofadr[joints]


@torch.inference_mode()
def run_arm(args, arm, actor, feature, prior):
    with ExitStack() as stack:
        wrapper = make_env(args, prior)
        stack.callback(wrapper.close)
        env = wrapper.unwrapped
        sim = env.sim.data
        ctl = get_controller(env)
        device = torch.device(args.device)
        estimator = pipe = None
        if arm == "estimated":
            addresses = check_model(env.sim.mj_model, feature)
            dofs = torch.as_tensor(addresses, device=device)
            imu = int(env.sim.mj_model.sensor("robot/imu_lin_acc").adr[0])
            pipe = stack.enter_context(FeaturePipe(feature, SIM / "assets/refs.npy", args.n, args.workers))
            if args.estimator == "fusion":
                from g1_fused_estimator import FusedEstimator
                checkpoint = CHEST.parent / "fusion/weights/V2-F-head.pt"
                estimator = FusedEstimator(checkpoint, batch_size=args.n, device=device)
            else:
                estimator = ChestEstimator(
                    CHEST / "weights/g1_chest_native8_20261204.pt", batch_size=args.n, device=device
                )
            if not np.isclose(ctl.weight, estimator.weight_N):
                raise RuntimeError("Estimator and scene use different robot weights")

        rows, substep_peaks = [], []
        sensor = env.scene["chest_force_for_metrics"]
        sim_step = env.sim.step

        def record_step(*pos, **kw):
            if estimator is not None:
                q, v, u = sim.qpos.clone(), sim.qvel.clone(), sim.ctrl.clone()
            value = sim_step(*pos, **kw)
            if estimator is not None:
                rows.append(torch.cat((
                    q, sim.qpos.clone(), v, sim.qvel.clone(), u, sim.qfrc_actuator[:, dofs],
                    sim.sensordata[:, imu:imu + 3],
                ), dim=1))
            contact = sensor._extract_sensor_data()
            substep_peaks.append(torch.where(contact.found[..., None] > 0, -contact.force, 0.).sum(1).norm(dim=-1))
            return value

        env.sim.step = record_step
        terms = env.termination_manager._term_dones
        reset = env._reset_idx
        flags = {name: torch.zeros(args.n, device=device, dtype=torch.bool) for name in terms}
        reset_flags = {name: torch.zeros_like(mask) for name, mask in flags.items()}
        success_at_reset = torch.zeros_like(flags["time_out"])

        def record_reset(ids):
            for name, mask in reset_flags.items():
                mask[ids] = terms[name][ids].flatten()
            success_at_reset[ids] = ctl.event_success[ids]
            return reset(ids)

        env._reset_idx = record_reset
        obs = wrapper.get_observations()["actor"]
        if obs.shape != (args.n, 128) or obs[:, -32:].any():
            raise RuntimeError("Expected empty initial 4×8D contact history in the 128D observation")
        initial = hash_tensors(sim.qpos, sim.qvel, sim.ctrl, sim.mocap_pos, sim.mocap_quat, obs, ctl.phase, ctl.wait_left)
        success = torch.zeros_like(success_at_reset)
        alive = ~success.clone()
        steps = torch.zeros(args.n, device=device, dtype=torch.int64)
        peak = torch.zeros(args.n, device=device)
        changed = torch.zeros_like(steps)
        actor_obs = obs if estimator is None else estimator.actor_input(obs[:, :96])
        first_action = hash_tensors(actor(actor_obs))
        for _ in range(600):
            rows.clear()
            substep_peaks.clear()
            success_at_reset.zero_()
            for mask in reset_flags.values():
                mask.zero_()
            changed += alive & ((actor_obs[:, -32:] - obs[:, -32:]).abs().amax(dim=1) > 1e-7)
            next_obs, _, done, _ = wrapper.step(actor(actor_obs))
            success |= alive & (ctl.event_success | success_at_reset)
            for name, mask in flags.items():
                mask |= alive & (terms[name].flatten() | reset_flags[name])
            assert len(substep_peaks) == 4
            peak = torch.where(alive, torch.maximum(peak, torch.stack(substep_peaks).amax(dim=0)), peak)
            steps += alive
            fallen = torch.stack([flags[name] for name in FALL_TERMS]).any(dim=0)
            alive &= ~done.bool().flatten() & ~fallen
            if not alive.any():
                break
            obs = next_obs["actor"]
            if estimator is not None:
                assert len(rows) == 4
                packets = pipe.step(torch.stack(rows, dim=1).cpu().numpy(), alive.cpu().numpy())
                estimator.step(packets, terminal=~alive)
                actor_obs = estimator.actor_input(obs[:, :96])
            else:
                actor_obs = obs

        non_timeout = torch.stack([mask for name, mask in flags.items() if name != "time_out"]).any(dim=0)
        return {
            "initial_sha": initial, "first_action_sha": first_action,
            "unloaded": success.cpu().tolist(), "stood_12s": ((steps == 600) & ~non_timeout).cpu().tolist(),
            "fell": fallen.cpu().tolist(), "actual_contact_peak_N": peak.cpu().tolist(),
            "actor_input_changed_ticks": changed.cpu().tolist(), "episode_steps": steps.cpu().tolist(),
            "termination_flags": {name: mask.cpu().tolist() for name, mask in flags.items()},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimator", choices=("chest", "fusion"), default="chest")
    parser.add_argument("--grade", choices=GRADES, default="C")
    parser.add_argument("--n", type=int, default=8, help="Number of paired initial states")
    parser.add_argument("--workers", type=int, default=4, help="CPU feature worker processes")
    parser.add_argument("--seed", type=int, default=None, help="Set the seed for both evaluation arms")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=Path("outputs/chest_c.json"))
    args = parser.parse_args()
    if args.n < 1 or args.workers < 1:
        parser.error("--n and --workers must be positive")
    if args.seed is None:
        args.seed = 26121051 + tuple(GRADES).index(args.grade)
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("The MuJoCo Warp closed loop needs an NVIDIA CUDA device. Use the CPU replay in chest/README.md otherwise.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prior = SIM / "assets/prior.pt"
    actor_file = CHEST / "policy/policy.pt"
    check_hash(prior, PRIOR_SHA)
    check_hash(actor_file, ACTOR_SHA)
    actor = Exp022Actor(actor_file).to(args.device)
    with TemporaryDirectory(prefix="g1-chest-scene-") as tmp:
        feature = Path(tmp) / "feature.mjb"
        with gzip_open(SIM / "assets/feature.mjb.gz", "rb") as src, feature.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        rows = {}
        for arm in ("native", "estimated"):
            print(f"Running {args.grade} {arm} with {args.n} environments", flush=True)
            rows[arm] = run_arm(args, arm, actor, feature, prior)
    for key in ("initial_sha", "first_action_sha"):
        if rows["native"][key] != rows["estimated"][key]:
            raise RuntimeError(f"Native and estimated runs differ at {key}")

    result = {"estimator": args.estimator, "grade": args.grade, "seed": args.seed, "n_pairs": args.n, **rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for arm, values in rows.items():
        summary = " ".join(f"{label}={sum(values[label])}/{args.n}" for label in ("unloaded", "stood_12s", "fell"))
        print(f"{args.grade} {arm}: {summary}, changed_ticks={sum(values['actor_input_changed_ticks'])}")
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
