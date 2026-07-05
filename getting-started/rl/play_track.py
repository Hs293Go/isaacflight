"""Roll out a trained tracking policy and report performance statistics.

Loads the latest checkpoint, runs the deterministic policy on a fresh batch, and reports
over the WHOLE rollout (all envs, all steps — spawn transient in, not cherry-picked):
  * orbit RMS  — root-mean-square distance to the moving circular reference [m]
  * FOV keep   — fraction of the flight the target is in the 60-deg camera cone [%]
  * mean bearing — mean camera-to-target angle [deg]
These are the perception-aware-tracking scores — reached with no online optimization.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -u play_track.py --headless
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Roll out a trained tracking policy")
parser.add_argument("--num_envs", type=int, default=256, help="parallel eval envs")
parser.add_argument("--steps", type=int, default=600, help="rollout steps (6s=1 lap)")
parser.add_argument("--seed", type=int, default=7, help="RNG seed")
parser.add_argument("--log_dir", type=str, default="train_out/track", help="run dir")
parser.add_argument("--checkpoint", type=str, default="", help="explicit .pt")
parser.add_argument("--result", type=str, default="", help="also write verdict here")
parser.add_argument("--dump", type=str, default="", help="dump geometry .npz for viz")
parser.add_argument("--dump_envs", type=int, default=6, help="envs to record")
AppLauncher.add_app_launcher_args(parser)  # adds --headless, --device, ...
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)
import numpy as np  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402

from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg  # noqa: E402
from track_task import PerceptionTrackTask  # noqa: E402  our Task, as in train_track.py


def _latest_ckpt(log_dir: Path) -> Path:
    """Return the newest model_*.pt under `log_dir`, by iteration index."""
    cks = sorted(log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not cks:
        raise FileNotFoundError(f"no model_*.pt under {log_dir}")
    return cks[-1]


log_dir = Path(args.log_dir).resolve()
ckpt = Path(args.checkpoint) if args.checkpoint else _latest_ckpt(log_dir)

# Same env + agent architecture as train_track.py, so the checkpoint loads cleanly.
env_cfg = LabVectorizedEnvCfg()
env_cfg.scene.num_envs = args.num_envs
env_cfg.sim.device = args.device
env_cfg.seed = args.seed
env_cfg.episode_length_s = 12.0
env_cfg.task_factory = lambda n, d: PerceptionTrackTask(n, d, eval_mode=True)  # eval
raw_env = LabVectorizedEnv(env_cfg)  # kept for --dump geometry (task + vehicle)
env = RslRlVecEnvWrapper(raw_env)

agent_cfg = RslRlOnPolicyRunnerCfg(
    seed=args.seed,
    device=args.device,
    num_steps_per_env=24,
    max_iterations=1,  # unused for rollout; the ctor just needs a valid value
    save_interval=50,
    experiment_name="track",
    obs_groups={"policy": ["policy"], "critic": ["policy"]},
    policy=RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[128, 128],
        critic_hidden_dims=[128, 128],
        activation="elu",
    ),
    algorithm=RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.999,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    ),
)

runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
runner.load(str(ckpt), load_optimizer=False)
policy = runner.get_inference_policy(device=args.device)

obs = env.get_observations()  # rsl_rl 3.0 wrapper returns a TensorDict
sq_err_sum = 0.0  # sum of squared combined |ref-pos| -> RMS
sq_contour_sum = 0.0  # MPCC contouring (off-ring)    -> RMS
sq_lag_sum = 0.0  # MPCC lag (along-path)             -> RMS
fov_sum = 0.0  # sum of in-FOV fraction    -> FOV keep %
bear_sum = 0.0  # sum of mean bearing        -> mean bearing deg
# Optional geometry recording for viz_track.py. The dump path reaches into the raw env
# for the absolute reference (task) and drone pose (vehicle) -- a diagnostic, off by
# default; the reported numbers above use only the public `extras` metrics.
k = args.dump_envs
_ks = ("pos", "quat", "ref", "tpos", "bearing", "fov")
rec = {x: [] for x in _ks} if args.dump else None
for _ in range(args.steps):
    with torch.inference_mode():
        actions = policy(obs)
    obs, _rew, _dones, extras = env.step(actions)
    sq_err_sum += float((extras["track_err"] ** 2).mean())
    sq_contour_sum += float((extras["contour_err"] ** 2).mean())
    sq_lag_sum += float((extras["lag_err"] ** 2).mean())
    fov_sum += float(extras["fov_in"].mean())
    bear_sum += float(extras["bearing_deg"].mean())
    if rec is not None:
        st = raw_env._vehicle.read_state()
        ref_pos, _ = raw_env._task._ref()
        rec["pos"].append(st.position[:k].cpu().numpy())
        rec["quat"].append(st.attitude[:k].cpu().numpy())
        rec["ref"].append(ref_pos[:k].cpu().numpy())
        rec["tpos"].append(raw_env._task._tpos[:k].cpu().numpy())  # moving target
        rec["bearing"].append(extras["bearing_deg"][:k].cpu().numpy())
        rec["fov"].append(extras["fov_in"][:k].cpu().numpy())
env.close()

rms = (sq_err_sum / args.steps) ** 0.5
contour_rms = (sq_contour_sum / args.steps) ** 0.5
lag_rms = (sq_lag_sum / args.steps) ** 0.5
fov_keep = 100.0 * fov_sum / args.steps
mean_bear = bear_sum / args.steps
verdict = (
    f"checkpoint={ckpt}\n"
    f"rollout steps={args.steps} num_envs={args.num_envs}\n"
    f"contour_rms={contour_rms:.3f} m  lag_rms={lag_rms:.3f} m  "
    f"combined_rms={rms:.3f} m\n"
    f"fov_keep={fov_keep:.1f}%  mean_bearing={mean_bear:.1f} deg"
)
print(verdict, flush=True)
if args.result:
    Path(args.result).write_text(verdict + "\n", encoding="utf-8")
if rec is not None:
    alt = float(raw_env._task._h)
    np.savez(
        args.dump,
        pos=np.stack(rec["pos"]),
        quat=np.stack(rec["quat"]),
        ref=np.stack(rec["ref"]),
        tpos=np.stack(rec["tpos"]),
        bearing=np.stack(rec["bearing"]),
        fov=np.stack(rec["fov"]),
        radius=float(raw_env._task._R),
        alt=alt,
        fov_half_deg=30.0,  # PerceptionTrackTask camera half-FOV (60-deg cone)
        target=np.array([0.0, 0.0, alt]),
        rms=rms,  # authoritative headline metrics (full batch) for the GIF caption
        contour_rms=contour_rms,
        lag_rms=lag_rms,
        fov_keep=fov_keep,
        mean_bearing=mean_bear,
    )
    print(f"dumped rollout geometry -> {args.dump}", flush=True)
sim_app.close()
