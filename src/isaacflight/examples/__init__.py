"""isaacflight.examples -- runnable demos (each boots a sim; not in the kernel).

Run any with `python -m isaacflight.examples.<name>` (prefix with
`env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab`; SITL adds
`--group sitl`). Tags: [demo] = run it to WATCH; [report] = run it for a
pass/fail or metric verdict. Start with the racing workflow below (the flagship).

RL (rsl_rl PPO over LabVectorizedEnv) -- ONE task-agnostic trainer, per-task evals.
The trainer is the PACKAGED entrypoint `isaacflight-train` (isaacflight.apps.train):
task=race (default) | payload_track | any `module:attr` | <task_dir>/<name>.py with
`make` (default task_dir: ./tasks). Add agent.obs_normalization=true for the blessed
recipes; agent.resume=<model_N.pt> continues a run.
  - race_eval   [report|demo] roll out a checkpoint -> peak/mean gates + survival %
                         (IDR eval_compare protocol). Headless = the report; WINDOWED
                         (drop --headless) = the same rollout live with gate frames
                         drawn in; --dump feeds scripts/viz_race.py
  (evals recall task/obs-norm from the run's run_cfg.yaml sidecar; pre-sidecar
   runs still pass agent.obs_normalization=true etc. explicitly)

Classical control (no RL):
  - classical_nav    [demo]   PD + ESKF flies a free-flyer through waypoints on the
                              ESTIMATE (not truth); event-driven region-of-attraction.
  - classical_sweep  [report] GPU-parallel gain sweep on the Isaac plant: N (ESKF, PD)
                              tunings in one batch -> the best tracking gains.

Slung payload (the composed PayloadCfg rig; THE PAYLOAD tracks a ring in wind):
  - slung_track  [report] classical baseline -- quasi-static flat-output cascade over
                          the stock PD, swept across a wind-condition grid -> the table
  - slung_eval   [report|demo] a trained task=payload_track policy (isaacflight-
                          train; agent.obs_normalization=true if trained so) rolled on
                          the SAME grid + metrics -> row-for-row vs the classical
                          table. Headless = the report; WINDOWED (drop --headless) =
                          the same rollout rendered live, rings + crimson loads drawn
                          in -- one wind climate per grid row; --dump feeds viz_slung

SITL -- PX4-over-MAVLink flies the Isaac drone (needs `--group sitl`; evolving):
  - sitl_offboard      [demo]   OFFBOARD -- WE own the setpoints; --mode position
                                (hover / --square route) or rate (body-rate policy seam)
  (_sitl provides the shared PX4/MAVLink rig. The interactive passive rig moved to a
   console command -- `isaacflight-sitl-launch` (isaacflight.apps). The live checks are
   scripts/ + `tests/integration/test_sitl.py` (the sitl tier): `sitl_hover` = full
   AUTO.TAKEOFF flight, `sitl_smoke` = wire round-trip (no Isaac). The public-API intro
   is `getting-started/sitl/`.)

Shared (private, not run directly):
  - _config / _builders  RL RunCfg (OmegaConf) -> Isaac Lab env/agent cfgs
  - _scene               IDR-style ground + lighting

Boot-smokes are CHECKS, not demos, and live outside this package in `scripts/`:
  - scripts/smoke_vehicle.py  ArticulationVehicle bridge boot-smoke
  - scripts/smoke_runner.py   LabVectorizedEnv construct + step smoke
"""
