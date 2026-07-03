"""isaacflight.examples -- runnable demos (each boots a sim; not in the kernel).

Run any with `python -m isaacflight.examples.<name>` (prefix with
`env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab`; SITL adds
`--group sitl`). Tags: [demo] = run it to WATCH; [report] = run it for a
pass/fail or metric verdict. Start with the racing workflow below (the flagship).

RL racing (rsl_rl PPO over LabVectorizedEnv; task=race by default) -- one workflow:
  - race_train  [report] train a racing policy (add agent.obs_normalization=true for
                         the blessed recipe); task=hover trains the minimal instance
  - race_play   [report] roll out a checkpoint; peak/mean-gates (or held-hover) verdict
  - race_eval   [report] IDR-protocol survival number (mean gates / survival %)
  - race_demo   [demo]   windowed GPU-parallel racing: many drones + gate frames
  (the blessed policy needs agent.obs_normalization=true at play/eval/demo)

Classical control (no RL):
  - classical_nav  [demo]   PD + ESKF flies a free-flyer through waypoints on the
                            ESTIMATE (not truth); event-driven region-of-attraction.

SITL -- PX4-over-MAVLink flies the Isaac drone (needs `--group sitl`; evolving):
  - sitl_hover         [demo]   PX4 AUTO.TAKEOFF flies to a hover
  - sitl_waypoint_nav  [demo]   OFFBOARD position control -- we own the trajectory
  - sitl_rate_control  [demo]   OFFBOARD body-rate + thrust (the racing/policy path)
  - sitl_smoke         [report] PX4 lockstep wire round-trip smoke (no sim)
  (sitl_launch + _sitl provide the shared PX4/MAVLink rig for the above)

Shared (private, not run directly):
  - _config / _builders  RL RunCfg (OmegaConf) -> Isaac Lab env/agent cfgs
  - _scene               IDR-style ground + lighting

Boot-smokes are CHECKS, not demos, and live outside this package in `scripts/`:
  - scripts/smoke_vehicle.py  ArticulationVehicle bridge boot-smoke
  - scripts/smoke_runner.py   LabVectorizedEnv construct + step smoke
"""
