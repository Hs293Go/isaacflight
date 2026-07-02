"""isaacflight.examples -- runnable demos (each boots a sim; not in the kernel).

Run any with `python -m isaacflight.examples.<name>` (prefix with
`env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab`; SITL adds
`--group sitl`). Tags: [demo] = run it to WATCH something; [report] = run it for a
pass/fail or metric verdict. A rough path is classical_nav -> train -> play ->
race_demo, with the SITL track alongside.

Classical control (no RL):
  - classical_nav  [demo]   PD + ESKF flies a free-flyer through waypoints on the
                            ESTIMATE (not truth); event-driven region-of-attraction.

RL racing (rsl_rl PPO over LabVectorizedEnv):
  - train          [report] train a hover (task=hover) or racing (task=race) policy
  - play           [report] roll out a checkpoint; held-hover / peak-gates verdict
  - eval_survival  [report] IDR-protocol survival number (mean gates / survival %)
  - race_demo      [demo]   windowed GPU-parallel racing: many drones + gate frames

SITL -- PX4-over-MAVLink flies the Isaac drone (needs `--group sitl`; evolving):
  - sitl_hover         [demo]   PX4 AUTO.TAKEOFF flies to a hover
  - sitl_waypoint_nav  [demo]   OFFBOARD position control -- we own the trajectory
  - sitl_rate_control  [demo]   OFFBOARD body-rate + thrust (the racing/policy path)
  - sitl_smoke         [report] PX4 lockstep wire round-trip smoke (no sim)
  (sitl_harness + _sitl provide the shared PX4/MAVLink rig for the above)

Shared (private, not run directly):
  - _config / _builders  RL RunCfg (OmegaConf) -> Isaac Lab env/agent cfgs
  - _scene               IDR-style ground + lighting

Boot-smokes are CHECKS, not demos, and live outside this package in `scripts/`:
  - scripts/smoke_vehicle.py  ArticulationVehicle bridge boot-smoke
  - scripts/smoke_runner.py   LabVectorizedEnv construct + step smoke
"""
