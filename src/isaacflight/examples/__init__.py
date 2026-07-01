"""isaacflight.examples -- runnable demos (each boots a sim; not in the kernel).

Every module boots Isaac Sim via AppLauncher before importing isaaclab, so this
`__init__` stays import-light. Run with `python -m isaacflight.examples.<name>`:
  - classical_nav     -- a PDController Backend flying one free-flyer (no RL)
  - smoke        -- ArticulationVehicle bridge boot-smoke
  - smoke_runner -- LabVectorizedEnv construct + step smoke
  - train        -- PPO hover policy over LabVectorizedEnv (rsl_rl)
  - play         -- roll out a trained checkpoint + report whether it holds hover
  - race_demo    -- windowed GPU-parallel racing showcase (many drones + gate frames)

Train/play share `_config.py` (OmegaConf `RunCfg` + dotted `key=value` CLI overrides,
isaaclab-free) and `_builders.py` (RunCfg -> Isaac Lab env/agent cfgs; needs the boot).
"""
