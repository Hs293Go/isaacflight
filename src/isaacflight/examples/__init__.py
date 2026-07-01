"""isaacflight.examples -- runnable demos (each boots a sim; not in the kernel).

Every module boots Isaac Sim via AppLauncher before importing isaaclab, so this
`__init__` stays import-light. Run with `python -m isaacflight.examples.<name>`:
  - pd_hover     -- a PDController Backend flying one free-flyer (no RL)
  - smoke        -- ArticulationVehicle bridge boot-smoke
  - smoke_runner -- LabVectorizedEnv construct + step smoke
"""
