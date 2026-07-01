"""Hover on ESTIMATED state: a PDController flies one free-flyer off an ESKF, not truth.

The backend-driven counterpart to the RL runner -- an `ArticulationVehicle` driven each
step by `isaacflight.PDController`, but the loop closes over ESTIMATED state, not truth.
Each step synthesizes an `Imu` (specific force + rate) and a noisy `LocalPosition` fix
from the true `State`, feeds a basic `Eskf` (IMU predict + GPS correct), and the
controller flies on `eskf.state()`. The held/tracked verdict is judged on the TRUE
position (honest), alongside the mean estimate-vs-truth error.

Spawned BELOW the setpoint, it climbs to and holds hover, then steps laterally and
tracks -- all on the estimate. Progress prints (flushed); verdict also -> a file.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -m isaacflight.examples.pd_hover --headless
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

_RACER_USD = str(
    Path(__file__).resolve().parents[4]
    / "isaac-drone-racing/src/isaacrace/assets/racer.usd"
)

parser = argparse.ArgumentParser(description="PD hover on ESKF-estimated state")
parser.add_argument("--usd", default=_RACER_USD, help="free-flyer USD")
parser.add_argument("--steps", type=int, default=400, help="steps per phase")
parser.add_argument("--gps_std", type=float, default=0.02, help="GPS noise std [m]")
parser.add_argument("--clean", action="store_true", help="noiseless sensors (bisect)")
parser.add_argument("--out", default="/tmp/isaacflight_pd_hover.txt")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
import torch  # noqa: E402

from isaacflight import (  # noqa: E402
    Eskf,
    EskfConfig,
    Imu,
    ImuNoiseConfig,
    LocalPosition,
    LocalPositionNoiseConfig,
    PDController,
)
from isaacflight.examples._scene import add_ground_and_lighting  # noqa: E402
from isaacflight.lab.vehicle import ArticulationVehicle  # noqa: E402

_DT = 0.01


def _build_robot(spawn_z: float) -> Articulation:
    """Spawn ground, light, and the free-flyer at `spawn_z`; return its Articulation."""
    cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=args.usd),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, spawn_z), joint_pos={}, joint_vel={}
        ),
        actuators={},
    )
    add_ground_and_lighting()
    return Articulation(cfg)


def _fly(steps, robot, veh, ctl, imu, gps, eskf):
    """Closed loop on ESTIMATED state: truth -> sensors -> ESKF -> PD -> apply -> step.

    Returns the true final `State` and the mean estimate-vs-truth position error [m].
    Prints flushed true/est/setpoint lines every 100 steps for a live windowed view.
    """
    err_sum = 0.0
    for step in range(steps):
        veh.commit_step()
        truth = veh.read_state()  # for the sensors + the (honest) verdict only
        imu_m = imu.update(truth, _DT)
        gps_m = gps.update(truth, _DT)
        eskf.predict(imu_m.accel[0], imu_m.gyro[0], _DT)
        if gps_m is not None:
            eskf.update_position(gps_m.position[0])
        est = eskf.state()
        ctl.update_state(est)  # the controller flies on the ESTIMATE, not truth
        veh.apply_actuation(ctl.actuation())
        robot.write_data_to_sim()
        sim.step()
        robot.update(_DT)
        err_sum += float(torch.linalg.norm(est.position[0] - truth.position[0]))
        if step % 100 == 0:
            tp = [round(x, 3) for x in truth.position[0].tolist()]
            ep = [round(x, 3) for x in est.position[0].tolist()]
            print(f"[pd_hover] step {step}: true={tp} est={ep}", flush=True)
    return veh.read_state(), err_sum / steps


sim = SimulationContext(SimulationCfg(dt=_DT, device=args.device))
lines = []
try:
    robot = _build_robot(spawn_z=1.0)  # start BELOW the 1.5 m setpoint
    sim.reset()
    n = robot.num_instances
    mass = float(robot.root_physx_view.get_masses().sum(dim=-1)[0])
    bid = int(robot.find_bodies("body")[0][0])
    inertia_full = robot.root_physx_view.get_inertias()[0, bid].reshape(3, 3)
    inertia = torch.diagonal(inertia_full).to(args.device).clamp_min(1e-6)
    # SourceOne racer rotor layout (CAD arm offsets) for the control allocation.
    rotor_x = (-0.1008, 0.1008, -0.1008, 0.1008)
    rotor_y = (-0.0766, -0.0766, 0.0766, 0.0766)
    ctl = PDController(
        rotor_x=rotor_x,
        rotor_y=rotor_y,
        mass=mass,
        dt=_DT,
        inertia=inertia,
        position=(0.0, 0.0, 1.5),
    ).to(args.device)
    veh = ArticulationVehicle(
        robot,
        env_origins=torch.zeros(n, 3, device=args.device),
        dt=_DT,
        body_name="body",
    )

    # Estimation: a noisy IMU + GPS feeding a basic ESKF, init'd from the spawn pose.
    imu_noise = None if args.clean else ImuNoiseConfig()
    gps_noise = (
        None if args.clean else LocalPositionNoiseConfig(pos_std=(args.gps_std,) * 3)
    )
    imu = Imu(num_envs=n, device=args.device, noise=imu_noise)
    gps = LocalPosition(num_envs=n, device=args.device, noise=gps_noise)
    veh.commit_step()
    init = veh.read_state()
    eskf = Eskf(
        position=init.position[0],
        attitude=init.attitude[0],
        device=args.device,
        config=EskfConfig(position_meas_std=args.gps_std),
    )
    inertia_str = [round(x, 6) for x in inertia.tolist()]
    lines.append(f"booted: mass={mass:.4f} kg, inertia_diag={inertia_str}")

    # Phase 1: climb from 1.0 -> hold 1.5 (on the estimate)
    s1, err1 = _fly(args.steps, robot, veh, ctl, imu, gps, eskf)
    p1 = s1.position[0].tolist()
    lines.append(f"phase1 hold (0,0,1.5): true_pos={[round(x, 3) for x in p1]}")

    # Phase 2: step the setpoint laterally to (0.5, 0, 1.5) and track
    ctl.set_position((0.5, 0.0, 1.5))
    s2, err2 = _fly(args.steps, robot, veh, ctl, imu, gps, eskf)
    p2 = s2.position[0].tolist()
    lines.append(f"phase2 track (0.5,0,1.5): true_pos={[round(x, 3) for x in p2]}")
    lines.append(f"mean est-vs-true err: {err1:.3f} m (p1), {err2:.3f} m (p2)")

    held = abs(p1[2] - 1.5) < 0.15 and abs(p1[0]) < 0.15 and abs(p1[1]) < 0.15
    tracked = abs(p2[0] - 0.5) < 0.2 and abs(p2[2] - 1.5) < 0.15
    est_ok = max(err1, err2) < 0.15  # the ESKF estimate tracks truth
    ok = held and tracked and est_ok
    lines.append(
        f"[{'OK' if ok else 'FAIL'}] held={held}, tracked={tracked}, est_ok={est_ok}"
    )
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)  # console (Isaac shows flushed stdout)
Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
sim_app.close()
