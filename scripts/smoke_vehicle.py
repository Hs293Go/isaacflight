"""Boot-smoke the ArticulationVehicle bridge against a live Isaac Lab sim.

Boots Isaac Sim, spawns a single free-flyer Articulation, wraps it in
`ArticulationVehicle`, and runs a PAIRED control: hover thrust
(mass*g/4 per rotor) vs zero thrust. Hover should hold altitude; zero should fall. That
proves the State read (ENU-FLU + NED accessors) and the force-at-links apply path work
end-to-end through the kernel contracts -- the keystone before the DirectRLEnv runner.

Isaac swallows stdout (carb owns the console), so results go to a file.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python scripts/smoke_vehicle.py --headless
"""

import argparse
import os
from pathlib import Path

from isaaclab.app import AppLauncher

# Borrowed from the isaac-drone-racing sibling for the bridge smoke; isaacflight will
# vendor its own free-flyer asset later. The racer is a 0-DOF articulation (props are
# fixed-joint links), so it stands in as a pure rigid free-flyer.
_RACER_USD = str(
    Path(__file__).resolve().parents[2]  # scripts/ -> isaacflight -> python-scripts
    / "isaac-drone-racing/src/isaacrace/assets/racer.usd"
)

parser = argparse.ArgumentParser(description="ArticulationVehicle boot-smoke")
parser.add_argument("--usd", default=_RACER_USD, help="free-flyer USD")
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--out", default="/tmp/isaacflight_smoke.txt")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
import torch  # noqa: E402

from isaacflight import Actuation  # noqa: E402
from isaacflight.examples._scene import add_ground_and_lighting  # noqa: E402, PLC2701
from isaacflight.lab.vehicle import ArticulationVehicle  # noqa: E402

_DT = 0.01
_G = 9.81


def _build_robot() -> Articulation:
    """Spawn ground, light, and the free-flyer; return its Articulation."""
    cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=args.usd),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.5), joint_pos={}, joint_vel={}
        ),
        actuators={},  # 0-DOF: props are nulled fixed-joint links
    )
    add_ground_and_lighting()
    return Articulation(cfg)


def _run(thrust: float, robot: Articulation, veh: ArticulationVehicle):
    """Teleport to the init pose, hold `thrust` N/rotor for args.steps; return State."""
    root = robot.data.default_root_state.clone()
    robot.write_root_pose_to_sim(root[:, :7])
    robot.write_root_velocity_to_sim(root[:, 7:])
    robot.reset()
    veh.reset()
    for _ in range(args.steps):
        veh.commit_step()
        cmd = torch.full((1, 4), thrust, device=robot.device)
        veh.apply_actuation(Actuation(rotor_thrust=cmd))
        robot.write_data_to_sim()
        sim.step()
        robot.update(_DT)
    return veh.read_state()


sim = SimulationContext(SimulationCfg(dt=_DT, device=args.device))
lines = []
ok = False  # verdict; a crash before the OK/FAIL line leaves this False
try:
    robot = _build_robot()
    sim.reset()  # initializes the physics tensor views
    n = robot.num_instances
    mass = float(robot.root_physx_view.get_masses().sum(dim=-1)[0])
    hover = mass * _G / 4.0
    veh = ArticulationVehicle(
        robot,
        env_origins=torch.zeros(n, 3, device=args.device),
        dt=_DT,
        body_name="body",
    )

    s0 = veh.read_state()
    lines += [
        f"booted: n={n} mass={mass:.4f} kg hover/rotor={hover:.4f} N",
        f"start  pos_enu={s0.position[0].tolist()} att_xyzw={s0.attitude[0].tolist()}",
        f"start  pos_ned={s0.position_ned()[0].tolist()} (z should be ~-1.5)",
    ]

    s_hover = _run(hover, robot, veh)
    s_fall = _run(0.0, robot, veh)
    z_hover = float(s_hover.position[0, 2])
    vz_hover = float(s_hover.linear_velocity[0, 2])
    z_fall = float(s_fall.position[0, 2])
    vz_fall = float(s_fall.linear_velocity[0, 2])
    lines += [
        f"hover ({hover:.3f} N/rotor): z={z_hover:+.3f} m  vz={vz_hover:+.3f} m/s",
        f"zero  (0 N/rotor):          z={z_fall:+.3f} m  vz={vz_fall:+.3f} m/s",
    ]
    held = abs(z_hover - 1.5) < 0.5
    fell = z_fall < z_hover - 0.3
    ok = held and fell
    lines.append(
        f"[{'OK' if ok else 'FAIL'}] hover held={held}, zero-thrust fell={fell}"
    )
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)  # console verdict (flushed stdout reaches carb)
Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
os._exit(0 if ok else 1)  # exit code = verdict; skip Isaac's hanging close()
