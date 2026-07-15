"""Micro-benchmarks for the isaacflight kernel (so3 / PID / ESKF / airframe).

Torch-only -- no sim boot. Prints markdown tables (median iterations/sec and batch
elements/sec) per op, batch size, and device; the published numbers live in
docs/benchmarks.md. Run from the repo root:

    env -u PYTHONPATH uv run python scripts/bench_kernel.py [--out docs/benchmarks.md]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import time

import torch

from isaacflight import so3
from isaacflight.classical_gnc.control import ClassicalControllerBackend
from isaacflight.classical_gnc.controller import InertialProperties
from isaacflight.classical_gnc.eskf import Eskf, EskfConfig
from isaacflight.classical_gnc.pid_controller import PIDController, PIDControllerCfg
from isaacflight.classical_gnc.pinv_allocator import PinvAllocator
from isaacflight.motor import InstantMotor
from isaacflight.quadrotor import Quadrotor
from isaacflight.state import State

BATCHES = [1, 64, 1024, 16384]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

# Test-airframe geometry (mirrors tests/test_kernel.py _TEST_GEOM; SourceOne scale)
ROTOR_X = (-0.1, 0.1, -0.1, 0.1)
ROTOR_Y = (-0.08, -0.08, 0.08, 0.08)
YAW_SIGNS = (1.0, -1.0, -1.0, 1.0)
KAPPA = 0.0157
MASS = 0.75
INERTIA = (0.0025, 0.0025, 0.004)
DT = 0.01


def _rand_unit_quat(n: int, device: str, gen: torch.Generator) -> torch.Tensor:
    q = torch.randn(n, 4, generator=gen).to(device)
    return q / q.norm(dim=-1, keepdim=True)


def _bench(fn, device: str, target_s: float = 0.15, n_meas: int = 5) -> float:
    """Median iterations/sec of fn() (warmup + cuda sync around each measurement)."""
    for _ in range(10):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    if device == "cuda":
        torch.cuda.synchronize()
    est = time.perf_counter() - t0
    k = max(3, min(50_000, int(target_s / max(est, 1e-7))))
    rates = []
    for _ in range(n_meas):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(k):
            fn()
        if device == "cuda":
            torch.cuda.synchronize()
        rates.append(k / (time.perf_counter() - t0))
    return statistics.median(rates)


def _make_state(n: int, device: str, gen: torch.Generator) -> State:
    return State(
        position=(torch.randn(n, 3, generator=gen) * 0.5).to(device),
        attitude=_rand_unit_quat(n, device, gen),
        linear_velocity=(torch.randn(n, 3, generator=gen) * 0.2).to(device),
        angular_velocity=(torch.randn(n, 3, generator=gen) * 0.1).to(device),
        linear_acceleration=torch.zeros(n, 3, device=device),
    )


def _cases(n: int, device: str, gen: torch.Generator):
    """(name, thunk) benchmark cases for one batch size on one device."""
    q = _rand_unit_quat(n, device, gen)
    q2 = _rand_unit_quat(n, device, gen)
    rpy = ((torch.rand(n, 3, generator=gen) * 2 - 1) * 1.2).to(device)

    pd = ClassicalControllerBackend(
        ctrl=PIDController(PinvAllocator(ROTOR_X, ROTOR_Y), PIDControllerCfg(dt=DT)),
        inertial=InertialProperties(
            torch.as_tensor(MASS, dtype=torch.float32),
            torch.as_tensor(INERTIA, dtype=torch.float32),
        ),
        position=(0.0, 0.0, 1.5),
    ).to(device)
    state = _make_state(n, device, gen)
    pd.update_state(state)  # size the integrator once

    def pd_step():
        pd.update_state(state)
        return pd.actuation()

    quad = Quadrotor(ROTOR_X, ROTOR_Y, YAW_SIGNS, KAPPA, InstantMotor(6.0)).to(device)
    action = ((torch.rand(n, 4, generator=gen) * 2) - 1).to(device)

    att0 = torch.zeros(n, 4, device=device)
    att0[:, 3] = 1.0
    eskf = Eskf(
        position=torch.zeros(n, 3, device=device),
        attitude=att0,
        device=device,
        config=EskfConfig(),
    )
    accel = torch.tensor([0.0, 0.0, 9.81], device=device).expand(n, 3)
    gyro = (torch.randn(n, 3, generator=gen) * 0.01).to(device)
    fix = (torch.randn(n, 3, generator=gen) * 0.05).to(device)

    def eskf_cycle():
        eskf.predict(accel, gyro, DT)
        eskf.update_position(fix)

    return [
        ("so3.quat_to_matrix", lambda: so3.quat_to_matrix(q)),
        ("so3.quat_multiply", lambda: so3.quat_multiply(q, q2)),
        ("so3 euler->quat->euler", lambda: so3.quat_to_euler(so3.euler_to_quat(rpy))),
        ("ClassicalControllerBackend state->wrench", pd_step),
        ("Quadrotor.thrusts cmd->force", lambda: quad.thrusts(action, DT)),
        ("ESKF predict+update", eskf_cycle),
    ]


def main() -> None:
    """Run every case over BATCHES x DEVICES and print/append markdown tables."""
    parser = argparse.ArgumentParser(description="isaacflight kernel micro-benchmarks")
    parser.add_argument("--out", default=None, help="also append the tables to a file")
    args = parser.parse_args()

    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    lines = [f"torch {torch.__version__} | threads {torch.get_num_threads()}"]
    if torch.cuda.is_available():
        lines.append(f"cuda {torch.version.cuda} | gpu {torch.cuda.get_device_name(0)}")

    rows: list[tuple[str, str, int, float]] = []
    with torch.inference_mode():
        for device in DEVICES:
            for n in BATCHES:
                for name, fn in _cases(n, device, gen):
                    rows.append((name, device, n, _bench(fn, device)))
                print(f"done: {device} n={n}", flush=True)

    ops = list(dict.fromkeys(name for name, _, _, _ in rows))
    header = "| op | device | " + " | ".join(f"n={b}" for b in BATCHES) + " |"
    rule = "|" + "---|" * (len(BATCHES) + 2)
    for title, cell in (
        ("Median iterations/sec (higher is better)", lambda r, _b: f"{r:,.0f}"),
        ("Throughput: batch elements/sec (rate x n)", lambda r, b: f"{r * b:,.3g}"),
    ):
        lines += ["", f"### {title}", "", header, rule]
        for name in ops:
            for device in DEVICES:
                vals = {
                    b: r for (op, dev, b, r) in rows if op == name and dev == device
                }
                cells = " | ".join(cell(vals[b], b) for b in BATCHES)
                lines.append(f"| {name} | {device} | {cells} |")

    report = "\n".join(lines)
    print("\n" + report, flush=True)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
