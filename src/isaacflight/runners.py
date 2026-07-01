"""Runner: drives the step loop. Split runners accommodate SITL vs batched RL.

The `Backend` / `Vehicle` / `State` / `Sensor` DATA contract unifies SITL, racing, and
aerial manipulation. But the EXECUTION model does NOT, and shouldn't: lockstep SITL
blocks a single env on a MAVLink round-trip (wall-clock, hang-prone); batched RL is
vectorized, non-blocking, and many-env. So there are two runners over the same kernel
objects — and the lockstep/hang risk is structurally quarantined to the SITL one, where
it cannot stall the vectorized trainer.

Both are abstract here; the concrete steppers live in the Isaac Lab layer (the
vectorized one wraps Isaac Lab's DirectRLEnv over `clone_environments`, where IDR's
~257k steps/s lives).
"""

from abc import ABC, abstractmethod


class Runner(ABC):
    """Owns a `Vehicle`+`Sensor`s, a `Backend`, and a `Task` (optional); advances time.

    One step: read `State` -> run sensors -> hand state/sensors to the `Backend` -> get
    `Actuation` -> `vehicle.apply_actuation(...)` -> step physics.
    """

    @abstractmethod
    def step(self) -> None:
        """Advance the simulation by one step."""


class LockstepRunner(Runner):
    """Single-vehicle, blocking, wall-clock loop for SITL (PX4 / ArduPilot).

    `Backend.actuation()` blocks on the autopilot's MAVLink lockstep response. The hang
    risk lives HERE and only here: by construction it cannot reach the vectorized
    runner. This is the home for the existing Pegasus/quadsim SITL backends, rebased
    onto the kernel's `Vehicle`.
    """


class VectorizedRunner(Runner):
    """Many-env, non-blocking, as-fast-as-possible loop for batched RL.

    Hosts racing and aerial-manipulation policies over thousands of cloned envs via
    Isaac Lab's DirectRLEnv stepping. Never blocks on an external process — the
    GPU-parallel training that isaac-drone-racing demonstrated (~257k steps/s) lives
    here.
    """
