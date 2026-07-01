"""Actuation: torch, batched, command over a vehicle's actuators — rotors AND joints.

The backend stress test (PX4 SITL · racing RL · aerial manipulator) showed that
Pegasus's rotor-only `input_reference()` cannot express an aerial manipulator.
`Actuation` generalizes it: per-rotor commands (mapped to a body wrench by the plant)
plus optional joint efforts/positions for an arm (driven onto the `Articulation`
joints). A free-flyer racer is the no-joints case; a manipulator is the full case.
Batch-native: every field carries a leading env dim.
"""

from dataclasses import dataclass

import torch


@dataclass
class Actuation:
    """What a `Backend` emits each step (the generalization of `input_reference()`).

    Attributes:
        rotor: (..., n_rotors) per-rotor command (normalized motor / thrust); the plant
          maps it to a body wrench (``set_external_force_and_torque``). None for
          joint-only vehicles.
        wrench: optional ``(force, torque)`` body-FLU wrench applied DIRECTLY (each
          (..., 3)), bypassing the rotor->plant map -- for a controller / effectiveness
          model that already produces a body wrench. Mutually exclusive with ``rotor``.
        joint_effort: (..., n_joints) joint torque/effort targets for the arm; None for
          free-flyers.
        joint_position: (..., n_joints) optional joint position targets
          (position-controlled arms); mutually exclusive with ``joint_effort`` per
          joint.
    """

    rotor: torch.Tensor | None = None
    wrench: tuple[torch.Tensor, torch.Tensor] | None = None
    joint_effort: torch.Tensor | None = None
    joint_position: torch.Tensor | None = None
