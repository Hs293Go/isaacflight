"""Vehicle: an Isaac Lab Articulation — floating base + rotors + optional arm joints.

The unifying vehicle abstraction. A free-flyer (the IDR racer) is the degenerate,
no-joints case; an aerial manipulator adds actuated arm joints — but BOTH are one
`Articulation`, read and written through the modern tensor API (NOT the deprecated
`dynamic_control` that Pegasus/quadsim use). Batch-native: every method spans
(num_envs, ...). This kernel ABC is Isaac-free so it imports without booting the sim;
the concrete implementation lives in the Isaac Lab layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaacflight.actuation import Actuation
    from isaacflight.state import State


class Vehicle(ABC):
    """A batched, articulated flying vehicle (base + rotors + optional joints)."""

    @abstractmethod
    def read_state(self) -> State:
        """Read the batched `State` (ENU-FLU) from the Articulation tensor view."""

    @abstractmethod
    def apply_actuation(self, actuation: Actuation) -> None:
        """Apply the rotor wrench and any joint efforts to the Articulation.

        The plant maps ``actuation.rotor`` to a body wrench
        (``set_external_force_and_torque``); ``joint_effort`` / ``joint_position`` drive
        the arm joints. The racer omits the joint fields.
        """

    @abstractmethod
    def reset(self, env_ids: Any = None) -> None:
        """Reset pose / velocity / joint state for the given envs.

        Stage-structure changes must run before ``world.reset()`` (the kernel lifecycle
        invariant); per-step state resets use the tensor write API.
        """
