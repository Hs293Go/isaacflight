"""Slung-payload rig spec: a cable + payload composed onto any airframe at spawn.

The rig is DATA (cable/payload geometry + masses), orthogonal to the airframe spec:
it hangs off `LabVectorizedEnvCfg.payload`, and the lab layer (`isaacflight.lab.slung`)
authors it into the stage as USD prims + passive spherical joints before cloning, so
PhysX absorbs cable and payload as articulation links. Payload state and tether tension
then come from the same batched tensor view as the drone -- there is no analytic
payload dynamics anywhere (PhysX integrates the pendulum; see CLAUDE.md "never ship an
analytic simulation plant").

Ported from the fsc_PegasusSimulator slung-load recipe (branch `dev_ros2_backend`,
`application/slungload` + `fsc_aerial_manipulation`): rigid cylinder cable (collision
off) + cube payload (collision on), analytic uniform-body inertia, passive spherical
joints with no limits or drives. One deliberate change: the rig is authored hanging
straight DOWN (zero joint angle = the hang equilibrium), not horizontal.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PayloadCfg:
    """A cable-slung payload rig (SI units; defaults = the fsc slungload demo).

    Attributes:
        cable_length: hook-to-payload-center cable length [m].
        cable_radius: cable cylinder radius [m].
        cable_mass: TOTAL cable mass [kg], split evenly across `segments`.
        segments: rigid links discretizing the cable (1 = taut-rod pendulum).
        payload_mass: payload mass [kg].
        payload_size: payload cube edge [m].
        hook_offset: cable attachment point in the base body frame (FLU) [m].
        drag_cd: payload drag coefficient (default: cube face-on Cd ~ 1.05,
            Hoerner 1965 "Fluid-Dynamic Drag"; 0 disables payload drag).
        drag_area: payload frontal area [m^2]; None derives `payload_size**2`.
        joint_damping: per-DOF damping on the cable joints [N*m*s/rad]
            (0 = the undamped fsc recipe; applied via the tensor API, not USD).
    """

    cable_length: float = 1.0
    cable_radius: float = 0.01
    cable_mass: float = 0.03
    segments: int = 1
    payload_mass: float = 0.3
    payload_size: float = 0.08
    hook_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    drag_cd: float = 1.05
    drag_area: float | None = None
    joint_damping: float = 0.0

    def __post_init__(self):
        """Validate the rig geometry/masses (fail here, not as a cryptic USD error)."""
        positive = {
            "cable_length": self.cable_length,
            "cable_radius": self.cable_radius,
            "cable_mass": self.cable_mass,
            "payload_mass": self.payload_mass,
            "payload_size": self.payload_size,
        }
        for name, value in positive.items():
            if value <= 0.0:
                raise ValueError(f"PayloadCfg.{name} must be > 0, got {value}")
        if self.segments < 1:
            raise ValueError(f"PayloadCfg.segments must be >= 1, got {self.segments}")
        if self.drag_cd < 0.0 or self.joint_damping < 0.0:
            raise ValueError("PayloadCfg.drag_cd / joint_damping must be >= 0")

    @property
    def seg_length(self) -> float:
        """One cable segment's length [m]."""
        return self.cable_length / self.segments

    @property
    def seg_mass(self) -> float:
        """One cable segment's mass [kg] (total cable mass split evenly)."""
        return self.cable_mass / self.segments

    @property
    def cda(self) -> float:
        """Payload drag-area product Cd*A [m^2] for the quadratic drag force."""
        area = self.drag_area if self.drag_area is not None else self.payload_size**2
        return self.drag_cd * area


@dataclass
class VariableLengthPayloadCfg:
    """Two-rod, prismatic-winch slung payload composed onto an airframe.

    The rigid rod lengths sum to ``minimum_length`` and the prismatic coordinate
    supplies the remaining extension, so total cable length is
    ``minimum_length + joint_position``.
    """

    minimum_length: float = 0.6
    initial_length: float = 1.0
    maximum_length: float = 1.4
    cable_radius: float = 0.01
    rod_a_mass: float = 0.02
    rod_b_mass: float = 0.02
    payload_mass: float = 0.545
    payload_size: float = 0.08
    hook_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    drag_cd: float = 1.05
    drag_area: float | None = None
    joint_damping: float = 0.0

    def __post_init__(self):
        """Validate geometry, masses, and the reset point."""
        positive = {
            "minimum_length": self.minimum_length,
            "maximum_length": self.maximum_length,
            "cable_radius": self.cable_radius,
            "rod_a_mass": self.rod_a_mass,
            "rod_b_mass": self.rod_b_mass,
            "payload_mass": self.payload_mass,
            "payload_size": self.payload_size,
        }
        for name, value in positive.items():
            if value <= 0.0:
                raise ValueError(
                    f"VariableLengthPayloadCfg.{name} must be > 0, got {value}"
                )
        if not self.minimum_length <= self.initial_length <= self.maximum_length:
            raise ValueError(
                "VariableLengthPayloadCfg needs minimum_length <= initial_length "
                "<= maximum_length"
            )
        if self.maximum_length <= self.minimum_length:
            raise ValueError("maximum_length must exceed minimum_length")
        if self.drag_cd < 0.0 or self.joint_damping < 0.0:
            raise ValueError("drag_cd / joint_damping must be >= 0")

    @property
    def rod_a_length(self) -> float:
        """Proximal rigid-rod length [m]."""
        return 0.5 * self.minimum_length

    @property
    def rod_b_length(self) -> float:
        """Distal rigid-rod length [m]."""
        return 0.5 * self.minimum_length

    @property
    def initial_extension(self) -> float:
        """Prismatic reset coordinate [m]."""
        return self.initial_length - self.minimum_length

    @property
    def max_extension(self) -> float:
        """Prismatic upper limit [m]."""
        return self.maximum_length - self.minimum_length

    @property
    def cable_mass(self) -> float:
        """Total mass of both rigid cable segments [kg]."""
        return self.rod_a_mass + self.rod_b_mass

    @property
    def hanging_mass(self) -> float:
        """Mass below the prismatic joint [kg], used by winch feed-forward."""
        return self.rod_b_mass + self.payload_mass

    @property
    def cda(self) -> float:
        """Payload drag-area product Cd*A [m^2]."""
        area = self.drag_area if self.drag_area is not None else self.payload_size**2
        return self.drag_cd * area


def cylinder_inertia_diag(
    mass: float, length: float, radius: float
) -> tuple[float, float, float]:
    """Uniform solid cylinder inertia (Ixx, Iyy, Izz) [kg*m^2], symmetry axis = Z.

    The fsc recipe's `cylinder_inertia_uniform_body_diag`: I_axial = m*r^2/2 about the
    axis, I_trans = m*(3r^2 + L^2)/12 about the two transverse axes.
    """
    i_axial = 0.5 * mass * radius**2
    i_trans = mass * (3.0 * radius**2 + length**2) / 12.0
    return (i_trans, i_trans, i_axial)


def box_inertia_diag(
    mass: float, lx: float, ly: float, lz: float
) -> tuple[float, float, float]:
    """Uniform solid box inertia (Ixx, Iyy, Izz) [kg*m^2] about its center.

    The fsc recipe's `box_inertia_uniform_body_diag`: Ixx = m*(ly^2 + lz^2)/12 etc.
    """
    return (
        mass * (ly**2 + lz**2) / 12.0,
        mass * (lx**2 + lz**2) / 12.0,
        mass * (lx**2 + ly**2) / 12.0,
    )
