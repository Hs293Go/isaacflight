"""Author the slung-payload rig onto a spawned vehicle: USD prims + passive joints.

`author_slung_rig` composes a `PayloadCfg` onto an already-spawned robot prim (the
env_0 template) BEFORE `clone_environments()`: per-segment rigid cylinder links and a
cube payload under the robot prim, chained by passive `UsdPhysics.SphericalJoint`s from
the base body's hook. PhysX absorbs the chain into the vehicle articulation (joints
default `excludeFromArticulation=False`), so the rig replicates with the env and its
state reads from the same batched articulation tensor view as the drone. Geometry and
inertia mirror the fsc_PegasusSimulator slung-load recipe; the chain is authored
hanging straight down so zero joint angle is the hang equilibrium.

Placement assumes the base rigid body sits at the robot root origin (true for the
vendored racer/iris USDs); a craft with an offset base merely starts with a small
initial swing (PhysX reconciles the joint frames from the authored poses).
"""

from __future__ import annotations

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from isaacflight.payload import (
    PayloadCfg,
    VariableLengthPayloadCfg,
    box_inertia_diag,
    cylinder_inertia_diag,
)


def _find_body(robot: Usd.Prim, name: str) -> Usd.Prim:
    """The rigid-body prim named `name` under the robot (the joint anchor)."""
    for prim in Usd.PrimRange(robot):
        if prim.GetName() == name and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
    raise ValueError(
        f"no rigid body '{name}' under {robot.GetPath()} -- is the vehicle USD "
        "spawned, and does its base link carry UsdPhysics.RigidBodyAPI?"
    )


def _rigid_xform(
    stage: Usd.Stage,
    path: str,
    translation: tuple[float, float, float],
    mass: float,
    inertia: tuple[float, float, float],
    orientation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> Usd.Prim:
    """An Xform rigid body at `translation` (robot-local) with explicit mass/inertia."""
    prim = stage.DefinePrim(Sdf.Path(path), "Xform")
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3f(*map(float, translation)))
    if orientation_wxyz != (1.0, 0.0, 0.0, 0.0):
        w, x, y, z = orientation_wxyz
        xform.AddOrientOp().Set(
            Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))
        )
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr().Set(float(mass))
    mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*inertia))
    mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    return prim


def _spherical_joint(
    stage: Usd.Stage,
    path: str,
    body0: Usd.Prim,
    body1: Usd.Prim,
    pos0: tuple[float, float, float],
    pos1: tuple[float, float, float],
) -> None:
    """A passive ball joint pinning `body1` at `pos1` to `body0` at `pos0`.

    No limits, no drives, `excludeFromArticulation` left at its False default so PhysX
    absorbs body1 into body0's articulation (the fsc `create_spherical_joint` shape).
    """
    joint = UsdPhysics.SphericalJoint.Define(stage, Sdf.Path(path))
    joint.CreateBody0Rel().SetTargets([body0.GetPath()])
    joint.CreateBody1Rel().SetTargets([body1.GetPath()])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float, pos0)))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*map(float, pos1)))


def _prismatic_joint(
    stage: Usd.Stage,
    path: str,
    body0: Usd.Prim,
    body1: Usd.Prim,
    pos0: tuple[float, float, float],
    pos1: tuple[float, float, float],
    upper: float,
) -> None:
    """A drive-free prismatic constraint whose positive local Z extends cable."""
    joint = UsdPhysics.PrismaticJoint.Define(stage, Sdf.Path(path))
    joint.CreateBody0Rel().SetTargets([body0.GetPath()])
    joint.CreateBody1Rel().SetTargets([body1.GetPath()])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float, pos0)))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*map(float, pos1)))
    joint.CreateAxisAttr().Set("Z")
    joint.CreateLowerLimitAttr().Set(0.0)
    joint.CreateUpperLimitAttr().Set(float(upper))


def author_slung_rig(
    stage: Usd.Stage,
    robot_prim_path: str,
    cfg: PayloadCfg,
    base_body_name: str = "body",
) -> None:
    """Compose the cable + payload rig under a spawned robot prim, hanging down.

    Call between the vehicle spawn and `clone_environments()` (all stage-structure
    edits precede the reset). Authors, hanging straight down from the hook so the rest
    pose has zero joint angles: `cable_0..segments-1` cylinder links (collision OFF),
    a `payload` cube (collision ON), and the passive spherical joint chain
    `joint_hook` -> `joint_cable_i` -> `joint_payload`.

    Args:
        stage: the USD stage holding the spawned vehicle.
        robot_prim_path: the vehicle prim (e.g. "/World/envs/env_0/Robot"); rig prims
            and joints are authored under it so env cloning replicates them.
        cfg: the rig spec (geometry, masses, hook offset).
        base_body_name: the base rigid body the hook attaches to.
    """
    robot = stage.GetPrimAtPath(robot_prim_path)
    if not robot or not robot.IsValid():
        raise ValueError(f"no robot prim at {robot_prim_path}")
    base = _find_body(robot, base_body_name)
    hx, hy, hz = cfg.hook_offset
    seg_l, half = cfg.seg_length, cfg.seg_length / 2.0

    links = []
    for i in range(cfg.segments):
        path = f"{robot_prim_path}/cable_{i}"
        prim = _rigid_xform(
            stage,
            path,
            (hx, hy, hz - (i + 0.5) * seg_l),
            cfg.seg_mass,
            cylinder_inertia_diag(cfg.seg_mass, seg_l, cfg.cable_radius),
        )
        geom = UsdGeom.Cylinder.Define(stage, Sdf.Path(path + "/geom"))
        geom.CreateHeightAttr(seg_l)
        geom.CreateRadiusAttr(cfg.cable_radius)
        geom.CreateAxisAttr("Z")
        r = cfg.cable_radius
        geom.CreateExtentAttr([Gf.Vec3f(-r, -r, -half), Gf.Vec3f(r, r, half)])
        collision = UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        collision.CreateCollisionEnabledAttr().Set(False)  # the cable never collides
        links.append(prim)

    payload_path = f"{robot_prim_path}/payload"
    s = cfg.payload_size
    payload = _rigid_xform(
        stage,
        payload_path,
        (hx, hy, hz - cfg.cable_length),
        cfg.payload_mass,
        box_inertia_diag(cfg.payload_mass, s, s, s),
    )
    cube = UsdGeom.Cube.Define(stage, Sdf.Path(payload_path + "/geom"))
    cube.CreateSizeAttr(s)
    e = s / 2.0
    cube.CreateExtentAttr([Gf.Vec3f(-e, -e, -e), Gf.Vec3f(e, e, e)])
    collision = UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    collision.CreateCollisionEnabledAttr().Set(True)  # payload-ground contact is real

    # Joint anchors are body-local: the hook in the base frame, segment ends at
    # (0, 0, +-seg_l/2), the payload at its center -- consistent with the authored
    # translations above, so the initial joint coordinates are exactly zero.
    _spherical_joint(
        stage,
        f"{robot_prim_path}/joint_hook",
        base,
        links[0],
        (hx, hy, hz),
        (0.0, 0.0, half),
    )
    for i in range(1, cfg.segments):
        _spherical_joint(
            stage,
            f"{robot_prim_path}/joint_cable_{i}",
            links[i - 1],
            links[i],
            (0.0, 0.0, -half),
            (0.0, 0.0, half),
        )
    _spherical_joint(
        stage,
        f"{robot_prim_path}/joint_payload",
        links[-1],
        payload,
        (0.0, 0.0, -half),
        (0.0, 0.0, 0.0),
    )


def author_variable_slung_rig(
    stage: Usd.Stage,
    robot_prim_path: str,
    cfg: VariableLengthPayloadCfg,
    base_body_name: str = "body",
) -> None:
    """Compose the X650-style two-rod prismatic winch, hanging at reset.

    Both rod frames have local +Z pointing downward. Consequently the prismatic
    coordinate is extension-positive and a positive retracting winch force maps to
    negative joint effort.
    """
    robot = stage.GetPrimAtPath(robot_prim_path)
    if not robot or not robot.IsValid():
        raise ValueError(f"no robot prim at {robot_prim_path}")
    base = _find_body(robot, base_body_name)
    hx, hy, hz = cfg.hook_offset
    la, lb, ext = cfg.rod_a_length, cfg.rod_b_length, cfg.initial_extension
    # 180 degrees about local X: local +Z is robot/world -Z (extension direction).
    down = (0.0, 1.0, 0.0, 0.0)
    rod_a = _rigid_xform(
        stage,
        f"{robot_prim_path}/rod_a",
        (hx, hy, hz - 0.5 * la),
        cfg.rod_a_mass,
        cylinder_inertia_diag(cfg.rod_a_mass, la, cfg.cable_radius),
        down,
    )
    rod_b = _rigid_xform(
        stage,
        f"{robot_prim_path}/rod_b",
        (hx, hy, hz - la - ext - 0.5 * lb),
        cfg.rod_b_mass,
        cylinder_inertia_diag(cfg.rod_b_mass, lb, cfg.cable_radius),
        down,
    )
    for name, length in (("rod_a", la), ("rod_b", lb)):
        path = f"{robot_prim_path}/{name}/geom"
        geom = UsdGeom.Cylinder.Define(stage, Sdf.Path(path))
        geom.CreateHeightAttr(length)
        geom.CreateRadiusAttr(cfg.cable_radius)
        geom.CreateAxisAttr("Z")
        r, half = cfg.cable_radius, 0.5 * length
        geom.CreateExtentAttr(
            [Gf.Vec3f(-r, -r, -half), Gf.Vec3f(r, r, half)]
        )
        collision = UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        collision.CreateCollisionEnabledAttr().Set(False)

    payload_path = f"{robot_prim_path}/payload"
    s = cfg.payload_size
    payload = _rigid_xform(
        stage,
        payload_path,
        (hx, hy, hz - cfg.initial_length),
        cfg.payload_mass,
        box_inertia_diag(cfg.payload_mass, s, s, s),
    )
    cube = UsdGeom.Cube.Define(stage, Sdf.Path(payload_path + "/geom"))
    cube.CreateSizeAttr(s)
    e = 0.5 * s
    cube.CreateExtentAttr([Gf.Vec3f(-e, -e, -e), Gf.Vec3f(e, e, e)])
    collision = UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    collision.CreateCollisionEnabledAttr().Set(True)

    _spherical_joint(
        stage,
        f"{robot_prim_path}/joint_hook",
        base,
        rod_a,
        (hx, hy, hz),
        (0.0, 0.0, -0.5 * la),
    )
    _prismatic_joint(
        stage,
        f"{robot_prim_path}/joint_winch",
        rod_a,
        rod_b,
        (0.0, 0.0, 0.5 * la),
        (0.0, 0.0, -0.5 * lb),
        cfg.max_extension,
    )
    _spherical_joint(
        stage,
        f"{robot_prim_path}/joint_payload",
        rod_b,
        payload,
        (0.0, 0.0, 0.5 * lb),
        (0.0, 0.0, 0.0),
    )
