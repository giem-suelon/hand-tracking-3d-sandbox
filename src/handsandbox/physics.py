"""Bullet physics world (headless, y-up). The only core module importing panda3d."""

from __future__ import annotations

import math

import numpy as np
from panda3d.bullet import (
    BulletBoxShape,
    BulletCylinderShape,
    BulletRigidBodyNode,
    BulletSphereShape,
    BulletWorld,
    YUp,
)
from panda3d.core import NodePath, Quat, Vec3

from handsandbox.config import PHYSICS_DT, TABLE_X, TABLE_Z
from handsandbox.types import ObjectInfo

PALM_RADIUS = 0.04
RESPAWN_Y = -1.0


class _Body:
    def __init__(self, np_: NodePath, node, radius, spawn, mass, kind, dims):
        self.np = np_
        self.kind = kind  # "box" | "sphere" | "cylinder"
        self.dims = dims  # add_* size arguments, see PhysicsWorld.shape_info
        self.node = node
        self.radius = radius
        self.spawn = spawn  # (x, y, z)
        self.mass = mass


class PhysicsWorld:
    def __init__(self) -> None:
        self.world = BulletWorld()
        self.world.setGravity(Vec3(0, -9.81, 0))
        self.root = NodePath("physics")
        self._bodies: dict[int, _Body] = {}
        self._next_id = 0
        self._palms: dict[str, tuple[NodePath, BulletRigidBodyNode]] = {}
        self._palm_pos: dict[str, np.ndarray] = {}
        self._held: dict[int, tuple[str, np.ndarray]] = {}  # obj_id -> (hand, offset)
        self._add_table()

    # ---- construction -------------------------------------------------
    def _attach(self, node: BulletRigidBodyNode, name: str, pos) -> NodePath:
        path = self.root.attachNewNode(node)
        path.setPos(*pos)
        self.world.attachRigidBody(node)
        return path

    def _add_table(self) -> None:
        hx = (TABLE_X[1] - TABLE_X[0]) / 2
        hz = (TABLE_Z[1] - TABLE_Z[0]) / 2
        node = BulletRigidBodyNode("table")
        node.addShape(BulletBoxShape(Vec3(hx, 0.05, hz)))
        node.setFriction(0.8)
        self._attach(
            node,
            "table",
            ((TABLE_X[0] + TABLE_X[1]) / 2, -0.05, (TABLE_Z[0] + TABLE_Z[1]) / 2),
        )

    def _add_dynamic(self, shape, radius, pos, mass, name, dims) -> int:
        node = BulletRigidBodyNode(name)
        node.addShape(shape)
        node.setMass(mass)
        node.setFriction(0.6)
        node.setRestitution(0.2)
        node.setLinearDamping(0.05)
        node.setAngularDamping(0.1)
        node.setDeactivationEnabled(False)
        path = self._attach(node, name, pos)
        oid = self._next_id
        self._next_id += 1
        self._bodies[oid] = _Body(
            path, node, radius, tuple(float(v) for v in pos), mass, name, dims
        )
        return oid

    def add_box(self, half_extents: tuple, pos: tuple, mass: float = 0.2) -> int:
        hx, hy, hz = half_extents
        shape = BulletBoxShape(Vec3(hx, hy, hz))
        return self._add_dynamic(
            shape, math.sqrt(hx * hx + hy * hy + hz * hz), pos, mass, "box",
            (float(hx), float(hy), float(hz)),
        )

    def add_sphere(self, radius: float, pos: tuple, mass: float = 0.1) -> int:
        return self._add_dynamic(
            BulletSphereShape(radius), radius, pos, mass, "sphere", (float(radius),)
        )

    def add_cylinder(self, radius: float, height: float, pos: tuple, mass: float = 0.15) -> int:
        shape = BulletCylinderShape(radius, height, YUp)
        r = math.sqrt(radius * radius + (height / 2) ** 2)
        return self._add_dynamic(
            shape, r, pos, mass, "cylinder", (float(radius), float(height))
        )

    # ---- palms --------------------------------------------------------
    def set_palm(self, hand: str, pos: np.ndarray) -> None:
        pos = np.asarray(pos, dtype=float)
        if hand not in self._palms:
            node = BulletRigidBodyNode(f"palm_{hand}")
            node.addShape(BulletSphereShape(PALM_RADIUS))
            node.setKinematic(True)
            node.setDeactivationEnabled(False)
            path = self._attach(node, "palm", pos)
            self._palms[hand] = (path, node)
        else:
            self._palms[hand][0].setPos(*pos)
        self._palm_pos[hand] = pos.copy()

    def remove_palm(self, hand: str) -> None:
        for oid in [o for o, (h, _) in self._held.items() if h == hand]:
            self.release(oid, np.zeros(3))
        entry = self._palms.pop(hand, None)
        self._palm_pos.pop(hand, None)
        if entry is not None:
            path, node = entry
            self.world.removeRigidBody(node)
            path.removeNode()

    # ---- grabbing -----------------------------------------------------
    def hold(self, hand: str, obj_id: int) -> bool:
        """Hold obj_id at its current offset from the palm. Returns False if
        the hand has no palm or obj_id is unknown (nothing is held)."""
        body = self._bodies.get(obj_id)
        palm = self._palm_pos.get(hand)
        if body is None or palm is None:
            return False
        pos = np.array(body.np.getPos(), dtype=float)
        body.node.setLinearVelocity(Vec3(0, 0, 0))
        body.node.setAngularVelocity(Vec3(0, 0, 0))
        body.node.setKinematic(True)
        self._held[obj_id] = (hand, pos - palm)
        return True

    def release(self, obj_id: int, velocity: np.ndarray) -> None:
        body = self._bodies[obj_id]
        self._held.pop(obj_id, None)
        body.node.setKinematic(False)
        body.node.setActive(True)
        v = np.asarray(velocity, dtype=float)
        body.node.setLinearVelocity(Vec3(float(v[0]), float(v[1]), float(v[2])))

    # ---- simulation ---------------------------------------------------
    def step(self, dt: float) -> None:
        for oid, (hand, offset) in self._held.items():
            palm = self._palm_pos.get(hand)
            if palm is not None:
                self._bodies[oid].np.setPos(*(palm + offset))
        self.world.doPhysics(dt, 8, PHYSICS_DT)
        for oid, body in self._bodies.items():
            if body.np.getY() < RESPAWN_Y:
                self._respawn(oid, body)

    def _respawn(self, oid: int, body: _Body) -> None:
        self._held.pop(oid, None)
        body.node.setKinematic(False)
        body.np.setPos(*body.spawn)
        body.np.setQuat(Quat.identQuat())
        body.node.clearForces()
        body.node.setLinearVelocity(Vec3(0, 0, 0))
        body.node.setAngularVelocity(Vec3(0, 0, 0))
        body.node.setActive(True)

    def reset(self) -> None:
        self._held.clear()
        for oid, body in self._bodies.items():
            self._respawn(oid, body)

    # ---- queries ------------------------------------------------------
    def objects(self) -> list[ObjectInfo]:
        return [
            ObjectInfo(id=oid, pos=np.array(b.np.getPos(), dtype=float), radius=b.radius)
            for oid, b in self._bodies.items()
        ]

    def shape_info(self, obj_id: int) -> tuple[str, tuple]:
        """Kind and size of an object, as given to its add_* call.

        ("box", (hx, hy, hz)) half extents; ("sphere", (radius,));
        ("cylinder", (radius, height)) with the axis along y.
        """
        b = self._bodies[obj_id]
        return b.kind, b.dims

    def pose(self, obj_id: int) -> tuple[np.ndarray, np.ndarray]:
        b = self._bodies[obj_id]
        q = b.np.getQuat()
        return (
            np.array(b.np.getPos(), dtype=float),
            np.array([q.getR(), q.getI(), q.getJ(), q.getK()], dtype=float),
        )


def default_scene(world: PhysicsWorld) -> list[int]:
    ids: list[int] = []
    for x in (-0.36, -0.12, 0.12, 0.36):
        ids.append(world.add_box((0.04, 0.04, 0.04), (x, 0.04, -0.15)))
    for x in (-0.3, -0.1, 0.1, 0.3):
        ids.append(world.add_sphere(0.04, (x, 0.04, 0.0)))
    for x in (-0.2, 0.2):
        ids.append(world.add_cylinder(0.035, 0.1, (x, 0.05, 0.15)))
    return ids
