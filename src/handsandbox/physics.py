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

from handsandbox import config
from handsandbox.config import PHYSICS_DT, TABLE_X, TABLE_Z
from handsandbox.types import ObjectInfo

PALM_RADIUS = 0.04
RESPAWN_Y = -1.0
GRIP_EASE_SECONDS = 0.1  # a grabbed object eases from its grab offset to the grip over this time
GRIP_OFFSET_FRACTION = 0.5  # grip offset = (0, -radius * this, 0): held just under the palm
GHOST_MAX_SECONDS = 1.0  # longest a releasing palm stays non-colliding
ROTATION_SETTLE = 0.15  # s after a grab before the object turns with the hand
HOVER_GAP = 0.003  # a held block hovers this far above what is under it


# ---- quaternion helpers, (w, x, y, z) ------------------------------------
def _qmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _yaw_quat(yaw: float) -> np.ndarray:
    """Rotation by yaw about the vertical (y) axis."""
    return np.array([math.cos(yaw / 2), 0.0, math.sin(yaw / 2), 0.0])


def _level(q: np.ndarray) -> np.ndarray:
    """The upright orientation keeping q's turn about the vertical."""
    m = _qmat(q)
    ax = m[:, 0] if abs(m[1, 0]) < 0.9 else m[:, 2]  # local x, or z if x points up
    return _yaw_quat(math.atan2(-ax[2], ax[0]))


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _qconj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _from_matrix(m: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = 2 * math.sqrt(t + 1)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(max(1 + m[i, i] - m[j, j] - m[k, k], 1e-12))
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def _angle_axis(q: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of q, shortest way round."""
    if q[0] < 0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-9:
        return np.zeros(3)
    return q[1:] / s * 2 * math.atan2(s, q[0])


def _slerp(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + k * (b - a)
    else:
        th = math.acos(d)
        q = (math.sin((1 - k) * th) * a + math.sin(k * th) * b) / math.sin(th)
    return q / np.linalg.norm(q)


class _Hold:
    def __init__(self, hand: str, start: np.ndarray, grip: np.ndarray, q0=None, q1=None,
                 obj_q=None, hand_q=None) -> None:
        self.hand = hand
        self.start = start  # offset from the palm at grab time
        self.grip = grip  # offset the object eases to
        self.q0, self.q1 = q0, q1  # orientation at grab -> upright (level-hold blocks)
        # Follow-the-hand: the object's and the hand's orientation at grab
        # time; later the object turns by however much the hand has turned.
        self.obj_q, self.hand_q = obj_q, hand_q
        self.elapsed = 0.0

    def quat(self) -> np.ndarray | None:
        if self.q0 is None:
            return None
        return _slerp(self.q0, self.q1, min(self.elapsed / GRIP_EASE_SECONDS, 1.0))

    def offset(self) -> np.ndarray:
        k = min(self.elapsed / GRIP_EASE_SECONDS, 1.0)
        return self.start + (self.grip - self.start) * k


class _Body:
    def __init__(self, np_: NodePath, node, radius, spawn, mass, kind, dims):
        self.np = np_
        self.kind = kind  # "box" | "sphere" | "cylinder"
        self.dims = dims  # add_* size arguments, see PhysicsWorld.shape_info
        self.node = node
        self.radius = radius
        self.spawn = spawn  # (x, y, z)
        self.mass = mass
        # Half height when upright (boxes: hy; spheres: r; cylinders: h/2).
        self.half_h = {"box": lambda: dims[1], "sphere": lambda: dims[0], "cylinder": lambda: dims[1] / 2}[kind]()


class PhysicsWorld:
    def __init__(self) -> None:
        self.world = BulletWorld()
        self.world.setGravity(Vec3(0, -9.81, 0))
        self.root = NodePath("physics")
        self._bodies: dict[int, _Body] = {}
        self._next_id = 0
        self._palms: dict[str, tuple[NodePath, BulletRigidBodyNode]] = {}
        self._palm_pos: dict[str, np.ndarray] = {}
        self._held: dict[int, _Hold] = {}
        # hand -> (released obj_id, seconds): a palm that just let go of an
        # object it overlaps is taken out of the world until they separate,
        # so the palm collider does not shove a throw off course.
        self._ghost: dict[str, tuple[int, float]] = {}
        # Palms whose collider is out of the world: while holding (the held
        # object is the hand's contact; the palm must not shove a stack it is
        # lowering a block onto) and as a ghost just after a release.
        self._palm_out: set[str] = set()
        # Smoothed palm orientation (quaternion) and its spin (rad/s, world).
        self._palm_q: dict[str, np.ndarray] = {}
        self._palm_q_target: dict[str, np.ndarray] = {}
        self._palm_spin: dict[str, np.ndarray] = {}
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
        stack = name == "box"
        node.setFriction(0.9 if stack else 0.6)
        node.setRestitution(0.0 if stack else 0.2)
        node.setLinearDamping(0.05)
        node.setAngularDamping(0.3 if stack else 0.1)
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
    def set_palm(self, hand: str, pos: np.ndarray, rot: np.ndarray | None = None) -> None:
        """Move a palm; ``rot`` (3x3) is the hand's orientation, which held
        objects follow."""
        pos = np.asarray(pos, dtype=float)
        if rot is not None:
            q = _from_matrix(np.asarray(rot, dtype=float))
            prev = self._palm_q.get(hand)
            if prev is not None and float(np.dot(prev, q)) < 0:
                q = -q  # same rotation, kept on prev's side for smooth blending
            self._palm_q_target[hand] = q
            self._palm_q.setdefault(hand, q)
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
        for oid in [o for o, h in self._held.items() if h.hand == hand]:
            self.release(oid, np.zeros(3))
        self._ghost.pop(hand, None)
        entry = self._palms.get(hand)
        if entry is not None:
            path, node = entry
            if hand not in self._palm_out:
                self.world.removeRigidBody(node)
            path.removeNode()
        self._palms.pop(hand, None)
        self._palm_pos.pop(hand, None)
        for d in (self._palm_q, self._palm_q_target, self._palm_spin):
            d.pop(hand, None)
        self._palm_out.discard(hand)

    def _palm_remove(self, hand: str) -> None:
        if hand in self._palms and hand not in self._palm_out:
            self.world.removeRigidBody(self._palms[hand][1])
            self._palm_out.add(hand)

    def _palm_restore(self, hand: str) -> None:
        """Put a palm collider back, unless it still holds or ghosts something."""
        if hand not in self._palm_out or hand not in self._palms or hand in self._ghost:
            return
        if any(h.hand == hand for h in self._held.values()):
            return
        self.world.attachRigidBody(self._palms[hand][1])
        self._palm_out.discard(hand)

    # ---- grabbing -----------------------------------------------------
    def hold(self, hand: str, obj_id: int) -> bool:
        """Hold obj_id at the palm: its offset from the palm eases from the
        grab-time offset to the grip offset (0, -radius/2, 0) over
        GRIP_EASE_SECONDS. Returns False if the hand has no palm or obj_id is
        unknown (nothing is held)."""
        body = self._bodies.get(obj_id)
        palm = self._palm_pos.get(hand)
        if body is None or palm is None:
            return False
        pos = np.array(body.np.getPos(), dtype=float)
        body.node.setLinearVelocity(Vec3(0, 0, 0))
        body.node.setAngularVelocity(Vec3(0, 0, 0))
        body.node.setKinematic(True)
        grip = np.array([0.0, -GRIP_OFFSET_FRACTION * body.radius, 0.0])
        q0 = q1 = obj_q = hand_q = None
        hq = self._palm_q.get(hand)
        if hq is not None and not (config.HOLD_LEVEL and body.kind == "box"):
            obj_q, hand_q = self.pose(obj_id)[1], hq.copy()  # turns with the hand
        elif body.kind == "box":  # blocks square up level while held
            q0 = self.pose(obj_id)[1]
            q1 = _level(q0)
        self._held[obj_id] = _Hold(hand, pos - palm, grip, q0, q1, obj_q, hand_q)
        self._palm_remove(hand)
        return True

    def release(self, obj_id: int, velocity: np.ndarray) -> None:
        body = self._bodies[obj_id]
        h = self._held.pop(obj_id, None)
        if h is not None and h.hand in self._palms:
            self._palm_remove(h.hand)
            self._ghost[h.hand] = (obj_id, 0.0)
        body.node.setKinematic(False)
        body.node.setActive(True)
        v = np.asarray(velocity, dtype=float)
        if body.kind == "box" and float(np.linalg.norm(v)) < config.PLACE_SPEED:  # read live: adjustable in Settings
            self._place(obj_id)  # slow release: set it down, no throw
            return
        body.node.setLinearVelocity(Vec3(float(v[0]), float(v[1]), float(v[2])))
        if h is not None and h.hand_q is not None:
            # A flick of the wrist spins what is thrown.
            w = self._palm_spin.get(h.hand, np.zeros(3))
            n = float(np.linalg.norm(w))
            if n > config.MAX_SPIN:
                w = w * (config.MAX_SPIN / n)
            body.node.setAngularVelocity(Vec3(*(float(c) for c in w)))

    def _place(self, obj_id: int) -> None:
        """Set a block down at rest, level; if it is over another block and
        close to its centre, square it onto that block (stack assist)."""
        body = self._bodies[obj_id]
        pos, q = self.pose(obj_id)
        q = _level(q)
        under = self._support_under(obj_id, pos)
        if under is not None:
            ob = self._bodies[under]
            opos, oq = self.pose(under)
            if float(np.hypot(pos[0] - opos[0], pos[2] - opos[2])) <= config.STACK_SNAP:
                pos = np.array([opos[0], opos[1] + ob.half_h + body.half_h + 0.001, opos[2]])
                q = _level(oq)
        body.np.setPos(*pos)
        body.np.setQuat(Quat(*(float(c) for c in q)))
        body.node.setLinearVelocity(Vec3(0, 0, 0))
        body.node.setAngularVelocity(Vec3(0, 0, 0))

    def _support_under(self, obj_id: int, pos: np.ndarray) -> int | None:
        """The highest other resting object whose footprint is under pos."""
        body = self._bodies[obj_id]
        best, best_top = None, -np.inf
        for oid, ob in self._bodies.items():
            if oid == obj_id or oid in self._held:
                continue
            opos = np.array(ob.np.getPos(), dtype=float)
            reach = 0.9 * (ob.radius if ob.kind != "box" else max(ob.dims[0], ob.dims[2])) + 0.5 * body.radius
            if abs(pos[0] - opos[0]) > reach or abs(pos[2] - opos[2]) > reach:
                continue
            top = opos[1] + ob.half_h
            if top <= pos[1] + 1e-3 and top > best_top:
                best, best_top = oid, top
        return best

    def stack_height(self) -> int:
        """Tallest column of resting blocks (1 = a block on the table)."""
        boxes = [
            (oid, b) for oid, b in self._bodies.items()
            if b.kind == "box" and oid not in self._held
            and float(np.linalg.norm(np.array(b.node.getLinearVelocity()))) < 0.05
        ]
        boxes.sort(key=lambda ob: ob[1].np.getY())
        height: dict[int, int] = {}
        for oid, b in boxes:
            p = np.array(b.np.getPos(), dtype=float)
            bottom = p[1] - b.half_h
            h = 1 if bottom < 0.01 else 0
            for uid, ub in boxes:
                if uid not in height:
                    continue
                up = np.array(ub.np.getPos(), dtype=float)
                if abs(up[1] + ub.half_h - bottom) < 0.012 and abs(up[0] - p[0]) < ub.dims[0] + b.dims[0] - 0.01 \
                        and abs(up[2] - p[2]) < ub.dims[2] + b.dims[2] - 0.01:
                    h = max(h, height[uid] + 1)
            if h:
                height[oid] = h
        return max(height.values(), default=0)

    # ---- simulation ---------------------------------------------------
    def _update_palm_rotations(self, dt: float) -> None:
        k = 1.0 - math.exp(-max(dt, 0.0) / max(config.ROTATION_SMOOTHING, 1e-6))
        for hand, target in self._palm_q_target.items():
            cur = self._palm_q.get(hand, target)
            new = _slerp(cur, target, k) if k < 1 else target
            if dt > 0:
                inst = _angle_axis(_qmul(new, _qconj(cur))) / dt
                old = self._palm_spin.get(hand, inst)
                self._palm_spin[hand] = 0.6 * old + 0.4 * inst
            self._palm_q[hand] = new

    def _held_half_height(self, body: _Body, q: np.ndarray) -> float:
        """Vertical half extent of a (possibly tilted) held object."""
        if body.kind == "sphere":
            return body.radius
        m = np.abs(_qmat(q))
        if body.kind == "box":
            return float(m[1] @ np.asarray(body.dims, dtype=float))
        r, hh = body.dims[0], body.dims[1] / 2  # cylinder (axis = local y)
        return float(m[1, 1] * hh + math.sqrt(max(0.0, 1 - m[1, 1] ** 2)) * r)

    def step(self, dt: float) -> None:
        self._update_palm_rotations(dt)
        for oid, h in self._held.items():
            palm = self._palm_pos.get(h.hand)
            if palm is None:
                continue
            h.elapsed += max(dt, 0.0)
            body = self._bodies[oid]
            q = h.quat()
            offset = h.offset()
            if h.hand_q is not None and h.hand in self._palm_q:
                if h.elapsed < ROTATION_SETTLE:
                    # The fist is still closing, which tilts the tracked palm
                    # ~10 deg (measured): re-anchor so that does not turn it.
                    h.hand_q = self._palm_q[h.hand].copy()
                turn = _qmul(self._palm_q[h.hand], _qconj(h.hand_q))  # how far the hand has turned
                q = _qmul(turn, h.obj_q)
                q = q / np.linalg.norm(q)
                offset = _qmat(turn) @ offset  # it swings round the palm too
            pos = palm + offset
            # Over the table a held object never sinks into or below it.
            r = body.radius
            floor = self._held_half_height(body, q) if q is not None else r
            if TABLE_X[0] - r <= pos[0] <= TABLE_X[1] + r and TABLE_Z[0] - r <= pos[2] <= TABLE_Z[1] + r:
                pos[1] = max(pos[1], floor)
            if q is not None:
                # A held block hovers on whatever is under it instead of
                # shoving down into a stack.
                # "Under" is judged from where the block was last frame, so a
                # fast downward move cannot skip past the top of a stack.
                hh = floor
                last_bottom = body.np.getY() - hh
                under = self._support_under(oid, np.array([pos[0], last_bottom + 0.01, pos[2]]))
                if under is not None:
                    ub = self._bodies[under]
                    top = ub.np.getY() + ub.half_h
                    pos[1] = max(pos[1], top + hh + HOVER_GAP)
                body.np.setQuat(Quat(*(float(c) for c in q)))
            body.np.setPos(*pos)
        self.world.doPhysics(dt, 8, PHYSICS_DT)
        self._update_ghosts(dt)
        for oid, body in self._bodies.items():
            if body.np.getY() < RESPAWN_Y:
                self._respawn(oid, body)

    def _update_ghosts(self, dt: float) -> None:
        for hand, (oid, t) in list(self._ghost.items()):
            t += max(dt, 0.0)
            body = self._bodies[oid]
            palm = self._palm_pos.get(hand)
            apart = palm is None or float(
                np.linalg.norm(np.array(body.np.getPos(), dtype=float) - palm)
            ) > body.radius + PALM_RADIUS
            if apart or t >= GHOST_MAX_SECONDS or oid in self._held:
                del self._ghost[hand]
                self._palm_restore(hand)
            else:
                self._ghost[hand] = (oid, t)

    def _respawn(self, oid: int, body: _Body) -> None:
        h = self._held.pop(oid, None)
        if h is not None:
            self._palm_restore(h.hand)
        body.node.setKinematic(False)
        body.np.setPos(*body.spawn)
        body.np.setQuat(Quat.identQuat())
        body.node.clearForces()
        body.node.setLinearVelocity(Vec3(0, 0, 0))
        body.node.setAngularVelocity(Vec3(0, 0, 0))
        body.node.setActive(True)

    def reset(self) -> None:
        hands = {h.hand for h in self._held.values()}
        self._held.clear()
        for hand in hands:
            self._palm_restore(hand)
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
    """Stacking set: 7 cubes along the front, 2 planks for bridges and 2
    balls (for throwing) along the back."""
    ids: list[int] = []
    for x in (-0.36, -0.24, -0.12, 0.0, 0.12, 0.24, 0.36):
        ids.append(world.add_box((0.04, 0.04, 0.04), (x, 0.04, -0.15)))
    for x in (-0.2, 0.2):
        ids.append(world.add_box((0.1, 0.02, 0.04), (x, 0.02, 0.15)))
    for x in (-0.45, 0.45):
        ids.append(world.add_sphere(0.04, (x, 0.04, 0.15)))
    return ids
