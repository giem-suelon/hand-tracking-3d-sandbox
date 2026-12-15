"""Ursina rendering of the sandbox: table, objects, hands, shadows and HUD.

Rendering only. The loop and wiring live in app.py. Scene coordinates are
y-up metres with the table top at y = 0, the same as the physics world, so
positions map across unchanged. Requires a running ``Ursina()`` app.
"""

from __future__ import annotations

import math

import numpy as np
from panda3d.bullet import BulletBoxShape, BulletCylinderShape, BulletSphereShape
from panda3d.core import LQuaternion, Vec3
from ursina import (
    AmbientLight,
    Cylinder,
    DirectionalLight,
    Entity,
    Text,
    camera,
    color,
    window,
)
from ursina.shaders import lit_with_shadows_shader, unlit_shader

from handsandbox.config import TABLE_X, TABLE_Z
from handsandbox.physics import PhysicsWorld
from handsandbox.types import HandState

# MediaPipe hand skeleton (21 landmarks).
BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)  # fmt: skip

JOINT_RADIUS = 0.009
BONE_RADIUS = 0.005
CAMERA_PITCH = 35.0  # degrees below horizontal
CAMERA_DISTANCE = 1.45  # metres from the table centre
SHADOW_FADE_HEIGHT = 0.6  # at this height a shadow has shrunk to its minimum

HAND_COLORS = {"Left": color.rgb32(70, 150, 255), "Right": color.rgb32(255, 140, 60)}
OBJECT_COLORS = {
    "box": color.rgb32(220, 70, 70),
    "sphere": color.rgb32(80, 190, 110),
    "cylinder": color.rgb32(230, 200, 60),
}
HIGHLIGHT_COLOR = color.white


def _describe_body(world: PhysicsWorld, oid: int) -> tuple[str, tuple[float, float, float]]:
    """Kind and render scale of a physics body, read from its Bullet shape.

    PhysicsWorld has no public shape query, so this reads its body table.
    """
    shape = world._bodies[oid].node.getShape(0)  # noqa: SLF001 (read-only)
    if isinstance(shape, BulletBoxShape):
        h = shape.getHalfExtentsWithoutMargin()
        return "box", (2 * h.x, 2 * h.y, 2 * h.z)
    if isinstance(shape, BulletSphereShape):
        d = 2 * shape.getRadius()
        return "sphere", (d, d, d)
    if isinstance(shape, BulletCylinderShape):
        h = shape.getHalfExtentsWithoutMargin()  # y = half height (YUp)
        d = 2 * shape.getRadius()
        return "cylinder", (d, 2 * h.y, d)
    r = 2 * world._bodies[oid].radius  # noqa: SLF001
    return "sphere", (r, r, r)


class _HandView:
    """21 joint spheres and the bone cylinders between them for one hand."""

    def __init__(self, tint) -> None:
        self.root = Entity()
        self.joints = [
            Entity(
                parent=self.root,
                model="sphere",
                color=tint,
                scale=2 * JOINT_RADIUS,
                shader=lit_with_shadows_shader,
            )
            for _ in range(21)
        ]
        self.bones = [
            Entity(
                parent=self.root,
                model=Cylinder(resolution=8, radius=0.5, height=1, direction=(0, 0, 1)),
                color=tint.tint(-0.15),
                shader=lit_with_shadows_shader,
            )
            for _ in BONES
        ]
        self.root.enabled = False

    def show(self, joints: np.ndarray) -> None:
        self.root.enabled = True
        for e, p in zip(self.joints, joints):
            e.setPos(float(p[0]), float(p[1]), float(p[2]))
        for e, (a, b) in zip(self.bones, BONES):
            pa, pb = joints[a], joints[b]
            d = pb - pa
            length = float(np.linalg.norm(d))
            if length < 1e-6:
                e.enabled = False
                continue
            e.enabled = True
            e.setPos(float(pa[0]), float(pa[1]), float(pa[2]))
            up = Vec3(1, 0, 0) if abs(d[1]) > 0.95 * length else Vec3(0, 1, 0)
            e.lookAt(Vec3(float(pb[0]), float(pb[1]), float(pb[2])), up)
            e.setScale(2 * BONE_RADIUS, 2 * BONE_RADIUS, length)

    def hide(self) -> None:
        self.root.enabled = False


class SceneView:
    def __init__(self, world: PhysicsWorld) -> None:
        window.color = color.rgb32(28, 30, 36)
        if getattr(window, "editor_ui", None) is not None:
            window.editor_ui.enabled = False

        # Camera above and in front of the table (z < 0 is nearest the viewer),
        # pitched CAMERA_PITCH degrees down towards the table centre.
        cx = (TABLE_X[0] + TABLE_X[1]) / 2
        cz = (TABLE_Z[0] + TABLE_Z[1]) / 2
        pitch = math.radians(CAMERA_PITCH)
        camera.position = (
            cx,
            0.1 + CAMERA_DISTANCE * math.sin(pitch),
            cz - CAMERA_DISTANCE * math.cos(pitch),
        )
        camera.rotation = (CAMERA_PITCH, 0, 0)
        camera.fov = 50
        camera.clip_plane_near = 0.02

        # Lighting: soft ambient plus one key light from above-front-left.
        # Contact shadows are the hand-drawn discs below, so no shadow maps.
        self.sun = DirectionalLight(shadows=False)
        self.sun.look_at(Vec3(0.4, -1.0, 0.6))
        self.ambient = AmbientLight(color=color.rgba(0.55, 0.55, 0.6, 1))

        # Table: top face at y = 0, same footprint as the physics table.
        tw = TABLE_X[1] - TABLE_X[0]
        td = TABLE_Z[1] - TABLE_Z[0]
        self.table = Entity(
            model="cube",
            color=color.rgb32(120, 90, 65),
            scale=(tw, 0.1, td),
            position=(cx, -0.05, cz),
            shader=lit_with_shadows_shader,
        )
        self.floor = Entity(
            model="plane",
            color=color.rgb32(45, 48, 56),
            scale=6,
            position=(0, -0.75, 0),
            shader=lit_with_shadows_shader,
        )

        self._objects: dict[int, Entity] = {}
        self._base_colors: dict[int, object] = {}
        for info in world.objects():
            kind, scale = _describe_body(world, info.id)
            model = "cube" if kind == "box" else "sphere"
            if kind == "cylinder":
                model = Cylinder(resolution=20, radius=0.5, start=-0.5, height=1)
            e = Entity(model=model, scale=scale, color=OBJECT_COLORS[kind], shader=lit_with_shadows_shader)
            self._objects[info.id] = e
            self._base_colors[info.id] = OBJECT_COLORS[kind]
        self._highlight: set[int] = set()

        self._hands = {name: _HandView(tint) for name, tint in HAND_COLORS.items()}

        # Shadow discs: flat translucent circles just above the table top.
        self._shadow_pool: list[Entity] = []

        # HUD (top-left corner) and a centred message line.
        self.hud = Text(
            text="",
            position=window.top_left + (0.02, -0.02),
            origin=(-0.5, 0.5),
            scale=0.9,
        )
        self.message = Text(
            text="",
            position=(0, 0.3),
            origin=(0, 0),
            scale=1.3,
        )
        self.message.enabled = False
        self.sync_objects(world)

    # ---- objects -------------------------------------------------------
    def sync_objects(self, world: PhysicsWorld) -> None:
        for oid, e in self._objects.items():
            pos, q = world.pose(oid)  # q is (w, x, y, z)
            e.setPos(float(pos[0]), float(pos[1]), float(pos[2]))
            e.setQuat(LQuaternion(float(q[0]), float(q[1]), float(q[2]), float(q[3])))

    def set_highlight(self, obj_ids) -> None:
        ids = {i for i in obj_ids if i is not None}
        if ids == self._highlight:
            return
        for oid, e in self._objects.items():
            base = self._base_colors[oid]
            e.color = base.tint(0.35) if oid in ids else base
        self._highlight = ids

    # ---- hands ---------------------------------------------------------
    def draw_hands(self, hands: dict[str, HandState]) -> None:
        for name, view in self._hands.items():
            hand = hands.get(name)
            if hand is None:
                view.hide()
            else:
                view.show(np.asarray(hand.joints, dtype=float))

    def draw_shadows(self, hands: dict[str, HandState], world: PhysicsWorld) -> None:
        """A dark disc on the table under each palm and object, shrinking and
        fading with height; nothing is drawn off the table or below its top."""
        casters: list[tuple[np.ndarray, float]] = [
            (np.asarray(h.palm_pos, dtype=float), 0.07) for h in hands.values()
        ]
        casters += [(o.pos, 2 * min(o.radius, 0.06)) for o in world.objects()]
        while len(self._shadow_pool) < len(casters):
            self._shadow_pool.append(
                Entity(
                    model="circle",
                    rotation_x=90,
                    color=color.rgba(0, 0, 0, 0.5),
                    shader=unlit_shader,
                    double_sided=True,
                )
            )
        for disc, (pos, size) in zip(self._shadow_pool, casters):
            x, y, z = (float(v) for v in pos)
            on_table = TABLE_X[0] <= x <= TABLE_X[1] and TABLE_Z[0] <= z <= TABLE_Z[1]
            if not on_table or y < -0.01:
                disc.enabled = False
                continue
            k = min(max(y, 0.0) / SHADOW_FADE_HEIGHT, 1.0)
            disc.enabled = True
            disc.position = (x, 0.002, z)
            disc.scale = size * (1.0 - 0.6 * k)
            disc.color = color.rgba(0, 0, 0, 0.55 * (1.0 - 0.75 * k))
        for disc in self._shadow_pool[len(casters):]:
            disc.enabled = False

    # ---- overlay -------------------------------------------------------
    @staticmethod
    def _set_text(t: Text, text: str) -> None:
        """Set text and refit its backdrop (Ursina does not resize it itself)."""
        if t.text == text:
            return
        t.text = text
        if text:
            t.create_background()
        else:
            t.background = False

    def show_message(self, text: str | None) -> None:
        self._set_text(self.message, text or "")
        self.message.enabled = bool(text)

    def set_hud(self, fps: float, detection_fps: float, predictor: str) -> None:
        self._set_text(
            self.hud,
            f"FPS {fps:5.1f}\nDetection {detection_fps:5.1f}\nGestures: {predictor}\n"
            "R reset  C calibrate  Esc quit",
        )
