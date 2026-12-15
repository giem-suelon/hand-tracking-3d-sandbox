"""Ursina rendering of the sandbox: table, objects, hands, shadows and HUD.

Rendering only. The loop and wiring live in app.py. Scene coordinates are
y-up metres with the table top at y = 0, the same as the physics world, so
positions map across unchanged. Requires a running ``Ursina()`` app.
"""

from __future__ import annotations

import math

import numpy as np
from panda3d.core import LQuaternion, Texture as PandaTexture, Vec3
from ursina import (
    AmbientLight,
    Cylinder,
    DirectionalLight,
    Entity,
    Text,
    Texture as UrsinaTexture,
    camera,
    color,
    window,
)
from ursina.shaders import lit_with_shadows_shader, unlit_shader

from handsandbox.config import LOST_HOLD_SECONDS, TABLE_X, TABLE_Z
from handsandbox.physics import PhysicsWorld
from handsandbox.types import HandState
from handsandbox.ui import PAPER, Overlay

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
# Overview: across the table, looking down at the whole scene.
CAMERA_PITCH = 35.0  # degrees below horizontal
CAMERA_DISTANCE = 1.45  # metres from the table centre
# First person: eyes just behind the near table edge (z = TABLE_Z[0]).
FP_EYE = (0.0, 0.45, -0.75)
FP_PITCH = 22.0
FP_FOV = 90  # horizontal degrees (Ursina), ~58 vertical at 16:9
SHADOW_FADE_HEIGHT = 0.6  # at this height a shadow has shrunk to its minimum

HAND_COLORS = {"Left": color.rgb32(70, 150, 255), "Right": color.rgb32(255, 140, 60)}
OBJECT_COLORS = {
    "box": color.rgb32(220, 70, 70),
    "sphere": color.rgb32(80, 190, 110),
    "cylinder": color.rgb32(230, 200, 60),
}
# Stacking cubes get a colour each; non-cube boxes are wooden planks.
BLOCK_COLORS = [
    color.rgb32(230, 75, 70), color.rgb32(245, 150, 55), color.rgb32(240, 205, 60),
    color.rgb32(95, 190, 95), color.rgb32(70, 165, 225), color.rgb32(120, 105, 215),
    color.rgb32(215, 100, 180),
]
PLANK_COLOR = color.rgb32(190, 140, 90)
HIGHLIGHT_COLOR = color.white


def _render_scale(kind: str, dims: tuple) -> tuple[float, float, float]:
    """Entity scale for a PhysicsWorld.shape_info() result."""
    if kind == "box":
        hx, hy, hz = dims
        return 2 * hx, 2 * hy, 2 * hz
    if kind == "cylinder":
        r, height = dims
        return 2 * r, height, 2 * r
    d = 2 * dims[0]
    return d, d, d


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
        self._alpha = 1.0

    def set_alpha(self, a: float) -> None:
        a = round(float(a), 2)
        if a == self._alpha:
            return
        self._alpha = a
        for e in (*self.joints, *self.bones):
            e.alpha = a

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

        self.set_view(first_person=True)
        cx = (TABLE_X[0] + TABLE_X[1]) / 2
        cz = (TABLE_Z[0] + TABLE_Z[1]) / 2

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
        cubes = 0
        for info in world.objects():
            kind, dims = world.shape_info(info.id)
            tint = OBJECT_COLORS[kind]
            if kind == "box":
                if max(dims) - min(dims) < 1e-6:
                    tint = BLOCK_COLORS[cubes % len(BLOCK_COLORS)]
                    cubes += 1
                else:
                    tint = PLANK_COLOR
            scale = _render_scale(kind, dims)
            model = "cube" if kind == "box" else "sphere"
            if kind == "cylinder":
                model = Cylinder(resolution=20, radius=0.5, start=-0.5, height=1)
            e = Entity(model=model, scale=scale, color=tint, shader=lit_with_shadows_shader)
            self._objects[info.id] = e
            self._base_colors[info.id] = tint
        self._highlight: set[int] = set()

        self._hands = {name: _HandView(tint) for name, tint in HAND_COLORS.items()}

        # Shadow discs: flat translucent circles just above the table top.
        self._shadow_pool: list[Entity] = []

        self.overlay = Overlay()

        # Camera preview (bottom-right corner): a quad whose texture is
        # refreshed from the latest camera frame. Hidden until a frame arrives.
        self._preview_tex: PandaTexture | None = None
        self.preview = Entity(parent=camera.ui, model="quad", enabled=False, z=-0.02)
        self.preview_frame = Entity(parent=camera.ui, model="quad", color=PAPER, enabled=False, z=-0.01)
        self.preview_label = Text(parent=camera.ui, text="CAMERA  ·  V", color=PAPER, scale=0.7,
                                  origin=(0.5, -0.5), enabled=False)
        self.sync_objects(world)

    # ---- camera --------------------------------------------------------
    def set_view(self, first_person: bool) -> None:
        """First person: eye level at your edge of the table. Otherwise the
        overview: above and in front of the table (z < 0 is nearest the
        viewer), pitched CAMERA_PITCH degrees down towards the table centre."""
        camera.clip_plane_near = 0.02
        if first_person:
            camera.position = FP_EYE
            camera.rotation = (FP_PITCH, 0, 0)
            camera.fov = FP_FOV
            return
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
                # Held over a tracking dropout: fade from 70% towards 25%.
                k = min(hand.lost_for / LOST_HOLD_SECONDS, 1.0) if hand.lost_for > 0 else None
                view.set_alpha(1.0 if k is None else 0.7 - 0.45 * k)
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
    def show_message(self, text: str | None, warn: bool = False) -> None:
        self.overlay.toast(text, warn=warn)

    def show_calibration(self, card) -> None:
        self.overlay.calibration(card)

    def toggle_stats(self) -> None:
        self.overlay.toggle_stats()

    def set_stats_visible(self, on: bool) -> None:
        self.overlay.set_stats_visible(on)

    def show_menu(self, menu, state: dict, on_change) -> None:
        self.overlay.menu.show(menu, state, on_change)

    def show_hints(self) -> None:
        self.overlay.show_hints()

    def update_ui(self, dt: float) -> None:
        self.overlay.update(dt)

    def set_hud(self, fps: float, detection_fps: float, predictor: str, latency_ms: float = 0.0,
                stack: int = 0, best_stack: int = 0) -> None:
        self.overlay.set_stack(stack, best_stack)
        self.overlay.set_stats(fps, detection_fps, latency_ms, predictor)

    PREVIEW_HEIGHT = 0.34  # fraction of the window height

    def set_preview(self, image: np.ndarray | None) -> None:
        """Show a BGR uint8 image in the bottom-right corner, or hide it (None)."""
        if image is None:
            self.preview.enabled = self.preview_frame.enabled = self.preview_label.enabled = False
            return
        h, w = image.shape[:2]
        tex = self._preview_tex
        if tex is None or tex.getXSize() != w or tex.getYSize() != h \
                or getattr(self, "_preview_aspect", None) != window.aspect_ratio:
            self._preview_aspect = window.aspect_ratio
            tex = PandaTexture("camera-preview")
            tex.setup2dTexture(w, h, PandaTexture.T_unsigned_byte, PandaTexture.F_rgb)
            self._preview_tex = tex
            self.preview.texture = UrsinaTexture(tex)
            ph = self.PREVIEW_HEIGHT
            pw = ph * w / h
            self.preview.scale = (pw, ph)
            self.preview.position = (
                window.aspect_ratio / 2 - pw / 2 - 0.02,
                -0.5 + ph / 2 + 0.02,
                -0.02,
            )
            b = 0.006  # paper frame, like a printed photo
            self.preview_frame.scale = (pw + 2 * b, ph + 2 * b)
            self.preview_frame.position = (self.preview.x, self.preview.y, -0.01)
            self.preview_label.position = (self.preview.x + pw / 2, self.preview.y + ph / 2 + b + 0.006)
        # Panda3D wants BGR rows bottom-up; OpenCV gives BGR rows top-down.
        tex.setRamImage(np.ascontiguousarray(image[::-1]).tobytes())
        self.preview.enabled = self.preview_frame.enabled = self.preview_label.enabled = True
