import numpy as np

from handsandbox.interaction import (
    Grab,
    GrabController,
    ObjectInfo,
    Release,
    select_target,
)
from handsandbox.types import HandState


def obj(i, x=0.0, y=0.0, z=0.0, r=0.02):
    return ObjectInfo(id=i, pos=np.array([x, y, z], dtype=float), radius=r)


def hand(name="Right", pos=(0, 0, 0), gesture="grab", vel=(0, 0, 0)):
    return HandState(
        handedness=name,
        palm_pos=np.array(pos, dtype=float),
        joints=np.zeros((21, 3)),
        velocity=np.array(vel, dtype=float),
        world_landmarks=np.zeros((21, 3)),
        gesture=gesture,
    )


def run(ctrl, hands, objs, n):
    events = []
    for _ in range(n):
        events = ctrl.update(hands, objs)
    return events


def test_select_target_prefers_nearest():
    objs = [obj(1, x=0.05), obj(2, x=0.02)]
    assert select_target(np.zeros(3), objs, set()) == 2
    assert select_target(np.zeros(3), objs, {2}) == 1


def test_select_target_forgiving_in_z():
    p = np.zeros(3)
    assert select_target(p, [obj(1, z=0.12)], set()) == 1
    assert select_target(p, [obj(1, x=0.12)], set()) is None


def test_grab_needs_hold_frames():
    c = GrabController(hold_frames=3)
    hands, objs = {"Right": hand()}, [obj(1)]
    assert c.update(hands, objs) == []
    assert c.update(hands, objs) == []
    ev = c.update(hands, objs)
    assert len(ev) == 1 and isinstance(ev[0], Grab)
    assert ev[0].hand == "Right" and ev[0].obj_id == 1


def test_single_noisy_frame_does_not_release():
    c = GrabController(hold_frames=3)
    objs = [obj(1)]
    run(c, {"Right": hand()}, objs, 3)
    assert c.update({"Right": hand(gesture="open")}, objs) == []
    assert c.update({"Right": hand()}, objs) == []
    # counter reset: two more open frames still not enough
    assert c.update({"Right": hand(gesture="open")}, objs) == []
    assert c.update({"Right": hand(gesture="open")}, objs) == []


def test_release_carries_hand_velocity():
    c = GrabController(hold_frames=3)
    objs = [obj(1)]
    run(c, {"Right": hand()}, objs, 3)
    h = hand(gesture="open", vel=(1.0, 2.0, 0.5))
    ev = run(c, {"Right": h}, objs, 3)
    assert len(ev) == 1 and isinstance(ev[0], Release)
    assert ev[0].obj_id == 1
    np.testing.assert_allclose(ev[0].velocity, [1.0, 2.0, 0.5])


def test_two_hands_grab_independently():
    c = GrabController(hold_frames=3)
    objs = [obj(1, x=-0.3), obj(2, x=0.3)]
    hands = {"Left": hand("Left", (-0.3, 0, 0)), "Right": hand("Right", (0.3, 0, 0))}
    ev = run(c, hands, objs, 3)
    got = {(e.hand, e.obj_id) for e in ev if isinstance(e, Grab)}
    assert got == {("Left", 1), ("Right", 2)}


def test_hand_lost_releases_without_throw():
    c = GrabController(hold_frames=3)
    objs = [obj(1)]
    run(c, {"Right": hand(vel=(5, 5, 5))}, objs, 3)
    ev = c.update({}, objs)
    assert len(ev) == 1 and isinstance(ev[0], Release)
    assert ev[0].hand == "Right" and ev[0].obj_id == 1
    np.testing.assert_allclose(ev[0].velocity, 0.0)


def test_point_does_not_grab():
    c = GrabController(hold_frames=3)
    ev = run(c, {"Right": hand(gesture="point")}, [obj(1)], 6)
    assert ev == []


def test_highlighted_shows_free_hand_target():
    c = GrabController(hold_frames=3)
    c.update({"Right": hand(gesture="open")}, [obj(1)])
    assert c.highlighted() == {"Right": 1}
