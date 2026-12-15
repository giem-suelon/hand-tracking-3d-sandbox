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
    # the third consecutive open frame releases
    ev = c.update({"Right": hand(gesture="open")}, objs)
    assert len(ev) == 1 and isinstance(ev[0], Release)


def test_release_carries_hand_velocity(monkeypatch):
    import handsandbox.interaction as inter

    monkeypatch.setattr(inter.config, "THROW_GAIN", 2.0)
    c = GrabController(hold_frames=3)
    objs = [obj(1)]
    run(c, {"Right": hand()}, objs, 3)
    h = hand(gesture="open", vel=(1.0, 2.0, 0.5))
    ev = run(c, {"Right": h}, objs, 3)
    assert len(ev) == 1 and isinstance(ev[0], Release)
    assert ev[0].obj_id == 1
    np.testing.assert_allclose(ev[0].velocity, [2.0, 4.0, 1.0])


def test_two_hands_grab_independently():
    c = GrabController(hold_frames=3)
    objs = [obj(1, x=-0.3), obj(2, x=0.3)]
    hands = {"Left": hand("Left", (-0.3, 0, 0)), "Right": hand("Right", (0.3, 0, 0))}
    ev = run(c, hands, objs, 3)
    got = {(e.hand, e.obj_id) for e in ev if isinstance(e, Grab)}
    assert got == {("Left", 1), ("Right", 2)}


def test_hand_lost_releases_without_throw():
    from handsandbox.config import LOST_GRACE_FRAMES

    assert LOST_GRACE_FRAMES == 3
    c = GrabController(hold_frames=3)
    objs = [obj(1)]
    run(c, {"Right": hand(vel=(5, 5, 5))}, objs, 3)
    # gone for 1-2 updates: still holding
    assert c.update({}, objs) == []
    assert c.update({}, objs) == []
    ev = c.update({}, objs)  # third consecutive missing update releases
    assert len(ev) == 1 and isinstance(ev[0], Release)
    assert ev[0].hand == "Right" and ev[0].obj_id == 1
    np.testing.assert_allclose(ev[0].velocity, 0.0)
    assert c.update({}, objs) == []


def test_hand_back_within_grace_keeps_object():
    c = GrabController(hold_frames=3)
    objs = [obj(1)]
    run(c, {"Right": hand()}, objs, 3)
    assert c.update({}, objs) == []
    assert c.update({}, objs) == []
    assert c.update({"Right": hand()}, objs) == []  # back: still holding
    assert c.update({}, objs) == []
    assert c.update({}, objs) == []  # grace restarted
    assert c.holding() == {"Right": 1}


def test_release_all_drops_without_throw():
    c = GrabController(hold_frames=3)
    objs = [obj(1)]
    run(c, {"Right": hand(vel=(4, 4, 4))}, objs, 3)
    ev = c.release_all()
    assert len(ev) == 1 and isinstance(ev[0], Release) and ev[0].obj_id == 1
    np.testing.assert_allclose(ev[0].velocity, 0.0)
    assert c.holding() == {} and c.release_all() == []


def test_throw_uses_peak_velocity_of_the_opening_run():
    c = GrabController(hold_frames=3)
    objs = [obj(1)]
    run(c, {"Right": hand(vel=(0.5, 0, 0))}, objs, 3)
    # hand opens while moving fast, then decelerates before release is confirmed
    assert c.update({"Right": hand(gesture="open", vel=(3.0, 1.0, 0))}, objs) == []
    assert c.update({"Right": hand(gesture="open", vel=(1.5, 0.5, 0))}, objs) == []
    ev = c.update({"Right": hand(gesture="open", vel=(0.3, 0.1, 0))}, objs)
    assert len(ev) == 1 and isinstance(ev[0], Release)
    np.testing.assert_allclose(ev[0].velocity, [3.0, 1.0, 0.0])


def test_peak_velocity_resets_when_grab_resumes():
    c = GrabController(hold_frames=3)
    objs = [obj(1)]
    run(c, {"Right": hand()}, objs, 3)
    c.update({"Right": hand(gesture="open", vel=(9.0, 0, 0))}, objs)
    c.update({"Right": hand(vel=(0, 0, 0))}, objs)  # grab resumes
    run(c, {"Right": hand(gesture="open", vel=(1.0, 0, 0))}, objs, 2)
    ev = c.update({"Right": hand(gesture="open", vel=(1.0, 0, 0))}, objs)
    assert len(ev) == 1
    np.testing.assert_allclose(ev[0].velocity, [1.0, 0.0, 0.0])


def test_flipped_label_keeps_held_object():
    from handsandbox.depth import Calibration
    from handsandbox.hand_state import HandStateBuilder
    from tests.test_hand_state import make_frame

    b = HandStateBuilder(Calibration(300.0, 100.0))
    c = GrabController(hold_frames=3)
    events = []
    for i in range(8):
        hands = b.update([make_frame(0.5, 0.5, t=i / 30, hand="Right")])
        for h in hands.values():
            h.gesture = "grab"
        objs = [obj(1, *hands["Right"].palm_pos)]
        events += c.update(hands, objs)
    assert [type(e) for e in events] == [Grab]
    hands = b.update([make_frame(0.5, 0.5, t=8 / 30, hand="Left")])  # label flips
    for h in hands.values():
        h.gesture = "grab"
    assert set(hands) == {"Right"}
    assert c.update(hands, objs) == []
    assert c.holding() == {"Right": 1}


def test_point_does_not_grab():
    c = GrabController(hold_frames=3)
    ev = run(c, {"Right": hand(gesture="point")}, [obj(1)], 6)
    assert ev == []


def test_highlighted_shows_free_hand_target():
    c = GrabController(hold_frames=3)
    c.update({"Right": hand(gesture="open")}, [obj(1)])
    assert c.highlighted() == {"Right": 1}


def test_held_object_disappears_releases():
    c = GrabController(hold_frames=3)
    run(c, {"Right": hand(vel=(3, 3, 3))}, [obj(1)], 3)
    ev = c.update({"Right": hand(vel=(3, 3, 3))}, [])
    assert len(ev) == 1 and isinstance(ev[0], Release) and ev[0].obj_id == 1
    np.testing.assert_allclose(ev[0].velocity, 0.0)


def test_two_hands_contend_for_one_object():
    c = GrabController(hold_frames=3)
    hands = {"Left": hand("Left"), "Right": hand("Right")}
    ev = run(c, hands, [obj(1)], 3)
    grabs = [e for e in ev if isinstance(e, Grab)]
    assert len(grabs) == 1 and grabs[0].obj_id == 1
    later = c.update(hands, [obj(1)])
    assert not any(isinstance(e, Grab) for e in later)


def test_hand_lost_mid_grab_count_starts_clean():
    c = GrabController(hold_frames=3)
    objs = [obj(1)]
    h = {"Right": hand()}
    c.update(h, objs)
    c.update(h, objs)
    c.update({}, objs)
    assert c.update(h, objs) == []
    assert c.update(h, objs) == []
    ev = c.update(h, objs)
    assert len(ev) == 1 and isinstance(ev[0], Grab)
