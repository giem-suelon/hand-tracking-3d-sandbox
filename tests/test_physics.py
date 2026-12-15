import numpy as np

from handsandbox.physics import GRIP_OFFSET_FRACTION, PhysicsWorld, default_scene


def run(world, seconds, dt=1 / 60):
    for _ in range(int(seconds / dt)):
        world.step(dt)


def test_object_falls_and_rests_on_table():
    w = PhysicsWorld()
    oid = w.add_sphere(0.05, (0, 0.3, 0))
    run(w, 2.0)
    pos, _ = w.pose(oid)
    assert abs(pos[1] - 0.05) < 0.01


def test_held_object_follows_palm():
    w = PhysicsWorld()
    oid = w.add_box((0.05, 0.05, 0.05), (0, 0.05, 0))
    run(w, 0.5)
    r = w.objects()[0].radius
    w.set_palm("Right", np.array([0.0, 0.3, 0.0]))
    w.hold("Right", oid)
    for i in range(30):
        w.set_palm("Right", np.array([0.01 * i, 0.3, 0.0]))
        w.step(1 / 60)
    p0 = np.array([0.01 * 29, 0.3, 0.0])
    pos, _ = w.pose(oid)
    # held at the palm: the grab-time offset (~0.25 below) has eased to the grip offset
    np.testing.assert_allclose(pos - p0, [0.0, -GRIP_OFFSET_FRACTION * r, 0.0], atol=1e-6)


def test_hold_snaps_to_grip_offset_within_150ms():
    w = PhysicsWorld()
    oid = w.add_sphere(0.04, (0.1, 0.04, 0.05))
    run(w, 0.3)
    palm = np.array([0.0, 0.3, 0.0])
    w.set_palm("Right", palm)
    w.hold("Right", oid)
    grip = np.array([0.0, -GRIP_OFFSET_FRACTION * 0.04, 0.0])
    start = np.linalg.norm(w.pose(oid)[0] - palm - grip)
    assert start > 0.2
    dists = []
    for _ in range(9):  # 0.15 s at 60 Hz
        w.step(1 / 60)
        dists.append(np.linalg.norm(w.pose(oid)[0] - palm - grip))
    assert all(b <= a + 1e-9 for a, b in zip(dists, dists[1:]))  # shrinks monotonically
    assert dists[0] < start
    assert dists[-1] < 1e-6


def test_held_object_never_sinks_into_table():
    w = PhysicsWorld()
    oid = w.add_sphere(0.04, (0.0, 0.3, 0.0))
    w.set_palm("Right", np.array([0.0, 0.35, 0.0]))
    w.hold("Right", oid)  # grabbed from above: object below the palm
    lowest = np.inf
    for i in range(40):
        y = max(0.35 - 0.02 * i, 0.02)  # lower the palm down to HAND_Y min
        w.set_palm("Right", np.array([0.0, y, 0.0]))
        w.step(1 / 60)
        lowest = min(lowest, w.pose(oid)[0][1])
    assert lowest >= 0.04 - 1e-9


def test_release_sets_velocity():
    w = PhysicsWorld()
    oid = w.add_sphere(0.05, (0, 0.5, 0))
    w.set_palm("Left", np.array([0.0, 0.5, 0.0]))
    w.hold("Left", oid)
    w.step(1 / 60)
    w.release(oid, np.array([1.0, 0.0, 0.0]))
    p0, _ = w.pose(oid)
    w.step(1 / 60)
    p1, _ = w.pose(oid)
    w.step(1 / 60)
    p2, _ = w.pose(oid)
    assert p1[0] - p0[0] > 0.005
    # moves at the release velocity (1 m/s): the palm it overlapped does not
    # shove it (the releasing palm stays out of the world until they separate)
    assert abs((p2[0] - p1[0]) - 1.0 / 60) < 0.002
    # gravity resumes: vertical velocity decreases
    assert (p2[1] - p1[1]) < (p1[1] - p0[1])


def test_fallen_object_respawns():
    w = PhysicsWorld()
    oid = w.add_sphere(0.05, (2.0, 0.3, 0))  # off the table edge
    prev = w.pose(oid)[0][1]
    respawned = None
    for _ in range(300):
        w.step(1 / 60)
        pos, _ = w.pose(oid)
        if pos[1] > prev + 0.5:
            respawned = pos
            break
        prev = pos[1]
    assert respawned is not None
    assert np.allclose(respawned, (2.0, 0.3, 0.0), atol=0.05)


def test_reset_restores_spawn():
    w = PhysicsWorld()
    oid = w.add_box((0.05, 0.05, 0.05), (0.1, 0.05, 0.0))
    w.set_palm("Right", np.array([0.1, 0.2, 0.0]))
    w.hold("Right", oid)
    w.set_palm("Right", np.array([0.3, 0.4, 0.0]))
    run(w, 0.3)
    w.reset()
    pos, quat = w.pose(oid)
    assert np.allclose(pos, (0.1, 0.05, 0.0), atol=1e-4)
    assert np.allclose(quat, (1, 0, 0, 0), atol=1e-4)
    # not held anymore: it falls/rests, doesn't follow the palm
    w.set_palm("Right", np.array([0.5, 0.5, 0.0]))
    run(w, 0.3)
    pos, _ = w.pose(oid)
    assert abs(pos[0] - 0.1) < 0.02


def test_palm_pushes_object():
    w = PhysicsWorld()
    oid = w.add_box((0.05, 0.05, 0.05), (0.0, 0.05, 0.0))
    run(w, 0.5)
    start, _ = w.pose(oid)
    for i in range(30):
        w.set_palm("Right", np.array([-0.2 + 0.01 * i, 0.05, 0.0]))
        w.step(1 / 60)
    end, _ = w.pose(oid)
    assert end[0] - start[0] > 0.02
    assert w._bodies[oid].node.getLinearVelocity().x > 0


def test_default_scene_and_objects():
    w = PhysicsWorld()
    ids = default_scene(w)
    assert len(ids) == 11
    infos = w.objects()
    assert len(infos) == 11
    assert all(i.radius > 0 for i in infos)
    w.remove_palm("Left")  # no-op when absent


def test_remove_palm_while_holding_drops_object():
    w = PhysicsWorld()
    oid = w.add_box((0.05, 0.05, 0.05), (0, 0.3, 0))
    w.set_palm("Right", np.array([0.0, 0.3, 0.0]))
    assert w.hold("Right", oid)
    w.step(1 / 60)
    w.remove_palm("Right")
    run(w, 2.0)
    pos, _ = w.pose(oid)
    assert abs(pos[1] - 0.05) < 0.02


def test_held_object_respawn_is_released():
    w = PhysicsWorld()
    oid = w.add_sphere(0.05, (0, 0.3, 0))
    w.set_palm("Right", np.array([0.0, 0.3, 0.0]))
    w.hold("Right", oid)
    # off the table (the held-object floor clamp only applies over the table)
    w.set_palm("Right", np.array([1.0, -2.0, 0.0]))
    w.step(1 / 60)  # follows palm below -1, then respawns
    w.step(1 / 60)
    assert oid not in w._held
    pos, _ = w.pose(oid)
    assert pos[1] > -1.0
    run(w, 2.0)
    assert abs(w.pose(oid)[0][1] - 0.05) < 0.02


def test_hold_returns_false_without_palm_or_object():
    w = PhysicsWorld()
    oid = w.add_sphere(0.05, (0, 0.3, 0))
    assert w.hold("Left", oid) is False
    w.set_palm("Left", np.zeros(3))
    assert w.hold("Left", 99) is False


def test_shape_info_reports_kind_and_size():
    w = PhysicsWorld()
    b = w.add_box((0.04, 0.05, 0.06), (0, 0.1, 0))
    s = w.add_sphere(0.03, (0.2, 0.1, 0))
    c = w.add_cylinder(0.035, 0.1, (-0.2, 0.1, 0))
    assert w.shape_info(b) == ("box", (0.04, 0.05, 0.06))
    assert w.shape_info(s) == ("sphere", (0.03,))
    assert w.shape_info(c) == ("cylinder", (0.035, 0.1))


def test_shape_info_covers_default_scene():
    w = PhysicsWorld()
    kinds = [w.shape_info(i)[0] for i in default_scene(w)]
    assert kinds == ["box"] * 9 + ["sphere"] * 2


def test_releasing_palm_collides_again_once_separated():
    w = PhysicsWorld()
    oid = w.add_sphere(0.04, (0.0, 0.3, 0.0))
    w.set_palm("Right", np.array([0.0, 0.3, 0.0]))
    w.hold("Right", oid)
    run(w, 0.2)
    w.release(oid, np.array([3.0, 0.0, 0.0]))
    assert "Right" in w._ghost
    run(w, 0.3)
    assert w._ghost == {}
    w.remove_palm("Right")  # must not fail on a palm that is back in the world


# ---- stacking ---------------------------------------------------------------
def _carry(w, oid, path, hand="Right", dt=1 / 60):
    for p in path:
        w.set_palm(hand, np.asarray(p, dtype=float))
        w.step(dt)


def _upright(q, tol=0.02):
    from handsandbox.physics import _qmat

    return abs(_qmat(q)[1, 1]) > 1 - tol  # local y still points up


def _stack_three():
    w = PhysicsWorld()
    a = w.add_box((0.04, 0.04, 0.04), (0.0, 0.04, 0.0))
    b = w.add_box((0.04, 0.04, 0.04), (0.2, 0.04, 0.0))
    c = w.add_box((0.04, 0.04, 0.04), (-0.2, 0.04, 0.0))
    run(w, 0.5)
    for oid, x in ((b, 0.2), (c, -0.2)):
        w.set_palm("Right", np.array([x, 0.1, 0.0]))
        w.step(1 / 60)
        assert w.hold("Right", oid)
        # lift, carry over the stack (slightly off-centre), lower onto it
        path = [np.array([x, 0.1 + 0.01 * i, 0.0]) for i in range(20)]
        path += [np.array([x + (0.012 - x) * k, 0.3, 0.01]) for k in np.linspace(0, 1, 30)]
        path += [np.array([0.012, 0.3 - 0.01 * i, 0.01]) for i in range(30)]  # pushes down into the stack
        _carry(w, oid, path)
        w.release(oid, np.array([0.1, 0.0, 0.0]))  # slow: a placement
        w.remove_palm("Right")
        run(w, 1.0)
    return w, (a, b, c)


def test_three_blocks_stack_and_stay():
    w, (a, b, c) = _stack_three()
    run(w, 3.0)
    ys = sorted(w.pose(o)[0][1] for o in (a, b, c))
    assert np.allclose(ys, [0.04, 0.12, 0.20], atol=0.006)
    xs = [w.pose(o)[0][0] for o in (a, b, c)]
    assert max(xs) - min(xs) < 0.002  # stack assist centred them
    assert all(_upright(w.pose(o)[1]) for o in (a, b, c))
    assert w.stack_height() == 3


def test_held_block_hovers_instead_of_pushing_the_stack_down():
    w = PhysicsWorld()
    base = w.add_box((0.04, 0.04, 0.04), (0.0, 0.04, 0.0))
    held = w.add_box((0.04, 0.04, 0.04), (0.0, 0.3, 0.0))
    run(w, 0.5)
    w.set_palm("Right", np.array([0.0, 0.33, 0.0]))
    w.hold("Right", held)
    _carry(w, held, [np.array([0.0, 0.33 - 0.01 * i, 0.0]) for i in range(40)])
    assert w.pose(held)[0][1] >= 0.12 + 0.002  # resting height on the base, not inside it
    assert abs(w.pose(base)[0][1] - 0.04) < 0.003  # base not shoved


def test_held_block_squares_up_level():
    w = PhysicsWorld()
    oid = w.add_box((0.04, 0.04, 0.04), (0.0, 0.2, 0.0))
    from panda3d.core import Quat

    w._bodies[oid].np.setQuat(Quat(0.92, 0.3, 0.2, 0.1))  # knocked over and tilted
    w.set_palm("Right", np.array([0.0, 0.24, 0.0]))
    w.hold("Right", oid)
    _carry(w, oid, [np.array([0.0, 0.24, 0.0])] * 12)  # 0.2 s
    assert _upright(w.pose(oid)[1], tol=1e-6)


def test_fast_release_still_throws_a_block():
    w = PhysicsWorld()
    oid = w.add_box((0.04, 0.04, 0.04), (0.0, 0.2, 0.0))
    w.set_palm("Right", np.array([0.0, 0.24, 0.0]))
    w.hold("Right", oid)
    w.step(1 / 60)
    w.release(oid, np.array([2.0, 0.0, 0.0]))
    w.step(1 / 60)
    assert w._bodies[oid].node.getLinearVelocity()[0] > 1.5


def test_slow_release_far_from_centre_is_not_snapped():
    w = PhysicsWorld()
    base = w.add_box((0.04, 0.04, 0.04), (0.0, 0.04, 0.0))
    oid = w.add_box((0.04, 0.04, 0.04), (0.06, 0.3, 0.0))
    run(w, 0.3)
    w.set_palm("Right", np.array([0.06, 0.33, 0.0]))
    w.hold("Right", oid)
    _carry(w, oid, [np.array([0.06, 0.33 - 0.01 * i, 0.0]) for i in range(30)])
    w.release(oid, np.zeros(3))
    assert abs(w.pose(oid)[0][0] - 0.06) < 0.005  # left where it was put (half on, half off)


def test_palm_collider_is_back_after_reset_while_holding():
    w = PhysicsWorld()
    oid = w.add_box((0.04, 0.04, 0.04), (0.0, 0.2, 0.0))
    w.set_palm("Right", np.array([0.0, 0.24, 0.0]))
    w.hold("Right", oid)
    assert "Right" in w._palm_out
    w.reset()
    assert "Right" not in w._palm_out



# ---- held objects follow the hand's rotation ----------------------------------
def _rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _held_turned(rot_end, steps=40):
    w = PhysicsWorld()
    oid = w.add_box((0.04, 0.04, 0.04), (0.0, 0.25, 0.0))
    palm = np.array([0.0, 0.3, 0.0])
    w.set_palm("Right", palm, np.eye(3))
    w.step(1 / 60)
    w.hold("Right", oid)
    for _ in range(12):  # grip settles (0.2 s) before the wrist turns
        w.set_palm("Right", palm, np.eye(3))
        w.step(1 / 60)
    for k in np.linspace(0, 1, steps):
        from handsandbox.physics import _from_matrix, _slerp
        r = _qmat(_slerp(_from_matrix(np.eye(3)), _from_matrix(rot_end), float(k)))
        w.set_palm("Right", palm, r)
        w.step(1 / 60)
    for _ in range(30):  # let the smoothing settle
        w.set_palm("Right", palm, rot_end)
        w.step(1 / 60)
    return w, oid


def _qmat(q):
    from handsandbox.physics import _qmat as m
    return m(q)


def test_held_block_turns_with_the_hand():
    w, oid = _held_turned(_rot_y(60))
    m = _qmat(w.pose(oid)[1])
    assert np.allclose(m, _rot_y(60), atol=0.03)


def test_held_block_tilts_with_the_hand_and_stays_above_the_table():
    w, oid = _held_turned(_rot_x(45))
    assert np.allclose(_qmat(w.pose(oid)[1]), _rot_x(45), atol=0.03)
    assert w.pose(oid)[0][1] >= 0.04 * np.sqrt(2) - 1e-3  # tilted cube's corner stays above the table


def test_hold_level_setting_keeps_blocks_flat(monkeypatch):
    from handsandbox import config
    monkeypatch.setattr(config, "HOLD_LEVEL", True)
    w, oid = _held_turned(_rot_x(45))
    assert _upright(w.pose(oid)[1], tol=1e-4)


def test_wrist_flick_spins_a_thrown_ball():
    w = PhysicsWorld()
    oid = w.add_sphere(0.04, (0.0, 0.25, 0.0))
    palm = np.array([0.0, 0.3, 0.0])
    w.set_palm("Right", palm, np.eye(3))
    w.step(1 / 60)
    w.hold("Right", oid)
    for _ in range(12):
        w.set_palm("Right", palm, np.eye(3))
        w.step(1 / 60)
    for i in range(12):  # turning ~6 rad/s about y
        w.set_palm("Right", palm, _rot_y(6 * i))
        w.step(1 / 60)
    w.release(oid, np.array([2.0, 0.5, 0.0]))
    spin = np.array(w._bodies[oid].node.getAngularVelocity())
    assert spin[1] > 2.0 and abs(spin[0]) < 1.0


def test_no_rotation_info_keeps_old_behaviour():
    w, oid = PhysicsWorld(), None
    oid = w.add_box((0.04, 0.04, 0.04), (0.0, 0.25, 0.0))
    w.set_palm("Right", np.array([0.0, 0.3, 0.0]))
    w.step(1 / 60)
    w.hold("Right", oid)
    for _ in range(20):
        w.step(1 / 60)
    assert _upright(w.pose(oid)[1], tol=1e-4)


def test_fist_closing_tilt_right_after_grab_is_ignored():
    w = PhysicsWorld()
    oid = w.add_box((0.04, 0.04, 0.04), (0.0, 0.25, 0.0))
    palm = np.array([0.0, 0.3, 0.0])
    w.set_palm("Right", palm, np.eye(3)); w.step(1 / 60)
    w.hold("Right", oid)
    for _ in range(30):  # palm reads 10 deg tilted from the start of the hold, and stays there
        w.set_palm("Right", palm, _rot_x(10)); w.step(1 / 60)
    assert _upright(w.pose(oid)[1], tol=1e-3)
