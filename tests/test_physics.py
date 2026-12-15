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
    assert len(ids) == 10
    infos = w.objects()
    assert len(infos) == 10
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
    assert kinds == ["box"] * 4 + ["sphere"] * 4 + ["cylinder"] * 2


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
