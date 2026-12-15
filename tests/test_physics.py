import numpy as np

from handsandbox.physics import PhysicsWorld, default_scene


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
    w.set_palm("Right", np.array([0.0, 0.2, 0.0]))
    w.hold("Right", oid)
    for i in range(30):
        w.set_palm("Right", np.array([0.01 * i, 0.2, 0.0]))
        w.step(1 / 60)
    p0 = np.array([0.01 * 29, 0.2, 0.0])
    pos, _ = w.pose(oid)
    off = pos - p0
    # offset stays that of the grab moment (object was ~0.15 below the palm)
    assert abs(off[0]) < 0.02
    assert abs(off[1] + 0.15) < 0.02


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
    assert p1[0] - p0[0] > 0.01


def test_fallen_object_respawns():
    w = PhysicsWorld()
    oid = w.add_sphere(0.05, (2.0, 0.3, 0))  # off the table edge
    run(w, 3.0)
    pos, _ = w.pose(oid)
    assert pos[1] > -1.0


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


def test_default_scene_and_objects():
    w = PhysicsWorld()
    ids = default_scene(w)
    assert len(ids) == 10
    infos = w.objects()
    assert len(infos) == 10
    assert all(i.radius > 0 for i in infos)
    w.remove_palm("Left")  # no-op when absent
