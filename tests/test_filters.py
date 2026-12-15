import numpy as np

from handsandbox.filters import OneEuroFilter


def test_one_euro_first_sample_passthrough():
    f = OneEuroFilter()
    x = np.array([1.0, 2.0, 3.0])
    assert np.array_equal(f(0.0, x), x)


def test_one_euro_smooths_noise():
    rng = np.random.default_rng(0)
    noise = rng.uniform(-0.01, 0.01, 100)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    out = np.array([f(i / 30.0, np.array(1.0 + n)) for i, n in enumerate(noise)])
    assert out.std() < 0.5 * noise.std()


def test_one_euro_tracks_step_with_beta():
    f = OneEuroFilter(min_cutoff=1.0, beta=1.0)
    for i in range(10):
        f(i / 30.0, np.array(0.0))
    out = None
    for i in range(10, 20):
        out = f(i / 30.0, np.array(1.0))
    assert out > 0.9


def test_one_euro_zero_dt():
    f = OneEuroFilter()
    f(0.0, np.array([0.0, 0.0]))
    a = f(0.1, np.array([1.0, 1.0]))
    b = f(0.1, np.array([5.0, 5.0]))
    assert np.all(np.isfinite(b))
    assert np.array_equal(a, b)


def test_one_euro_reset_passthrough():
    f = OneEuroFilter()
    f(0.0, np.array([1.0]))
    f(0.1, np.array([2.0]))
    f.reset()
    x = np.array([7.0])
    assert np.array_equal(f(0.2, x), x)


def test_one_euro_vector_shape():
    f = OneEuroFilter()
    f(0.0, np.zeros((21, 3)))
    out = f(0.1, np.ones((21, 3)))
    assert out.shape == (21, 3)


def test_one_euro_nan_input_does_not_poison():
    f = OneEuroFilter()
    f(0.0, np.array([1.0, 1.0]))
    f(0.1, np.array([np.nan, 1.0]))
    out = f(0.2, np.array([1.0, 1.0]))
    assert np.all(np.isfinite(out))
    f2 = OneEuroFilter()
    f2(0.0, np.array([np.nan]))
    assert np.all(np.isfinite(f2(0.1, np.array([1.0]))))


def test_one_euro_nan_t():
    f = OneEuroFilter()
    f(0.0, np.array([1.0]))
    f(float("nan"), np.array([2.0]))
    out = f(0.1, np.array([1.0]))
    assert np.all(np.isfinite(out))


def test_one_euro_invalid_params():
    import pytest
    with pytest.raises(ValueError):
        OneEuroFilter(min_cutoff=0.0)
    with pytest.raises(ValueError):
        OneEuroFilter(d_cutoff=-1.0)
