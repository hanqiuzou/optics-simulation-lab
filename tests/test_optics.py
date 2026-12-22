import numpy as np
from src.raytrace import snell_law, ray_sphere_intersection
from scripts.led import fit


def test_snell():
    normal = np.array([0., -1.])
    direction = snell_law(np.array([.5, np.sqrt(.75)]), normal, 1, 1.5)
    np.testing.assert_allclose([direction[0], np.linalg.norm(direction)], [1/3, 1])


def test_plane():
    assert ray_sphere_intersection(1, 0, [0, 1], 0, 5) == (1, 5, 5)


def test_line():
    x = np.arange(6)
    np.testing.assert_allclose(fit(x, 3*x + 2), [3, 2, 1])
