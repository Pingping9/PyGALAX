"""
Tests for kernel.py module.
"""

import numpy as np
import pytest
from PyGALAX.kernel import Kernel, is_geographic


LINE = np.column_stack([np.arange(5.0), np.zeros(5)])
Z = np.arange(5.0) / 2.5
INSIDE = Z < 1
EXPECTED = {
    'bisquare': np.where(INSIDE, (1 - Z ** 2) ** 2, 0.0),
    'gaussian': np.exp(-0.5 * Z ** 2),
    'exponential': np.exp(-Z),
    'triangular': np.where(INSIDE, 1 - Z, 0.0),
    'uniform': np.where(INSIDE, 0.5, 0.0),
    'quadratic': np.where(INSIDE, 0.75 * (1 - Z ** 2), 0.0),
    'quartic': np.where(INSIDE, 15 / 16 * (1 - Z ** 2) ** 2, 0.0),
}


class TestKernel:
    """Kernel weights against their formulas, the fixed and adaptive bandwidths, and invalid input."""

    @pytest.mark.parametrize('function', sorted(EXPECTED))
    def test_weights_follow_the_formula(self, function):
        w = Kernel(LINE[0], LINE, 2.5, fixed=True, function=function, spherical=False).kernel
        np.testing.assert_allclose(w, EXPECTED[function])

    def test_compact_kernels_are_zero_from_the_bandwidth_on(self):
        for function in ('bisquare', 'triangular', 'uniform', 'quadratic', 'quartic'):
            w = Kernel(LINE[0], LINE, 2.0, fixed=True, function=function, spherical=False).kernel
            assert np.all(w[:2] > 0) and np.all(w[2:] == 0), function

    def test_adaptive_bandwidth_counts_the_nearest_locations(self):
        w = Kernel(LINE[0], LINE, 3, fixed=False, function='bisquare', spherical=False).kernel
        assert np.count_nonzero(w > 0) == 3
        np.testing.assert_allclose(w[:2], [1.0, (1 - (1 / (2 * 1.0000001)) ** 2) ** 2])
        np.testing.assert_array_equal(w[3:], 0.0)

    def test_fixed_and_adaptive_bandwidths_differ(self):
        fixed = Kernel(LINE[0], LINE, 1.5, fixed=True, function='bisquare', spherical=False).kernel
        adaptive = Kernel(LINE[0], LINE, 4, fixed=False, function='bisquare', spherical=False).kernel
        assert np.count_nonzero(fixed > 0) == 2 and np.count_nonzero(adaptive > 0) == 4

    def test_weight_is_largest_at_the_location(self):
        for function in EXPECTED:
            w = Kernel(LINE[2], LINE, 2.5, fixed=True, function=function, spherical=False).kernel
            assert np.isclose(w[2], EXPECTED[function][0]) and w[2] == w.max(), function

    def test_invalid_kernel_function(self):
        with pytest.raises(ValueError):
            Kernel(LINE[0], LINE, 2.5, fixed=True, function='invalid_kernel', spherical=False)

    def test_integer_coordinates_do_not_overflow(self):
        coords = np.array([[200000, 300000], [300000, 300000]], dtype=np.int32)
        kernel = Kernel(coords[0], coords, 50000, fixed=True)
        np.testing.assert_allclose(kernel.local_cdist(), [0.0, 100000.0])
        np.testing.assert_array_equal(kernel.kernel, [1.0, 0.0])


class TestIsGeographic:
    """Tests for the geographic-coordinate heuristic."""

    def test_lonlat_true(self):
        coords = np.column_stack([np.linspace(-79, -78, 6), np.linspace(42, 43, 6)])
        assert is_geographic(coords) is True

    def test_projected_false(self):
        assert is_geographic(np.random.uniform(2e5, 3e5, (6, 2))) is False

    def test_bad_shape_false(self):
        assert is_geographic(np.zeros((6, 3))) is False
        assert is_geographic(np.empty((0, 2))) is False

    def test_nonfinite_false(self):
        assert is_geographic(np.array([[-78.0, 42.0], [np.nan, 42.0]])) is False


class TestSphericalDistance:
    """Great-circle vs Euclidean distance in the kernel."""

    def test_haversine_known_distance(self):
        coords = np.array([[0.0, 0.0], [0.0, 1.0]])
        dist = Kernel(coords[0], coords, bw=500, fixed=True, function='bisquare', spherical=True).local_cdist()
        assert np.isclose(dist[1], 111.19, atol=1.0)

    def test_spherical_changes_weights(self):
        coords = np.column_stack([np.linspace(-79, -78, 6), np.linspace(42, 43, 6)])
        k_eucl = Kernel(coords[0], coords, bw=3, fixed=False, function='bisquare', spherical=False).kernel
        k_sph = Kernel(coords[0], coords, bw=3, fixed=False, function='bisquare', spherical=True).kernel
        assert not np.allclose(k_eucl, k_sph)

