"""
Tests for bandwidth.py module.
"""

import re
import types

import numpy as np
import pytest
from PyGALAX.bandwidth import check_class_sizes, search_bw_lw_ISA, search_bandwidth


class TestCheckClassSizes:
    """Test cases for check_class_sizes function."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.y_regression = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.y_classification = np.array([0, 1, 0, 1, 0])
        self.weights = np.array([
            [1.0, 0.8, 0.0, 0.0, 0.0],
            [0.8, 1.0, 0.8, 0.0, 0.0],
            [0.0, 0.8, 1.0, 0.8, 0.0],
            [0.0, 0.0, 0.8, 1.0, 0.8],
            [0.0, 0.0, 0.0, 0.8, 1.0],
        ])
    
    def test_too_few_of_a_class_fails(self):
        """Location 0's neighbourhood (rows 0 and 1) holds one observation of each class: below min_samples=2."""
        assert check_class_sizes(self.weights, self.y_classification, min_samples=2) is False

    def test_minimum_count_is_inclusive(self):
        """With min_samples=1 every neighbourhood holds two classes, each at least once."""
        assert check_class_sizes(self.weights, self.y_classification, min_samples=1) is True

    def test_single_class_neighbourhood_fails(self):
        """Location 0's only positive weight is its own: one class, so the candidate fails even with min_samples=1."""
        weights_sparse = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.8, 0.0, 0.0],
            [0.0, 0.8, 1.0, 0.8, 0.0],
            [0.0, 0.0, 0.8, 1.0, 0.8],
            [0.0, 0.0, 0.0, 0.8, 1.0],
        ])
        assert check_class_sizes(weights_sparse, self.y_classification, min_samples=1) is False



class TestSearchBandwidth:
    """Bandwidth search: correct signatures, return types, and kernel weighting."""

    def setup_method(self):
        gx, gy = np.meshgrid(np.linspace(0, 9, 6), np.linspace(0, 9, 6))
        self.coords = np.column_stack([gx.ravel(), gy.ravel()])
        self.n = len(self.coords)
        self.y = self.coords[:, 0].astype(float)
        self.X = np.random.RandomState(0).normal(0, 1, (self.n, 3))

    def test_isa_returns_tuple(self):
        bw, moran_i, p_value = search_bw_lw_ISA(
            self.X, self.y, self.coords, kernel='bisquare', task='regression', spherical=False)
        assert bw > 0
        assert np.isfinite(moran_i)
        assert 0.0 <= p_value <= 1.0

    def test_search_bandwidth_returns_dict(self, fake_automl):
        settings = {"time_budget": 1, "estimator_list": ['rf'], "task": 'regression',
                    "metric": 'r2', "seed": 42, "verbose": 0}
        out = search_bandwidth(self.X, self.y, self.coords, settings, kernel='bisquare',
                               fixed=False, n_jobs=1, bw_min=8, bw_max=10, step=1,
                               task='regression', spherical=False)
        assert isinstance(out, dict)
        assert out['best_bandwidth'] > 0

    def test_adaptive_search_uses_kernel_weights(self, fake_automl):
        settings = {"time_budget": 1, "estimator_list": ['rf'], "task": 'regression',
                    "metric": 'r2', "seed": 42, "verbose": 0}
        search_bandwidth(self.X, self.y, self.coords, settings, kernel='bisquare',
                         fixed=False, n_jobs=1, bw_min=8, bw_max=8, step=1,
                         task='regression', spherical=False)
        weights = [a.sample_weight for a in fake_automl.instances if a.sample_weight is not None]
        assert weights
        assert all(np.all(np.isfinite(w)) for w in weights)
        assert any(np.unique(w[w > 0]).size > 1 for w in weights)


def test_fixed_isa_moran_gets_diagonal_free_weights(monkeypatch):
    import PyGALAX.bandwidth as bwmod
    captured = {}

    class FakeMoran:
        def __init__(self, y, w):
            captured['w'] = w
            self.I, self.z_norm, self.p_norm = 0.5, 3.0, 0.001

    monkeypatch.setattr(bwmod, 'Moran', FakeMoran)
    coords = np.column_stack([np.linspace(0, 10, 12), np.zeros(12)])
    y = coords[:, 0].astype(float)
    X = np.zeros((12, 2))
    bwmod.search_bw_lw_ISA(X, y, coords, fixed=True, bw_min=3, bw_max=5, step=1, task='regression', spherical=False)
    w = captured['w']
    assert sum(len(nbrs) for nbrs in w.neighbors.values()) > 0
    for i, neighbors in w.neighbors.items():
        assert i not in neighbors


class TestBandwidthCandidates:
    def _coords(self, n=60, scale=1.0):
        return np.random.default_rng(3).uniform(0, 1000, (n, 2)) * scale

    def test_adaptive_candidates_are_the_default_counts(self):
        from PyGALAX.bandwidth import bandwidth_candidates
        assert bandwidth_candidates(self._coords(), 3) == list(range(20, 58))
        assert bandwidth_candidates(self._coords(290), 18) == list(range(20, 277))

    def test_fixed_candidates_are_distances_reaching_the_default_counts(self):
        from PyGALAX.bandwidth import bandwidth_candidates
        from PyGALAX.kernel import Kernel
        coords = self._coords()
        candidates = bandwidth_candidates(coords, 3, fixed=True)
        assert len(candidates) == 57 - 20 + 1
        np.testing.assert_allclose(np.diff(candidates), np.diff(candidates)[0])
        counts = lambda bw: [np.count_nonzero(Kernel(c, coords, bw, fixed=True).kernel > 0) for c in coords]
        assert min(counts(candidates[0])) >= 20 and min(counts(candidates[-1])) >= 57
        assert min(counts(candidates[0] * (1 - 1e-6))) < 20

    def test_fixed_candidates_follow_coordinate_units(self):
        from PyGALAX.bandwidth import bandwidth_candidates
        metres = bandwidth_candidates(self._coords(), 3, fixed=True)
        kilometres = bandwidth_candidates(self._coords(scale=1e-3), 3, fixed=True)
        np.testing.assert_allclose(np.array(metres) * 1e-3, kilometres, rtol=1e-9)

    def test_fixed_candidates_use_great_circle_km(self):
        from PyGALAX.bandwidth import bandwidth_candidates
        lonlat = np.column_stack([np.linspace(-79.0, -78.8, 60), np.linspace(42.8, 43.0, 60)])
        candidates = bandwidth_candidates(lonlat, 3, fixed=True, spherical=True)
        assert 1 < candidates[0] < candidates[-1] < 30

    def test_explicit_fixed_bounds_step(self):
        from PyGALAX.bandwidth import bandwidth_candidates
        assert bandwidth_candidates(self._coords(), 3, bw_min=1, bw_max=4, fixed=True) == [1, 2, 3, 4]
        assert bandwidth_candidates(self._coords(), 3, bw_min=0.5, bw_max=1.6, step=0.5, fixed=True) == [0.5, 1.0, 1.5]

    def test_both_searches_use_the_same_fixed_candidates(self, fake_automl):
        from PyGALAX.bandwidth import bandwidth_candidates, search_bandwidth, search_bw_lw_ISA
        coords = self._coords()
        X = np.random.default_rng(4).normal(0, 1, (60, 3))
        y = coords[:, 0] / 100
        candidates = bandwidth_candidates(coords, 3, fixed=True)
        out = search_bandwidth(X, y, coords, {'task': 'regression'}, fixed=True, n_jobs=1, spherical=False)
        assert out['bandwidth_search_result']['bandwidth'].tolist() == candidates
        bw, _, _ = search_bw_lw_ISA(X, y, coords, fixed=True, spherical=False)
        assert bw in candidates


class TestSearchLeaveOneOut:
    """Under gwr_automl the search scores leave-one-out focal predictions."""

    def test_scores_pooled_focal_predictions_from_models_without_the_focal(self, fake_automl):
        from PyGALAX.bandwidth import search_bandwidth
        from PyGALAX.kernel import Kernel
        from sklearn.metrics import r2_score
        n, bw = 40, 10
        rng = np.random.default_rng(5)
        coords = np.column_stack([np.arange(n) * 1000.0 + 2e5, np.full(n, 3e5)])
        X = rng.normal(0, 1, (n, 3))
        y = np.where(np.arange(n) < 20, 3.0, X[:, 0] + rng.normal(0, 0.5, n))
        result = search_bandwidth(X, y, coords, {}, bw_min=bw, bw_max=bw, kernel='bisquare', n_jobs=1, spherical=False)
        # The fake predicts column 0, so the pooled focal predictions are X[:, 0].
        assert np.isclose(result['bandwidth_search_result']['score'].iloc[0], r2_score(y, X[:, 0]))
        assert len(fake_automl.instances) == n
        for i, automl in enumerate(fake_automl.instances):
            w = Kernel(coords[i], coords, bw, fixed=False, function='bisquare', spherical=False).kernel
            keep = (w > 0) & (np.arange(n) != i)
            np.testing.assert_array_equal(automl.X_train, X[keep])
            np.testing.assert_array_equal(automl.sample_weight, w[keep])
            np.testing.assert_array_equal(automl.predict_inputs, [X[i:i + 1]])

    def test_classification_scores_pooled_focal_accuracy(self, fake_automl):
        from PyGALAX.bandwidth import search_bandwidth
        n = 40
        rng = np.random.default_rng(6)
        coords = np.column_stack([np.arange(n) * 1000.0 + 2e5, np.full(n, 3e5)])
        y = np.arange(n) % 2
        X = np.column_stack([np.where(rng.random(n) < 0.8, y, 1 - y), rng.normal(0, 1, (n, 2))])
        result = search_bandwidth(X, y, coords, {}, bw_min=20, bw_max=20, n_jobs=1, task='classification', spherical=False)
        assert np.isclose(result['bandwidth_search_result']['score'].iloc[0], np.mean(X[:, 0] == y))

    def test_a_failed_location_rejects_the_candidate(self, fake_automl, monkeypatch, capsys):
        from PyGALAX.bandwidth import search_bandwidth
        n = 30
        rng = np.random.default_rng(7)
        coords = rng.uniform(0, 1e4, (n, 2))
        X = rng.normal(0, 1, (n, 3))
        y = X[:, 0] + rng.normal(0, 0.3, n)
        real_fit, small_fits = fake_automl.fit, []

        def fit(self, X, y, sample_weight=None, **kwargs):
            if len(X) < 10:
                small_fits.append(len(X))
                if len(small_fits) == 4:
                    raise RuntimeError("boom")
            return real_fit(self, X, y, sample_weight=sample_weight, **kwargs)
        monkeypatch.setattr(fake_automl, 'fit', fit)
        result = search_bandwidth(X, y, coords, {}, bw_min=8, bw_max=12, step=4, n_jobs=1, spherical=False)
        assert result['bandwidth_search_result']['bandwidth'].tolist() == [12]
        assert result['best_bandwidth'] == 12
        assert 'Bandwidth 8 rejected: location 3 failed (boom)' in capsys.readouterr().out

    @pytest.mark.parametrize('task', ['regression', 'classification'])
    @pytest.mark.parametrize('failure', ['none', 'nan', 'no_model'])
    def test_an_invalid_focal_prediction_rejects_only_that_candidate(self, fake_automl, monkeypatch, capsys, task, failure):
        from PyGALAX.bandwidth import search_bandwidth
        n = 40
        coords = np.column_stack([np.arange(n) * 1000.0 + 2e5, np.full(n, 3e5)])
        y = np.arange(n) % 2
        X = np.column_stack([y, np.random.default_rng(8).normal(0, 1, (n, 2))])
        real_fit, real_predict, fits, predictions = fake_automl.fit, fake_automl.predict, [], []

        def fit(self, X, y, sample_weight=None, **kwargs):
            real_fit(self, X, y, sample_weight=sample_weight, **kwargs)
            fits.append(1)
            if failure == 'no_model' and len(fits) == 4:
                self.model = None

        def predict(self, X):
            predictions.append(1)
            if len(predictions) == 4 and failure != 'no_model':
                return None if failure == 'none' else np.array([np.nan])
            return real_predict(self, X)
        monkeypatch.setattr(fake_automl, 'fit', fit)
        monkeypatch.setattr(fake_automl, 'predict', predict)
        result = search_bandwidth(X, y.astype(float) if task == 'regression' else y, coords, {}, bw_min=20,
                                  bw_max=24, step=4, n_jobs=1, task=task, min_samples_per_class=2, spherical=False)
        assert result['bandwidth_search_result']['bandwidth'].tolist() == [24]
        assert 'Bandwidth 20 rejected: location 3 failed' in capsys.readouterr().out

    @pytest.mark.parametrize('route', ['flaml', 'eval_set', 'by_estimator', 'by_estimator_mapping'])
    def test_external_validation_data_is_refused(self, fake_automl, route):
        from PyGALAX.bandwidth import search_bandwidth
        n = 30
        coords = np.column_stack([np.arange(n) * 1000.0 + 2e5, np.full(n, 3e5)])
        X = np.random.default_rng(9).normal(0, 1, (n, 3))
        settings, named = {
            'flaml': ({'X_val': X, 'y_val': X[:, 0]}, '(X_val, y_val)'),
            'eval_set': ({'eval_set': [(X, X[:, 0])]}, '(eval_set)'),
            'by_estimator': ({'fit_kwargs_by_estimator': {'rf': {}, 'xgboost': {'eval_set': [(X, X[:, 0])]}}},
                             "(fit_kwargs_by_estimator['xgboost']['eval_set'])"),
            'by_estimator_mapping': ({'fit_kwargs_by_estimator': types.MappingProxyType(
                {'xgboost': types.MappingProxyType({'eval_set': [(X, X[:, 0])]})})},
                "(fit_kwargs_by_estimator['xgboost']['eval_set'])"),
        }[route]
        with pytest.raises(ValueError, match='external validation data ' + re.escape(named)):
            search_bandwidth(X, X[:, 0], coords, settings, bw_min=8, bw_max=8, n_jobs=1, spherical=False)
        assert fake_automl.instances == []


class TestLooCandidateRejection:
    """The rules both leave-one-out performance searches apply to a candidate before training."""

    def test_no_usable_neighbours(self):
        from PyGALAX.bandwidth import loo_candidate_rejection
        assert loo_candidate_rejection(np.eye(4), np.arange(4.0), 1, 'regression', 5) == \
            "some locations have no usable neighbours"
        w = np.ones((4, 4))
        w[2, 1] = np.nan
        assert loo_candidate_rejection(w, np.arange(4.0), 1, 'regression', 5) == \
            "some locations have no usable neighbours"

    def test_class_sizes(self):
        from PyGALAX.bandwidth import loo_candidate_rejection
        case = TestCheckClassSizes()
        case.setup_method()
        assert not check_class_sizes(case.weights, case.y_classification, 2)
        assert loo_candidate_rejection(case.weights, case.y_classification, 1, 'classification', 2) == \
            "insufficient samples per class"
        assert loo_candidate_rejection(case.weights, case.y_classification.astype(float), 0, 'regression', 2) is None

    def test_too_few_neighbours_for_the_predictors(self):
        from PyGALAX.bandwidth import loo_candidate_rejection
        w = np.ones((5, 5))
        w[3, [0, 1]] = 0.0
        assert loo_candidate_rejection(w, np.arange(5.0), 2, 'regression', 5) == \
            "location 3 has fewer than 4 neighbours"
        assert loo_candidate_rejection(w, np.arange(5.0), 1, 'regression', 5) is None

    def test_search_bandwidth_reports_these_rules(self, fake_automl, capsys):
        coords = np.column_stack([np.arange(30.0), np.zeros(30)])
        X = np.arange(30.0).reshape(-1, 1)
        out = search_bandwidth(X, np.arange(30.0), coords, {}, bw_min=1, bw_max=3, step=1, fixed=True, n_jobs=1, spherical=False)
        printed = capsys.readouterr().out
        assert 'Bandwidth 1 rejected: some locations have no usable neighbours' in printed
        assert 'Bandwidth 2 rejected: location 0 has fewer than 3 neighbours' in printed
        assert out['bandwidth_search_result']['bandwidth'].tolist() == [3]


def test_fixed_isa_uses_a_binary_distance_band():
    import libpysal
    from esda.moran import Moran
    from PyGALAX.bandwidth import search_bw_lw_ISA
    rng = np.random.default_rng(8)
    coords = rng.uniform(0, 100, (40, 2))
    y = coords[:, 0] + rng.normal(0, 5, 40)
    X = np.zeros((40, 2))
    bw = 30.0
    d = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
    band = (d < bw).astype(float)
    np.fill_diagonal(band, 0.0)
    expected = Moran(y, libpysal.weights.full2W(band))
    for kernel in ('bisquare', 'gaussian'):
        found, moran_i, p = search_bw_lw_ISA(X, y, coords, bw_min=bw, bw_max=bw, kernel=kernel, fixed=True, spherical=False)
        assert found == bw and moran_i == expected.I and p == expected.p_norm


def test_classification_isa_tests_the_mean_z_score():
    import libpysal
    from esda.moran import Moran
    from scipy import stats
    from PyGALAX.bandwidth import search_bw_lw_ISA
    rng = np.random.default_rng(6)
    coords = rng.uniform(0, 100, (60, 2))
    y = np.digitize(coords[:, 0] + rng.normal(0, 40, 60), [35, 70])
    X = np.zeros((60, 2))
    for labels in (y, (y > 0).astype(int)):
        found, moran_i, p = search_bw_lw_ISA(X, labels, coords, bw_min=30, bw_max=30, task='classification',
                                             min_samples_per_class=1, spherical=False)
        w = libpysal.weights.KNN(libpysal.cg.KDTree(coords), 30)
        per_class = [Moran((labels == c).astype(float), w) for c in np.unique(labels)]
        mean_z = np.mean([m.z_norm for m in per_class])
        assert found == 30 and np.isclose(moran_i, np.mean([m.I for m in per_class]))
        assert np.isclose(p, 2 * stats.norm.sf(abs(mean_z)))
        if len(per_class) == 2:
            assert np.isclose(p, per_class[0].p_norm) and np.isclose(per_class[0].z_norm, per_class[1].z_norm)
