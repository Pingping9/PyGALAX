"""
Tests for model.py module.
"""

import types

import numpy as np
import pytest
from PyGALAX.model import GALAX


class TestGALAXFitting:
    """Test cases for GALAX model fitting."""
    
    def setup_method(self):
        np.random.seed(42)
        self.n_samples = 15
        self.n_features = 3
        
        self.coords = np.random.uniform(0, 10, (self.n_samples, 2))
        self.X = np.random.normal(0, 1, (self.n_samples, self.n_features))
        self.y_regression = np.random.normal(0, 1, (self.n_samples, 1))
        self.y_classification = np.random.randint(0, 2, self.n_samples)
    
    def _check_complete(self, results, X):
        from PyGALAX.results import GALAXResults
        assert isinstance(results, GALAXResults)
        assert results.failed_locations == []
        assert results.n_successful == results.n_attempted == self.n_samples
        assert results.location_original_indices == list(range(self.n_samples))
        np.testing.assert_allclose(results.params.astype(float), X[:, 0])
        assert all(shap_values is not None for shap_values in results.raw_shap_values_neighbors)

    def test_galax_fit_regression(self, fake_automl):
        """Test GALAX fitting for regression task."""
        model = GALAX(
            coords=self.coords,
            y=self.y_regression,
            X=self.X,
            bw=12,
            task='regression',
            n_jobs=1
        )
        results = model.fit()
        self._check_complete(results, self.X)
        assert np.isfinite(results.global_r2) and len(results.local_rmse) == self.n_samples

    def test_galax_fit_classification(self, fake_automl):
        """Test GALAX fitting for classification task."""
        X = self.X.copy()
        X[:, 0] = self.y_classification
        model = GALAX(
            coords=self.coords,
            y=self.y_classification,
            X=X,
            bw=12,
            task='classification',
            n_jobs=1
        )
        results = model.fit()
        self._check_complete(results, X)
        assert results.global_accuracy == 1.0 and len(results.local_precision) == self.n_samples

    @pytest.mark.slow
    def test_flaml_ensemble_keeps_predictions(self):
        rng = np.random.default_rng(0)
        n = 60
        X = rng.normal(0, 1, (n, 3))
        y = X[:, 0] * 2 + rng.normal(0, 0.1, n)
        settings = {"time_budget": -1, "max_iter": 2, "learner_selector": 'roundrobin', "sample": False,
                    "estimator_list": ['rf', 'extra_tree'], "ensemble": {'n_jobs': 1}, "seed": 42, "verbose": 0}
        results = GALAX(coords=rng.uniform(2e5, 3e5, (n, 2)), y=y, X=X, bw=40, automl_settings=settings,
                        n_jobs=4).fit()
        assert results.failed_locations == [] and results.n_successful == n
        assert np.isfinite(results.global_r2)
        assert results.results[0]['raw_estimator'] is results.results[0]['model'].model
        for record in results.results:
            assert record['shap_error'] is None
            X_neighbors = np.asarray(record['X_neighbors_values'])
            prediction = record['model'].predict(X_neighbors)
            np.testing.assert_allclose(np.asarray(record['raw_shap_values_neighbors']).sum(axis=1),
                                       prediction - prediction.mean(), atol=1e-8)

    @pytest.mark.slow
    def test_saved_model_predicts_original_labels(self, tmp_path):
        from flaml import AutoML
        from joblib import load
        rng = np.random.default_rng(0)
        n = 40
        X = rng.normal(0, 1, (n, 3))
        y = np.where(X[:, 0] > 0, 7, 3)
        settings = {"time_budget": 2, "estimator_list": ['rf'], "seed": 42, "verbose": 0}
        results = GALAX(coords=rng.uniform(2e5, 3e5, (n, 2)), y=y, X=X, bw=30, task='classification',
                        automl_settings=settings, n_jobs=1).fit()
        record = results.results[0]
        assert isinstance(record['model'], AutoML)
        assert record['raw_estimator'] is record['model'].model.estimator
        assert set(record['model'].predict(X)) <= {3, 7}
        path = tmp_path / 'results.joblib'
        results.save_results(str(path))
        saved = load(path)['location_results'][0]['model']
        np.testing.assert_array_equal(saved.predict(X), record['model'].predict(X))
    


class TestInputValidation:
    """Invalid inputs fail clearly before any model is trained; valid ones still work."""

    def _kw(self, n=30, **extra):
        rng = np.random.default_rng(0)
        kw = dict(coords=rng.uniform(2e5, 3e5, (n, 2)), y=rng.normal(0, 1, n), X=rng.normal(0, 1, (n, 3)))
        kw.update(extra)
        return kw

    @pytest.mark.parametrize('task', ['regresion', 'Regression', '', None])
    def test_invalid_task(self, task):
        with pytest.raises(ValueError, match='task'):
            GALAX(**self._kw(task=task))

    @pytest.mark.parametrize('kernel', ['bisqare', '', None, 3])
    def test_invalid_kernel(self, kernel):
        with pytest.raises(ValueError, match='kernel'):
            GALAX(**self._kw(kernel=kernel))

    def test_kernel_name_is_case_insensitive(self):
        assert GALAX(**self._kw(kernel='Gaussian')).kernel == 'Gaussian'

    @pytest.mark.parametrize('flag', ['fixed', 'spherical'])
    def test_non_boolean_flags(self, flag):
        with pytest.raises(ValueError, match=flag):
            GALAX(**self._kw(**{flag: 'False'}))

    @pytest.mark.parametrize('bw', [0, -3, 1, 2.9, 31, True, np.nan, np.inf, [5], 'invalid_method'])
    def test_invalid_adaptive_bandwidth(self, bw):
        with pytest.raises(ValueError, match='bw|bandwidth'):
            GALAX(**self._kw(bw=bw))

    @pytest.mark.parametrize('bw', [2, 2.0, 30, np.int64(10), np.float64(10.0)])
    def test_valid_adaptive_bandwidth(self, bw):
        assert GALAX(**self._kw(bw=bw)).bw == bw

    @pytest.mark.parametrize('bw', [0, -1.5, np.nan, np.inf])
    def test_invalid_fixed_bandwidth(self, bw):
        with pytest.raises(ValueError, match='bw|bandwidth'):
            GALAX(**self._kw(bw=bw, fixed=True))

    @pytest.mark.parametrize('bw', [0.5, 2.9, 1000])
    def test_valid_fixed_bandwidth(self, bw):
        assert GALAX(**self._kw(bw=bw, fixed=True)).bw == bw

    @pytest.mark.parametrize('name, value', [
        ('coords', np.zeros((29, 2))), ('y', np.zeros(29)), ('X', np.zeros((29, 3))),
        ('coords', np.zeros(30)), ('y', np.zeros((30, 2))), ('X', np.zeros(30)),
    ])
    def test_invalid_shapes(self, name, value):
        with pytest.raises(ValueError):
            GALAX(**self._kw(**{name: value}))

    @pytest.mark.parametrize('value', [np.nan, np.inf])
    def test_non_finite_coords(self, value):
        kw = self._kw()
        kw['coords'][4, 0] = value
        with pytest.raises(ValueError, match='coords'):
            GALAX(**kw)

    @pytest.mark.parametrize('value', [np.nan, np.inf])
    def test_non_finite_regression_y(self, value):
        kw = self._kw()
        kw['y'][4] = value
        with pytest.raises(ValueError, match='y'):
            GALAX(**kw)

    def test_infinite_x_is_rejected_but_missing_x_is_allowed(self):
        kw = self._kw()
        kw['X'][4, 1] = np.nan
        assert np.isnan(GALAX(**kw).X[4, 1])
        kw['X'][4, 1] = np.inf
        with pytest.raises(ValueError, match='infinite'):
            GALAX(**kw)

    def test_non_numeric_x(self):
        X = np.array([['a', 'b']] * 30, dtype=object)
        with pytest.raises(ValueError, match='numeric'):
            GALAX(**self._kw(X=X))

    def test_non_numeric_regression_y(self):
        with pytest.raises(ValueError, match='numeric'):
            GALAX(**self._kw(y=np.array(['a'] * 30)))

    def test_classification_y_column_is_flattened(self):
        y = (np.arange(30) % 2).reshape(-1, 1)
        assert GALAX(**self._kw(y=y, task='classification')).y.shape == (30,)

    def test_regression_y_column_is_unchanged(self):
        y = np.arange(30.0).reshape(-1, 1)
        assert GALAX(**self._kw(y=y)).y.shape == (30, 1)

    def test_string_class_labels_are_allowed(self):
        y = np.array(['low', 'high'] * 15)
        assert GALAX(**self._kw(y=y, task='classification')).y.dtype.kind == 'U'

    @pytest.mark.parametrize('y', [np.zeros(30), np.array([None] * 30, dtype=object)])
    def test_classification_needs_two_known_classes(self, y):
        with pytest.raises(ValueError):
            GALAX(**self._kw(y=y, task='classification'))

    def test_x_vars_length(self):
        with pytest.raises(ValueError, match='x_vars'):
            GALAX(**self._kw(x_vars=['a', 'b']))

    def test_conflicting_task_in_settings(self):
        with pytest.raises(ValueError, match='task'):
            GALAX(**self._kw(automl_settings={'task': 'classification'}))

    def test_flaml_classification_task_names_are_allowed(self):
        y = np.arange(30) % 2
        assert GALAX(**self._kw(y=y, task='classification', automl_settings={'task': 'binary'})) is not None

    @pytest.mark.parametrize('name', ['kneighbor', 'lassolars'])
    def test_estimators_without_sample_weight(self, name):
        with pytest.raises(ValueError, match=name):
            GALAX(**self._kw(automl_settings={'estimator_list': ['rf', name]}))

    @pytest.mark.parametrize('columns', [1, 3])
    def test_coords_need_two_columns(self, columns):
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match='coords'):
            GALAX(**self._kw(coords=rng.uniform(0, 10, (30, columns))))

    @pytest.mark.parametrize('bad', [np.inf, -np.inf])
    @pytest.mark.parametrize('column', [False, True])
    def test_infinite_class_labels(self, bad, column):
        y = np.array([0.0, bad] * 15)
        with pytest.raises(ValueError, match='infinite'):
            GALAX(**self._kw(y=y.reshape(-1, 1) if column else y, task='classification'))

    @pytest.mark.parametrize('y', [
        np.array([1 + 2j, 3 + 4j] * 15),
        np.array([1 + 2j, 'a'] * 15, dtype=object),
        np.array([b'a', b'b'] * 15),
        np.array([b'a', b'b'] * 15, dtype=object),
        np.array([1, 'a'] * 15, dtype=object),
    ])
    def test_unsupported_class_label_types(self, y):
        with pytest.raises(ValueError, match='Class labels'):
            GALAX(**self._kw(y=y, task='classification'))

    @pytest.mark.parametrize('column', [False, True])
    def test_numeric_object_labels_become_numeric(self, column):
        y = np.array([0, 1] * 15, dtype=object)
        model = GALAX(**self._kw(y=y.reshape(-1, 1) if column else y, task='classification'))
        assert model.y.shape == (30,) and model.y.dtype.kind == 'i'
        np.testing.assert_array_equal(model.y, [0, 1] * 15)

    def test_object_array_of_strings_is_unchanged(self):
        y = np.array(['low', 'high'] * 15, dtype=object)
        model = GALAX(**self._kw(y=y, task='classification'))
        assert model.y.dtype.kind == 'O' and model.y.tolist() == y.tolist()

    def test_object_array_with_infinite_label(self):
        y = np.array([0.0, np.inf] * 15, dtype=object)
        with pytest.raises(ValueError, match='infinite'):
            GALAX(**self._kw(y=y, task='classification'))

    def _isolated_point(self, **extra):
        coords = np.column_stack([np.arange(30.0), np.zeros(30)])
        coords[-1] = [1000.0, 1000.0]
        X = np.column_stack([np.arange(30.0), np.ones(30)])
        return self._kw(coords=coords, X=X, y=np.arange(30.0), fixed=True, spherical=False, n_jobs=1, **extra)

    def _mostly_coincident(self, **extra):
        coords = np.zeros((30, 2))
        coords[-1] = [5.0, 5.0]
        return self._kw(coords=coords, X=np.column_stack([np.arange(30.0), np.ones(30)]), y=np.arange(30.0),
                        spherical=False, n_jobs=1, **extra)

    def test_performance_search_does_not_train_on_unusable_bandwidths(self, fake_automl):
        with pytest.raises(ValueError, match='usable neighbours'):
            GALAX(**self._mostly_coincident(bw='performance')).fit()
        assert fake_automl.instances == []

    def test_fallback_search_does_not_train_on_unusable_bandwidths(self, fake_automl, monkeypatch):
        def no_isa(*args, **kwargs):
            raise ValueError('ISA unavailable')
        monkeypatch.setattr('PyGALAX.model.search_bw_lw_ISA', no_isa)
        with pytest.raises(ValueError, match='usable neighbours'):
            GALAX(**self._mostly_coincident()).fit()
        assert fake_automl.instances == []

    def test_fixed_search_reaches_an_isolated_point(self, fake_automl):
        from PyGALAX.bandwidth import bandwidth_candidates
        kw = self._isolated_point(bw='performance')
        results = GALAX(**kw).fit()
        assert results.failed_locations == []
        assert results.model.bw in bandwidth_candidates(kw['coords'], 2, fixed=True)

    def test_performance_search_skips_only_unusable_bandwidths(self, fake_automl):
        from PyGALAX.bandwidth import search_bandwidth
        coords = np.column_stack([np.arange(30.0), np.zeros(30)])
        X = np.arange(30.0).reshape(-1, 1)
        settings = {'task': 'regression', 'metric': 'r2'}
        out = search_bandwidth(X, np.arange(30.0), coords, settings, bw_min=1, bw_max=4, step=1, fixed=True,
                               n_jobs=1, spherical=False)
        assert out['bandwidth_search_result']['bandwidth'].tolist() == [3, 4]
        assert fake_automl.instances

    def test_continuous_classification_target(self):
        with pytest.raises(ValueError, match='continuous'):
            GALAX(**self._kw(task='classification'))

    def test_whole_number_float_labels_are_allowed(self):
        y = (np.arange(30) % 2).astype(float)
        assert GALAX(**self._kw(y=y, task='classification')) is not None

    @pytest.mark.parametrize('kind', ['Float64', 'Int64 with missing', 'float and bool'])
    def test_pandas_numeric_tables_become_float_arrays(self, kind):
        import pandas as pd
        X = pd.DataFrame(self._kw()['X'], columns=['a', 'b', 'c'])
        if kind == 'Float64':
            X = X.astype('Float64')
        elif kind == 'Int64 with missing':
            X['c'] = pd.array([1, None] + [2] * 28, dtype='Int64')
        else:
            X['c'] = X['c'] > 0
        model = GALAX(**self._kw(X=X, coords=pd.DataFrame(self._kw()['coords']).astype('Float64')))
        assert model.X.dtype == float and model.coords.dtype == float
        expected = X.astype(object).where(X.notna(), np.nan).to_numpy(dtype=float)
        np.testing.assert_array_equal(model.X, expected)
        np.testing.assert_array_equal(model.coords, self._kw()['coords'])

    def test_other_pandas_tables_are_converted_as_before(self):
        import pandas as pd
        X = pd.DataFrame({'a': np.arange(30), 'b': np.arange(30) % 3})
        assert GALAX(**self._kw(X=X)).X.dtype == np.array(X).dtype == np.int64
        with pytest.raises(ValueError, match='X must be numeric'):
            GALAX(**self._kw(X=X.assign(b=pd.Categorical(['x', 'y', 'z'] * 10))))

    @pytest.mark.parametrize('labels', [[0.0, 1e20], [0.0, -1e19], [0, 2 ** 70]])
    def test_labels_scikit_learn_does_not_read_as_classes(self, labels):
        with pytest.raises(ValueError, match='not as class labels'):
            GALAX(**self._kw(y=np.array(labels * 15), task='classification'))

    def test_large_labels_within_the_integer_range_are_allowed(self):
        y = np.array([0.0, 4.6e18] * 15)
        assert GALAX(**self._kw(y=y, task='classification')) is not None

    def test_empty_estimator_list(self):
        with pytest.raises(ValueError, match='estimator_list'):
            GALAX(**self._kw(automl_settings={'estimator_list': []}))

    def test_user_automl_settings_are_kept(self):
        settings = GALAX(**self._kw(automl_settings={'time_budget': 60, 'estimator_list': ['rf', 'xgboost']})).automl_settings
        assert settings['time_budget'] == 60 and settings['estimator_list'] == ['rf', 'xgboost']

    @pytest.mark.parametrize('key', ['X_train', 'y_train', 'dataframe', 'label', 'sample_weight'])
    def test_reserved_automl_settings(self, key):
        with pytest.raises(ValueError, match=key):
            GALAX(**self._kw(automl_settings={key: None}))

    @pytest.mark.parametrize('n_jobs', [0, 1.5, True, 'all'])
    def test_invalid_n_jobs(self, n_jobs):
        with pytest.raises(ValueError, match='n_jobs'):
            GALAX(**self._kw(n_jobs=n_jobs))

    @pytest.mark.parametrize('n_jobs', [1, -1, None, np.int64(4)])
    def test_valid_n_jobs(self, n_jobs):
        assert GALAX(**self._kw(n_jobs=n_jobs)) is not None

    def _separated_classes(self):
        coords = np.column_stack([np.arange(30.0), np.zeros(30)])
        y = (np.arange(30) >= 15).astype(int)
        X = np.column_stack([y, np.arange(30.0), np.ones(30)])
        return self._kw(coords=coords, y=y, X=X, task='classification', spherical=False, n_jobs=1, bw=12)

    def test_single_class_neighbourhood_is_a_location_failure(self, fake_automl):
        with pytest.warns(UserWarning, match="locations failed"):
            results = GALAX(**self._separated_classes()).fit()
        failed = {f['location_index']: f for f in results.failed_locations}
        assert 0 in failed and 29 in failed and 15 not in failed
        assert all(f['step'] == 'neighbourhood' and 'one class' in f['reason'] for f in failed.values())
        assert len(fake_automl.instances) == results.n_successful == 30 - len(failed)
        assert set(results.location_original_indices).isdisjoint(failed)

    def test_single_class_neighbourhood_is_left_to_local_holdout(self, fake_automl):
        model = GALAX(**self._separated_classes(), evaluation_mode='local_holdout')
        with pytest.warns(UserWarning, match="locations failed"):
            results = model.fit()
        one_class = set()
        for i in range(30):
            train = np.flatnonzero(model._build_wi(i) > 0)
            if np.unique(model.y[train[train != i]]).size < 2:
                one_class.add(i)
        assert 0 < len(one_class) < 30
        assert {f['location_index'] for f in results.failed_locations} == one_class
        assert all(f['step'] == 'split' and f['reason'] == 'The training set has only one class'
                   for f in results.failed_locations)
        assert sorted(r['location_index'] for r in results.results) == sorted(set(range(30)) - one_class)
        assert len(fake_automl.instances) == 30 - len(one_class)

    def test_search_step_must_be_positive(self):
        from PyGALAX.bandwidth import check_search_range
        with pytest.raises(ValueError, match='step'):
            check_search_range(20, 30, 0, 100, 3)

    @pytest.mark.parametrize('lon, lat', [(-79.0, 95.0), (400.0, 40.0), (2e5, 3e5)])
    def test_spherical_out_of_range_is_rejected(self, lon, lat):
        coords = np.column_stack([np.linspace(lon - 1, lon, 30), np.linspace(lat - 1, lat, 30)])
        with pytest.raises(ValueError, match='spherical'):
            GALAX(**self._kw(coords=coords, spherical=True))

    @pytest.mark.parametrize('metric', ['accuracy', 'ap', 'f1', 'log_loss', 'macro_f1', 'micro_f1', 'roc_auc'])
    def test_classification_metric_for_regression(self, metric):
        with pytest.raises(ValueError, match='cannot be used for regression'):
            GALAX(**self._kw(automl_settings={'metric': metric}))

    @pytest.mark.parametrize('metric', ['r2', 'rmse', 'mae', 'mse', 'mape', 'ndcg', 'ndcg@5', 'auto', len])
    def test_valid_regression_metrics(self, metric):
        assert GALAX(**self._kw(automl_settings={'metric': metric})) is not None

    def test_unknown_estimator(self):
        with pytest.raises(ValueError, match='Unknown FLAML estimators'):
            GALAX(**self._kw(automl_settings={'estimator_list': ['rf', 'rff']}))

    @pytest.mark.parametrize('settings', ['fast', ['rf'], 3])
    def test_automl_settings_must_be_a_dict(self, settings):
        with pytest.raises(ValueError, match='automl_settings'):
            GALAX(**self._kw(automl_settings=settings))

    def test_spherical_accepts_longitude_0_to_360(self):
        coords = np.column_stack([np.linspace(250, 300, 30), np.linspace(30, 40, 30)])
        assert GALAX(**self._kw(coords=coords, spherical=True)).spherical is True

    @pytest.mark.parametrize('kernel', ['bisquare', 'gaussian', 'exponential', 'uniform'])
    def test_coincident_coordinates_are_location_failures(self, fake_automl, kernel):
        kw = self._kw(bw=4, kernel=kernel, n_jobs=1)
        kw['coords'][:5] = kw['coords'][0]
        with pytest.warns(UserWarning, match="5 of 30 locations failed"):
            results = GALAX(**kw).fit()
        assert [f['location_index'] for f in results.failed_locations] == [0, 1, 2, 3, 4]
        assert all(f['step'] == 'neighbourhood' for f in results.failed_locations)
        assert len(fake_automl.instances) == 25

    def test_all_coincident_coordinates_fail_before_training(self, fake_automl):
        kw = self._kw(bw=4, n_jobs=1)
        kw['coords'][:] = kw['coords'][0]
        with pytest.raises(ValueError, match='No location can be trained'):
            GALAX(**kw).fit()
        assert fake_automl.instances == []

    def test_isolated_point_is_a_location_failure(self, fake_automl):
        coords = np.column_stack([np.arange(30.0), np.zeros(30)])
        coords[7] = [1000.0, 1000.0]
        with pytest.warns(UserWarning, match="1 of 30 locations failed"):
            results = GALAX(**self._kw(coords=coords, bw=5.0, fixed=True, spherical=False, n_jobs=1)).fit()
        assert [(f['location_index'], f['step']) for f in results.failed_locations] == [(7, 'neighbourhood')]
        assert len(fake_automl.instances) == 29
        assert 7 not in results.location_original_indices

    def test_small_neighbourhood_warns(self, fake_automl):
        with pytest.warns(UserWarning, match='neighbourhood'):
            GALAX(**self._kw(bw=6, n_jobs=1, evaluation_mode='local_holdout')).fit()

    def test_ordinary_bandwidth_does_not_warn(self, fake_automl, recwarn):
        GALAX(**self._kw(bw=16, n_jobs=1, evaluation_mode='local_holdout')).fit()
        assert not [w for w in recwarn if 'neighbourhood' in str(w.message)]

    def test_too_few_points_for_automatic_search(self, fake_automl):
        with pytest.raises(ValueError, match='Cannot search bandwidths'):
            GALAX(**self._kw(n=15, n_jobs=1)).fit()

    def test_predictors_exceeding_points_for_automatic_search(self, fake_automl):
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match='Cannot search bandwidths'):
            GALAX(**self._kw(n=30, X=rng.normal(0, 1, (30, 40)), n_jobs=1)).fit()


class TestGALAXNewParams:
    """Validation, defaults, spherical override, weighted metrics."""

    def setup_method(self):
        rng = np.random.default_rng(0)
        self.coords = rng.uniform(2e5, 3e5, (10, 2))
        self.X = rng.normal(0, 1, (10, 3))
        self.y = rng.normal(0, 1, (10, 1))

    def _kw(self, **extra):
        return dict(coords=self.coords, y=self.y, X=self.X, **extra)

    def test_defaults(self):
        m = GALAX(**self._kw())
        assert m.evaluation_mode == 'gwr_automl'

    def test_invalid_evaluation_mode(self):
        with pytest.raises(ValueError):
            GALAX(**self._kw(evaluation_mode='bad'))

    def test_spherical_override(self):
        lonlat = np.column_stack([np.linspace(-79, -78, 10), np.linspace(42, 43, 10)])
        proj = self.coords
        assert GALAX(coords=lonlat, y=self.y, X=self.X).spherical is True
        assert GALAX(coords=proj, y=self.y, X=self.X).spherical is False
        assert GALAX(coords=lonlat, y=self.y, X=self.X, spherical=False).spherical is False
        assert GALAX(coords=lonlat, y=self.y, X=self.X, spherical=True).spherical is True

    def test_classification_metrics_use_weights(self):
        y_true = np.array([0, 0, 1, 1])
        p, r, f = GALAX._macro_prf(y_true, np.array([0, 0, 0, 0]), np.ones(4))
        assert np.isclose(p, 0.25)
        assert np.isclose(r, 0.5) and np.isclose(f, 1 / 3)
        p_bal, _, _ = GALAX._macro_prf(y_true, np.array([0, 1, 1, 1]), np.ones(4))
        p_imb, _, _ = GALAX._macro_prf(y_true, np.array([0, 1, 1, 1]), np.array([0.05, 0.05, 3.0, 3.0]))
        assert not np.isclose(p_bal, p_imb)


class TestLocalHoldoutSemantics:
    def _model(self, n=60, bw=20, task='regression'):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (n, 4))
        X[:, 0] = np.arange(n)
        coords = rng.uniform(2e5, 3e5, (n, 2))
        if task == 'classification':
            y = (np.arange(n) % 2)
            X[:, 0] = y
            X[:, 1] = np.arange(n)
        else:
            y = np.arange(n, dtype=float).reshape(-1, 1)
        return GALAX(coords=coords, y=y, X=X, bw=bw, task=task, n_jobs=1,
                     evaluation_mode='local_holdout'), n

    @pytest.mark.parametrize('i', [0, 5, 59])
    def test_trains_on_every_other_neighbour_with_its_weight(self, fake_automl, i):
        model, n = self._model()
        rec = model._process_location_holdout(i)
        assert sum(a.fit_calls for a in fake_automl.instances) == 1
        fit = fake_automl.instances[-1]
        weights = model._build_wi(i)
        expected = np.flatnonzero(weights > 0)
        expected = expected[expected != i]
        assert 0 < len(expected) < n - 1
        np.testing.assert_array_equal(fit.X_train, model.X[expected])
        np.testing.assert_array_equal(fit.sample_weight, weights[expected])
        assert rec['n_train'] == len(expected)
        assert len(fit.predict_inputs) > 2
        np.testing.assert_array_equal(fit.predict_inputs[0], model.X[expected])
        np.testing.assert_array_equal(fit.predict_inputs[1], model.X[i:i + 1])
        assert rec['focal_pred'] == model.X[i, 0] == i and rec['focal_true'] == model.y[i, 0]
        assert not any(key.startswith('test_') for key in rec) and 'n_test' not in rec

    def test_no_randomness(self, fake_automl):
        model, _ = self._model()
        model._process_location_holdout(7)
        ids1 = fake_automl.instances[-1].X_train[:, 0].copy()
        model._process_location_holdout(7)
        ids2 = fake_automl.instances[-1].X_train[:, 0]
        np.testing.assert_array_equal(ids1, ids2)

    def test_classification_records(self, fake_automl):
        model, _ = self._model(task='classification')
        rec = model._process_location_holdout(3)
        assert 3 not in fake_automl.instances[-1].X_train[:, 1]
        assert {'train_accuracy', 'train_precision', 'train_recall', 'train_f1'} <= set(rec)
        assert not any(key.startswith('test_') for key in rec)

    @pytest.mark.parametrize('task, keys', [
        ('regression', {'local_r2', 'local_rmse', 'train_r2', 'train_rmse'}),
        ('classification', {'local_accuracy', 'local_precision', 'local_recall', 'local_f1',
                            'train_accuracy', 'train_precision', 'train_recall', 'train_f1'})])
    def test_fit_routes_to_local_holdout(self, fake_automl, task, keys):
        from PyGALAX.results import LocalHoldoutResults
        model, n = self._model(task=task)
        res = model.fit()
        assert isinstance(res, LocalHoldoutResults)
        assert res.n_valid == n and len(fake_automl.instances) == n
        assert set(res.local_stats) == keys
        assert all(res.local_stats[k]['n'] == n for k in keys)

    @pytest.mark.slow
    def test_local_holdout_real_fit(self):
        rng = np.random.default_rng(0)
        n = 60
        coords = rng.uniform(2e5, 3e5, (n, 2))
        X = rng.normal(0, 1, (n, 4))
        y = X[:, 0] * 2 - X[:, 1] + rng.normal(0, 0.1, n)
        settings = {"time_budget": 5, "estimator_list": ['rf'], "task": 'regression',
                    "metric": 'r2', "seed": 42, "verbose": 0}
        from PyGALAX.results import LocalHoldoutResults
        res = GALAX(coords=coords, y=y.reshape(-1, 1), X=X, bw=40, automl_settings=settings,
                    n_jobs=4, evaluation_mode='local_holdout').fit()
        assert isinstance(res, LocalHoldoutResults)
        assert res.n_valid > 0
        assert np.isfinite(res.global_rmse)
        assert set(res.local_stats) == {'local_r2', 'local_rmse', 'train_r2', 'train_rmse'}
        assert np.isfinite(res.local_stats['local_r2']['mean'])


class TestPartialResults:
    def _kw(self, n=30, task='regression', **extra):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (n, 3))
        if task == 'classification':
            y = np.arange(n) % 2
            X[:, 0] = y
        else:
            y = rng.normal(0, 1, n)
        kw = dict(coords=rng.uniform(2e5, 3e5, (n, 2)), y=y, X=X, bw=16, task=task, n_jobs=1)
        kw.update(extra)
        return kw

    @staticmethod
    def _failing(FakeAutoML, monkeypatch, method, calls):
        original = getattr(FakeAutoML, method)
        counter = {'n': 0}

        def flaky(self, *args, **kwargs):
            if method == 'fit':
                counter['n'] += 1
                if counter['n'] in calls:
                    raise RuntimeError('boom')
            elif len(FakeAutoML.instances) in calls:
                raise RuntimeError('boom')
            return original(self, *args, **kwargs)
        monkeypatch.setattr(FakeAutoML, method, flaky)

    @pytest.mark.parametrize('task', ['regression', 'classification'])
    def test_fit_failure_keeps_other_locations(self, fake_automl, monkeypatch, task):
        self._failing(fake_automl, monkeypatch, 'fit', {3})
        kw = self._kw(task=task)
        with pytest.warns(UserWarning, match="1 of 30 locations failed \\(1 at 'fit'\\)"):
            results = GALAX(**kw).fit()
        assert results.failed_locations == [{'location_index': 2, 'failed': True, 'step': 'fit',
                                              'reason': 'RuntimeError: boom'}]
        kept = [i for i in range(30) if i != 2]
        assert results.location_original_indices == kept
        np.testing.assert_allclose(results.params.astype(float), kw['X'][kept, 0])
        assert results.n_attempted == 30 and results.n_successful == 29

    def test_prediction_failure_is_recorded(self, fake_automl, monkeypatch):
        self._failing(fake_automl, monkeypatch, 'predict', {5})
        with pytest.warns(UserWarning, match="at 'prediction'"):
            results = GALAX(**self._kw()).fit()
        assert [(f['location_index'], f['step']) for f in results.failed_locations] == [(4, 'prediction')]

    def test_all_locations_failing_raises(self, fake_automl, monkeypatch):
        self._failing(fake_automl, monkeypatch, 'fit', set(range(1, 31)))
        with pytest.raises(RuntimeError, match="All 30 locations failed"):
            GALAX(**self._kw()).fit()

    def test_shap_failure_keeps_prediction(self, fake_automl, monkeypatch):
        import shap

        def failing_explainer(*args, **kwargs):
            raise RuntimeError("explainer failed")
        monkeypatch.setattr(shap, 'Explainer', failing_explainer)
        kw = self._kw()
        with pytest.warns(UserWarning, match="SHAP failed at 30 locations"):
            results = GALAX(**kw).fit()
        assert results.failed_locations == [] and results.n_successful == 30
        np.testing.assert_allclose(results.params, kw['X'][:, 0])
        assert all(r['shap_error'] for r in results.results)
        assert all(s is None for s in results.raw_shap_values_neighbors)
        results.summary()

    @pytest.mark.parametrize('best', ['first_column', 'rf'])
    def test_model_without_inner_estimator_keeps_prediction(self, fake_automl, monkeypatch, best):
        original_init = fake_automl.__init__

        def ensemble_init(self):
            original_init(self)
            self.model = types.SimpleNamespace(predict=lambda X: np.asarray(X)[:, 0])
            self.best_estimator = best
        monkeypatch.setattr(fake_automl, '__init__', ensemble_init)
        kw = self._kw()
        results = GALAX(**kw).fit()
        assert all(r['shap_error'] is None for r in results.results)
        for r in results.results:
            values, X_neighbors = np.asarray(r['raw_shap_values_neighbors']), np.asarray(r['X_neighbors_values'])
            np.testing.assert_allclose(values[:, 0], X_neighbors[:, 0] - X_neighbors[:, 0].mean(), atol=1e-10)
            np.testing.assert_allclose(values[:, 1:], 0, atol=1e-10)
        assert results.failed_locations == [] and results.n_successful == 30
        np.testing.assert_allclose(results.params, kw['X'][:, 0])
        record = results.results[0]
        assert record['raw_estimator'] is record['model'].model

    def test_tree_name_without_a_readable_tree_uses_the_full_automl(self, fake_automl, monkeypatch):
        original_init = fake_automl.__init__

        def tree_init(self):
            original_init(self)
            self.best_estimator = 'rf'
        monkeypatch.setattr(fake_automl, '__init__', tree_init)
        results = GALAX(**self._kw()).fit()
        assert results.failed_locations == [] and all(r['shap_error'] is None for r in results.results)
        for r in results.results:
            values, X_neighbors = np.asarray(r['raw_shap_values_neighbors']), np.asarray(r['X_neighbors_values'])
            np.testing.assert_allclose(values[:, 0], X_neighbors[:, 0] - X_neighbors[:, 0].mean(), atol=1e-10)
            np.testing.assert_allclose(values[:, 1:], 0, atol=1e-10)

    @pytest.mark.parametrize('task', ['regression', 'classification'])
    @pytest.mark.parametrize('bad', [np.nan, np.inf])
    @pytest.mark.parametrize('mode', ['gwr_automl', 'local_holdout'])
    def test_non_finite_prediction_is_a_location_failure(self, fake_automl, monkeypatch, bad, mode, task):
        original = fake_automl.predict

        def bad_focal(self, X):
            out = np.asarray(original(self, X), dtype=float)
            if fake_automl.instances.index(self) == 2 and len(X) == 1:
                out = out.copy()
                out[-1] = bad
            return out
        monkeypatch.setattr(fake_automl, 'predict', bad_focal)
        with pytest.warns(UserWarning, match="1 of 30 locations failed \\(1 at 'prediction'\\)"):
            results = GALAX(**self._kw(task=task, evaluation_mode=mode)).fit()
        assert [f['location_index'] for f in results.failed_locations] == [2]
        if task == 'regression':
            assert np.isfinite(results.global_r2) and np.isfinite(results.global_rmse)
        else:
            assert results.global_accuracy == 1.0

    def test_string_labels_are_valid_predictions(self, fake_automl, monkeypatch):
        labels = np.array(['low', 'high'])
        monkeypatch.setattr(fake_automl, 'predict', lambda self, X: labels[np.asarray(X)[:, 0].astype(int)])
        kw = self._kw(task='classification')
        kw['y'] = labels[kw['y']]
        results = GALAX(**kw).fit()
        assert results.failed_locations == [] and results.global_accuracy == 1.0

    def test_successful_shap_values_are_kept(self, fake_automl):
        kw = self._kw()
        results = GALAX(**kw).fit()
        record = results.results[0]
        assert record['shap_error'] is None
        shap_values = np.asarray(record['raw_shap_values_neighbors'])
        X_neighbors = np.asarray(record['X_neighbors_values'])
        np.testing.assert_allclose(shap_values[:, 1:], 0, atol=1e-10)
        np.testing.assert_allclose(shap_values[:, 0], X_neighbors[:, 0] - X_neighbors[:, 0].mean(), atol=1e-10)

    def test_saved_record_holds_the_automl_and_failures(self, fake_automl, monkeypatch, tmp_path):
        from joblib import load
        self._failing(fake_automl, monkeypatch, 'fit', {1})
        with pytest.warns(UserWarning):
            results = GALAX(**self._kw()).fit()
        record = results.results[0]
        assert isinstance(record['model'], fake_automl)
        assert record['raw_estimator'] is record['model'].model.estimator
        path = tmp_path / 'results.joblib'
        results.save_results(str(path))
        saved = load(path)
        assert saved['failed_locations'] == results.failed_locations
        assert saved['successful_locations'] == 29
        assert [r['location_index'] for r in saved['location_results']] == list(range(1, 30))
        np.testing.assert_allclose(saved['predictions'], [r['prediction'] for r in saved['location_results']])

    def test_local_holdout_fit_failure_is_recorded(self, fake_automl, monkeypatch, tmp_path):
        from joblib import load
        self._failing(fake_automl, monkeypatch, 'fit', {3})
        with pytest.warns(UserWarning, match="1 of 30 locations failed"):
            results = GALAX(**self._kw(evaluation_mode='local_holdout')).fit()
        assert [(f['location_index'], f['step']) for f in results.failed_locations] == [(2, 'fit')]
        assert results.n_valid == 29 and 2 not in [r['location_index'] for r in results.results]
        path = tmp_path / 'holdout.joblib'
        results.save_results(str(path))
        assert load(path)['failed_locations'] == results.failed_locations

    @pytest.mark.parametrize('mode', ['gwr_automl', 'local_holdout'])
    def test_results_keep_their_settings_after_a_refit(self, fake_automl, tmp_path, capsys, mode):
        from joblib import load
        model = GALAX(**self._kw(evaluation_mode=mode))
        first = model.fit()
        model.bw, model.kernel = 20, 'gaussian'
        second = model.fit()
        capsys.readouterr()
        first.summary()
        out = capsys.readouterr().out
        assert 'Bandwidth: 16\n' in out and 'Kernel function: bisquare' in out
        first.save_results(str(tmp_path / 'first.joblib'))
        saved = load(tmp_path / 'first.joblib')
        assert (saved['bandwidth'], saved['kernel'], saved['fixed']) == (16, 'bisquare', False)
        assert (second.bw, second.kernel, second.bandwidth_source) == (20, 'gaussian', 'user')

    @pytest.mark.parametrize('mode', ['gwr_automl', 'local_holdout'])
    @pytest.mark.parametrize('names', [None, list, tuple, np.array, 'pandas Index'])
    def test_saved_variable_names(self, fake_automl, tmp_path, mode, names):
        import pandas as pd
        from joblib import load
        given = None if names is None else ['a', 'b', 'c']
        if names == 'pandas Index':
            given = pd.Index(given)
        elif names is not None:
            given = names(given)
        results = GALAX(**self._kw(evaluation_mode=mode, x_vars=given)).fit()
        path = tmp_path / 'results.joblib'
        results.save_results(str(path))
        saved = load(path)['x_variables']
        assert list(saved) == ([] if names is None else ['a', 'b', 'c'])

    def test_local_holdout_all_failing_raises(self, fake_automl, monkeypatch):
        self._failing(fake_automl, monkeypatch, 'fit', set(range(1, 31)))
        with pytest.raises(RuntimeError, match="All 30 locations failed"):
            GALAX(**self._kw(evaluation_mode='local_holdout')).fit()

    def test_local_holdout_small_neighbourhood_reason(self, fake_automl):
        kw = self._kw(n=30, bw=2, evaluation_mode='local_holdout')
        model = GALAX(**kw)
        assert all(np.count_nonzero(model._build_wi(i) > 0) == 2 for i in range(30))
        with pytest.raises(RuntimeError, match="'split': Only 1 neighbours besides the location; "
                                               "leave-one-out needs at least 2"):
            model.fit()
        assert fake_automl.instances == []

    def test_local_holdout_two_training_rows_are_enough(self, fake_automl):
        model = GALAX(**self._kw(n=30, bw=3, evaluation_mode='local_holdout'))
        assert all(np.count_nonzero(model._build_wi(i) > 0) == 3 for i in range(30))
        with pytest.warns(UserWarning, match='neighbourhood'):
            results = model.fit()
        assert results.failed_locations == [] and all(r['n_train'] == 2 for r in results.results)

    def test_global_precision_counts_never_predicted_class(self, fake_automl):
        kw = self._kw(task='classification')
        kw['X'][:, 0] = 0
        results = GALAX(**kw).fit()
        assert np.isclose(results.global_precision, 0.25)
        assert np.isclose(results.global_recall, 0.5)

    def test_version(self):
        import PyGALAX
        assert PyGALAX.__version__ == '0.9.0'


class _MeanAutoML:
    """Stand-in that predicts the weighted mean of its training targets."""
    instances = []

    def __init__(self):
        from conftest import FirstColumnEstimator
        self.model = types.SimpleNamespace(estimator=FirstColumnEstimator())
        self.best_estimator = 'mean'
        self.X_train = None
        _MeanAutoML.instances.append(self)

    def fit(self, X, y, sample_weight=None, **kwargs):
        self.X_train = np.asarray(X)
        self.mean = np.average(np.asarray(y, dtype=float), weights=sample_weight)

    def predict(self, X):
        return np.full(len(X), self.mean)


class TestHoldoutBandwidthSearch:
    """Under local_holdout the performance search scores pooled leave-one-out focal predictions."""

    @pytest.fixture
    def mean_automl(self, monkeypatch):
        _MeanAutoML.instances = []
        monkeypatch.setattr('PyGALAX.model.AutoML', _MeanAutoML)
        monkeypatch.setattr('PyGALAX.bandwidth.AutoML', _MeanAutoML)
        return _MeanAutoML

    def _kw(self, n=30, task='regression', seed=9, scale=10, **extra):
        rng = np.random.default_rng(seed)
        coords = rng.uniform(0, 100, (n, 2))
        X = np.column_stack([np.arange(n, dtype=float), rng.normal(0, 1, (n, 2))])
        if task == 'classification':
            y = np.arange(n) % 2
            X[:, 0] = y
        else:
            y = coords[:, 0] / scale + rng.normal(0, 1, n)
        kw = dict(coords=coords, y=y, X=X, task=task, n_jobs=1, spherical=False, evaluation_mode='local_holdout')
        kw.update(extra)
        return kw

    @staticmethod
    def _candidates(kw):
        from PyGALAX.bandwidth import bandwidth_candidates
        return bandwidth_candidates(kw['coords'], kw['X'].shape[1], fixed=kw.get('fixed', False), spherical=False,
                                    largest_count=len(kw['y']))

    def test_picks_highest_focal_r2_without_refitting(self, mean_automl, capsys):
        kw = self._kw(seed=4, scale=30)
        candidates = self._candidates(kw)
        r2, rmse = {}, {}
        for bw in candidates:
            fitted = GALAX(**dict(kw, bw=bw)).fit()
            r2[bw], rmse[bw] = fitted.global_r2, fitted.global_rmse
        expected = min(candidates, key=lambda bw: (-r2[bw], bw))
        assert expected == min(candidates, key=lambda bw: (rmse[bw], bw))
        mean_automl.instances = []
        capsys.readouterr()
        model = GALAX(**dict(kw, bw='performance'))
        results = model.fit()
        assert model.bw == expected and model.bandwidth_source == 'performance'
        assert np.isclose(results.global_r2, r2[expected])
        out = capsys.readouterr().out
        assert '- Optimization metric: leave-one-out focal R²' in out
        assert f'Bandwidth {expected}: leave-one-out focal R² {r2[expected]:.4f}, RMSE ' in out
        assert len(mean_automl.instances) == 30 * len(candidates)
        again = GALAX(**dict(kw, bw=expected)).fit()
        assert [r['focal_pred'] for r in results.results] == [r['focal_pred'] for r in again.results]
        assert results.local_stats == again.local_stats

    @pytest.mark.parametrize('task', ['regression', 'classification'])
    def test_same_choice_and_scores_as_the_gwr_automl_search(self, mean_automl, monkeypatch, capsys, task):
        from PyGALAX.bandwidth import search_bandwidth
        kw = self._kw(task=task, seed=4, scale=30)
        if task == 'classification':
            kw['y'] = (kw['coords'][:, 0] > 55).astype(int)
            monkeypatch.setattr(mean_automl, 'predict', lambda self, X: np.full(len(X), int(self.mean >= 0.5)))
        candidates = self._candidates(kw)
        model = GALAX(**dict(kw, bw='performance'))
        searched = search_bandwidth(model.X, model.y, model.coords, model.automl_settings, n_jobs=1, task=task, spherical=False)
        table = searched['bandwidth_search_result'].set_index('bandwidth')['score']
        accepted = table.index.tolist()
        assert len(accepted) >= 3
        mean_automl.instances = []
        capsys.readouterr()
        results = model.fit()
        out = capsys.readouterr().out
        assert model.bw == searched['best_bandwidth'] and results.bw == model.bw
        assert len(mean_automl.instances) == 30 * len(accepted)
        for bw in candidates:
            if bw not in accepted:
                assert f'Bandwidth {bw} rejected before training: ' in out
                continue
            fitted = GALAX(**dict(kw, bw=bw)).fit()
            score = fitted.global_accuracy if task == 'classification' else fitted.global_r2
            assert np.isclose(score, table[bw])
        score = results.global_accuracy if task == 'classification' else results.global_r2
        assert np.isclose(score, table.max())
        assert len(set(np.round(table.to_numpy(), 12))) > 1
        if task == 'classification':
            assert len(accepted) < len(candidates)

    def test_classification_ties_go_to_the_smallest_bandwidth(self, fake_automl):
        kw = self._kw(task='classification')
        model = GALAX(**dict(kw, bw='performance'))
        results = model.fit()
        assert results.global_accuracy == 1.0
        assert model.bw == self._candidates(kw)[0]

    def test_checked_split_is_the_trained_split(self, fake_automl, monkeypatch):
        calls = []
        real_split = GALAX._loo_split

        def counting_split(self, i, weights_i=None):
            calls.append(i)
            return real_split(self, i, weights_i)
        monkeypatch.setattr(GALAX, '_loo_split', counting_split)
        kw = self._kw(bw='performance')
        GALAX(**kw).fit()
        assert len(calls) == 30 * len(self._candidates(kw))

    def test_candidate_with_a_failed_location_is_rejected(self, fake_automl, monkeypatch, capsys):
        original = fake_automl.fit
        state = {'raised': False}

        def fail_once_at_smallest(self, X, y, sample_weight=None, **kwargs):
            if len(X) == 19 and not state['raised']:
                state['raised'] = True
                raise RuntimeError('boom')
            return original(self, X, y, sample_weight=sample_weight, **kwargs)
        monkeypatch.setattr(fake_automl, 'fit', fail_once_at_smallest)
        kw = self._kw(task='classification', bw='performance')
        candidates = self._candidates(kw)
        model = GALAX(**kw)
        results = model.fit()
        assert candidates[0] == 20 and model.bw == candidates[1]
        assert results.failed_locations == []
        assert 'Bandwidth 20 rejected: 1 locations failed' in capsys.readouterr().out

    def test_no_admissible_candidate_raises(self, fake_automl, monkeypatch):
        def always_fail(self, *args, **kwargs):
            raise RuntimeError('boom')
        monkeypatch.setattr(fake_automl, 'fit', always_fail)
        model = GALAX(**self._kw(bw='performance'))
        with pytest.raises(ValueError, match='held-out focal prediction at every location'):
            model.fit()
        assert model.bw == 'performance' and model.bandwidth_source is None

    def test_isa_route_fits_with_the_isa_bandwidth(self, fake_automl, monkeypatch, capsys):
        monkeypatch.setattr('PyGALAX.model.search_bw_lw_ISA', lambda **kwargs: (22, 0.1, 0.01))
        model = GALAX(**self._kw())
        results = model.fit()
        assert model.bw == 22 and model.bandwidth_source == 'isa'
        assert len(fake_automl.instances) == 30
        results.summary()
        out = capsys.readouterr().out
        assert '(pooled):' in out and 'out-of-sample' not in out and 'optimistic' not in out

    def test_fallback_after_isa_uses_the_holdout_search(self, mean_automl, monkeypatch):
        def no_isa(**kwargs):
            raise ValueError('ISA unavailable')
        monkeypatch.setattr('PyGALAX.model.search_bw_lw_ISA', no_isa)
        kw = self._kw()
        model = GALAX(**kw)
        model.fit()
        assert model.bandwidth_source == 'performance'
        assert len(mean_automl.instances) == 30 * len(self._candidates(kw))

    def test_wording_follows_the_bandwidth_source(self, fake_automl, capsys):
        GALAX(**self._kw(bw=22)).fit().summary()
        assert '(pooled, out-of-sample)' in capsys.readouterr().out
        model = GALAX(**self._kw(bw='performance'))
        model.fit().summary()
        out = capsys.readouterr().out
        assert '(pooled):' in out and 'out-of-sample' not in out and 'optimistic' not in out
        model.fit().summary()
        assert model.bandwidth_source == 'performance'
        out = capsys.readouterr().out
        assert '(pooled):' in out and 'out-of-sample' not in out and 'optimistic' not in out
        kw = self._kw(bw=22)
        kw['evaluation_mode'] = 'gwr_automl'
        GALAX(**kw).fit().summary()
        assert 'out-of-sample' not in capsys.readouterr().out

    def test_a_changed_bandwidth_after_selection_is_user_given(self, fake_automl, capsys):
        model = GALAX(**self._kw(bw='performance'))
        selected = model.fit()
        assert selected.bandwidth_source == 'performance'
        chosen = model.bw
        model.bw = chosen + 1
        model.fit().summary()
        assert model.bandwidth_source == 'user' and '(pooled, out-of-sample)' in capsys.readouterr().out
        model.bw = chosen
        model.fit()
        assert model.bandwidth_source == 'user'
        assert selected.bandwidth_source == 'performance' and selected.bw == chosen

    @pytest.mark.parametrize('bw', [np.int64(22), np.int32(22), np.float64(22.0), np.float32(22.0)])
    def test_numpy_bandwidth_counts_as_user_given(self, fake_automl, capsys, bw):
        plain = GALAX(**self._kw(bw=22)).fit()
        capsys.readouterr()
        model = GALAX(**self._kw(bw=bw))
        results = model.fit()
        results.summary()
        out = capsys.readouterr().out
        assert model.bandwidth_source == 'user'
        assert 'Using provided bandwidth: 22' in out and '(pooled, out-of-sample)' in out
        assert [r['focal_pred'] for r in results.results] == [r['focal_pred'] for r in plain.results]

    def test_gwr_automl_performance_search_uses_search_bandwidth(self, fake_automl, monkeypatch):
        import PyGALAX.model as module
        called = {}

        def fake_search(*args, **kwargs):
            called['yes'] = True
            return {'best_bandwidth': 22, 'metric': 'r2', 'bandwidth_search_result': None}
        monkeypatch.setattr(module, 'search_bandwidth', fake_search)
        kw = self._kw(bw='performance')
        kw['evaluation_mode'] = 'gwr_automl'
        model = GALAX(**kw)
        model.fit()
        assert called and model.bw == 22 and model.bandwidth_source == 'performance'


class _ShiftAutoML:
    instances = []

    def __init__(self):
        from conftest import FirstColumnEstimator
        self.model = types.SimpleNamespace(estimator=FirstColumnEstimator())
        self.best_estimator = 'shift'
        _ShiftAutoML.instances.append(self)

    def fit(self, X, y, sample_weight=None, **kwargs):
        self.shift = np.average(np.asarray(y, dtype=float).ravel(), weights=sample_weight)

    def predict(self, X):
        return np.asarray(X)[:, 0] + self.shift


class TestLocalHoldoutMetrics:
    @pytest.fixture
    def shift_automl(self, monkeypatch):
        _ShiftAutoML.instances = []
        monkeypatch.setattr('PyGALAX.model.AutoML', _ShiftAutoML)
        return _ShiftAutoML

    @staticmethod
    def _model(task, n=40, bw=15):
        rng = np.random.default_rng(5)
        coords = rng.uniform(0, 100, (n, 2))
        X = rng.normal(0, 1, (n, 3))
        if task == 'classification':
            y = rng.integers(0, 3, n)
            X[:, 0] = np.where(rng.random(n) < 0.7, y, (y + 1) % 3)
        else:
            y = X[:, 0] + rng.normal(0, 0.5, n)
        return GALAX(coords=coords, y=y, X=X, bw=bw, task=task, n_jobs=1, spherical=False,
                     evaluation_mode='local_holdout')

    @staticmethod
    def _train(model, i):
        w = model._build_wi(i)
        rows = np.flatnonzero(w > 0)
        return w, rows[rows != i]

    @staticmethod
    def _wr2(y, p, w):
        mean = np.sum(w * y) / np.sum(w)
        return 1 - np.sum(w * (y - p) ** 2) / np.sum(w * (y - mean) ** 2)

    @staticmethod
    def _wrmse(y, p, w):
        return np.sqrt(np.sum(w * (y - p) ** 2) / np.sum(w))

    @staticmethod
    def _macro_precision_recall(y_true, y_pred, w):
        precisions, recalls = [], []
        for c in np.unique(np.concatenate([y_true, y_pred])):
            hit = np.sum(w * ((y_pred == c) & (y_true == c)))
            predicted, actual = np.sum(w * (y_pred == c)), np.sum(w * (y_true == c))
            precisions.append(hit / predicted if predicted > 0 else 0.0)
            if actual > 0:
                recalls.append(hit / actual)
        return np.mean(precisions), np.mean(recalls)

    def test_regression(self, shift_automl):
        model = self._model('regression')
        n, y = len(model.y), model.y.ravel()
        shift = {j: np.average(y[t], weights=w[t]) for j, (w, t) in ((j, self._train(model, j)) for j in range(n))}
        pred = np.array([model.X[j, 0] + shift[j] for j in range(n)])
        results = model.fit()
        rec = {r['location_index']: r for r in results.results}
        np.testing.assert_allclose([rec[j]['focal_pred'] for j in range(n)], pred)
        centre_differs = False
        for i in range(n):
            w = model._build_wi(i)
            nb = np.flatnonzero(w > 0)
            assert np.isclose(rec[i]['local_metric'], self._wr2(y[nb], pred[nb], w[nb]))
            assert np.isclose(rec[i]['local_rmse'], self._wrmse(y[nb], pred[nb], w[nb]))
            centre = model.X[nb, 0] + shift[i]
            centre_differs |= not np.isclose(rec[i]['local_metric'], self._wr2(y[nb], centre, w[nb]))
            w, t = self._train(model, i)
            assert rec[i]['n_train'] == len(t)
            assert np.isclose(rec[i]['train_r2'], self._wr2(y[t], model.X[t, 0] + shift[i], w[t]))
            assert np.isclose(rec[i]['train_rmse'], self._wrmse(y[t], model.X[t, 0] + shift[i], w[t]))
        assert centre_differs
        for name, key in (('local_r2', 'local_metric'), ('local_rmse', 'local_rmse'), ('train_r2', 'train_r2'),
                          ('train_rmse', 'train_rmse')):
            values = [rec[i][key] for i in range(n)]
            assert results.local_stats[name]['n'] == n
            assert np.isclose(results.local_stats[name]['mean'], np.mean(values))
            assert np.isclose(results.local_stats[name]['std'], np.std(values))
        assert np.isclose(results.global_r2, 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
        assert np.isclose(results.global_rmse, np.sqrt(np.mean((y - pred) ** 2)))

    def test_failed_neighbours_are_left_out(self, shift_automl, monkeypatch):
        model = self._model('regression')
        y = model.y.ravel()
        real_fit, calls = _ShiftAutoML.fit, {'n': 0}

        def fit(self, X, y, sample_weight=None, **kwargs):
            calls['n'] += 1
            if calls['n'] == 4:
                raise RuntimeError('boom')
            return real_fit(self, X, y, sample_weight=sample_weight, **kwargs)
        monkeypatch.setattr(_ShiftAutoML, 'fit', fit)
        with pytest.warns(UserWarning, match="1 of 40 locations failed"):
            results = model.fit()
        assert [f['location_index'] for f in results.failed_locations] == [3]
        rec = {r['location_index']: r for r in results.results}
        pred = {j: r['focal_pred'] for j, r in rec.items()}
        touched = 0
        for i in rec:
            w = model._build_wi(i)
            nb = np.array([j for j in np.flatnonzero(w > 0) if j != 3])
            touched += w[3] > 0
            p = np.array([pred[j] for j in nb])
            assert np.isclose(rec[i]['local_metric'], self._wr2(y[nb], p, w[nb]))
            assert np.isclose(rec[i]['local_rmse'], self._wrmse(y[nb], p, w[nb]))
        assert touched > 0

    def test_classification(self, fake_automl):
        from sklearn.metrics import f1_score
        model = self._model('classification')
        n, y = len(model.y), model.y
        results = model.fit()
        rec = {r['location_index']: r for r in results.results}
        pred = model.X[:, 0]
        np.testing.assert_array_equal([rec[j]['focal_pred'] for j in range(n)], pred)
        for i in range(n):
            w = model._build_wi(i)
            nb = np.flatnonzero(w > 0)
            yt, yp, ww = y[nb], pred[nb], w[nb]
            assert np.isclose(rec[i]['local_metric'], np.sum(ww * (yt == yp)) / np.sum(ww))
            precision, recall = self._macro_precision_recall(yt, yp, ww)
            assert np.isclose(rec[i]['precision'], precision) and np.isclose(rec[i]['recall'], recall)
            labels = np.unique(np.concatenate([yt, yp]))
            f1 = np.nanmean(f1_score(yt, yp, labels=labels, average=None, sample_weight=ww, zero_division=np.nan))
            assert np.isclose(rec[i]['f1'], f1)
            w, t = self._train(model, i)
            yt, yp, ww = y[t], pred[t], w[t]
            assert np.isclose(rec[i]['train_accuracy'], np.sum(ww * (yt == yp)) / np.sum(ww))
            precision, recall = self._macro_precision_recall(yt, yp, ww)
            assert np.isclose(rec[i]['train_precision'], precision) and np.isclose(rec[i]['train_recall'], recall)
        expected = {'local_accuracy': 'local_metric', 'local_precision': 'precision', 'local_recall': 'recall',
                    'local_f1': 'f1', 'train_accuracy': 'train_accuracy', 'train_precision': 'train_precision',
                    'train_recall': 'train_recall', 'train_f1': 'train_f1'}
        assert set(results.local_stats) == set(expected)
        for name, key in expected.items():
            assert np.isclose(results.local_stats[name]['mean'], np.mean([rec[i][key] for i in range(n)]))
        assert np.isclose(results.global_accuracy, np.mean(pred == y))

    @pytest.mark.parametrize('task', ['regression', 'classification'])
    def test_summary_and_saved_results(self, fake_automl, capsys, tmp_path, task):
        from joblib import load
        results = self._model(task).fit()
        capsys.readouterr()
        results.summary()
        out = capsys.readouterr().out
        assert "Evaluation mode: local_holdout\n" in out
        first = 'R²' if task == 'regression' else 'accuracy'
        assert f"\nLocal {first} (valid: " in out
        assert f"\nLocal train {first} (valid: " in out
        path = tmp_path / 'holdout.joblib'
        results.save_results(str(path))
        saved = load(path)
        assert saved['evaluation_mode'] == 'local_holdout'
        assert saved['local_stats'] == results.local_stats
        assert [r['local_metric'] for r in saved['location_results']] == [r['local_metric'] for r in results.results]


class TestConstantTargetR2:
    def _model(self, mode, perfect, n=30):
        rng = np.random.default_rng(3)
        X = rng.normal(0, 1, (n, 3))
        y = np.full(n, 3.0)
        X[:, 0] = 3.0 if perfect else 3.0 + rng.normal(0, 1, n)
        return GALAX(coords=rng.uniform(0, 100, (n, 2)), y=y, X=X, bw=12, task='regression', n_jobs=1,
                     spherical=False, evaluation_mode=mode)

    def test_target_varies(self):
        from PyGALAX.results import _target_varies
        y = np.full(7, 3.0)
        w = np.array([0.9, 0.31, 0.77, 0.05, 0.6, 0.42, 0.13])
        assert np.sum(w * y) / np.sum(w) != 3.0
        assert not _target_varies(y, w) and not _target_varies(y) and not _target_varies([5.0])
        assert not _target_varies([3, 3, 4], [1, 1, 0]) and _target_varies([3, 3, 4], [1, 1, 0.1])

    @pytest.mark.parametrize('perfect', [True, False])
    def test_gwr_automl(self, fake_automl, perfect):
        model = self._model('gwr_automl', perfect)
        results = model.fit()
        assert results.n_successful == 30
        assert np.isnan(results.local_metrics).all() and np.isnan(results.global_r2)
        assert np.isfinite(results.local_rmse).all() and (results.local_rmse == 0).all() == perfect
        weights = [model._build_wi(i) for i in range(30)]
        assert any(np.sum(w * model.y) / np.sum(w) != 3.0 for w in weights)

    @pytest.mark.parametrize('perfect', [True, False])
    def test_local_holdout(self, fake_automl, perfect):
        results = self._model('local_holdout', perfect).fit()
        assert results.n_valid == 30
        for key, name in (('train_r2', 'train_r2'), ('local_metric', 'local_r2')):
            assert all(np.isnan(r[key]) for r in results.results)
            assert results.local_stats[name]['n'] == 0
        assert results.local_stats['local_rmse']['n'] == 30
        assert (results.local_stats['local_rmse']['max'] == 0) == perfect
        assert np.isnan(results.global_r2) and np.isfinite(results.global_rmse)
        assert (results.global_rmse == 0) == perfect

    @pytest.mark.parametrize('bad', [np.nan, np.inf])
    @pytest.mark.parametrize('mode, call, row', [('local_holdout', 1, 0), ('local_holdout', 1, -1),
                                                 ('local_holdout', 2, 0), ('gwr_automl', 1, 0),
                                                 ('gwr_automl', 2, -1)])
    def test_non_finite_prediction_is_still_a_location_failure(self, fake_automl, monkeypatch, mode, call, row, bad):
        original = fake_automl.predict
        calls = {}

        def bad_prediction(self, X):
            out = np.asarray(original(self, X), dtype=float)
            if fake_automl.instances.index(self) == 2:
                calls[id(self)] = calls.get(id(self), 0) + 1
                if calls[id(self)] == call:
                    out = out.copy()
                    out[row] = bad
            return out
        monkeypatch.setattr(fake_automl, 'predict', bad_prediction)
        with pytest.warns(UserWarning, match="1 of 30 locations failed \\(1 at 'prediction'\\)"):
            results = self._model(mode, perfect=True).fit()
        assert [f['location_index'] for f in results.failed_locations] == [2]
        assert 'non-finite' in results.failed_locations[0]['reason']
        assert len(results.results) == 29 and np.isnan(results.global_r2)
        assert results.global_rmse == 0


class TestLocalMetricsGWR:
    @staticmethod
    def _shifted_fake(fake_automl, monkeypatch, task):
        real_fit = fake_automl.fit

        def fit(self, X, y, sample_weight=None, **kwargs):
            real_fit(self, X, y, sample_weight=sample_weight, **kwargs)
            self.shift = float(np.mean(np.asarray(y, dtype=float)))

        def predict(self, X):
            column = np.asarray(X)[:, 0]
            return (column + (self.shift > 0.5)) % 2 if task == 'classification' else column + self.shift
        monkeypatch.setattr(fake_automl, 'fit', fit)
        monkeypatch.setattr(fake_automl, 'predict', predict)

    @staticmethod
    def _data(task, n=30):
        rng = np.random.default_rng(12)
        coords = np.column_stack([np.arange(n) * 1000.0 + 2e5, np.full(n, 3e5)])
        if task == 'classification':
            y = (rng.random(n) < np.linspace(0.2, 0.8, n)).astype(int)
            X = np.column_stack([np.where(rng.random(n) < 0.8, y, 1 - y), rng.normal(0, 1, (n, 2))])
        else:
            X = rng.normal(0, 1, (n, 3))
            y = X[:, 0] + np.linspace(0, 3, n) + rng.normal(0, 0.5, n)
        return dict(coords=coords, y=y, X=X, bw=10, task=task, n_jobs=1, spherical=False)

    @staticmethod
    def _expected(model, results, i, task):
        from sklearn.metrics import precision_score, recall_score, f1_score
        own = dict(zip(results.location_original_indices, results.params))
        w_all = model._build_wi(i)
        nb = [j for j in np.where(w_all > 0)[0] if j in own]
        w, y_true, y_pred = w_all[nb], np.ravel(model.y)[nb], np.array([own[j] for j in nb])
        if task == 'classification':
            labels = np.unique(np.concatenate([y_true, y_pred]))
            kw = dict(average=None, labels=labels, sample_weight=w)
            return {'local_metric': np.sum(w * (y_true == y_pred)) / np.sum(w),
                    'precision': np.nanmean(precision_score(y_true, y_pred, zero_division=0, **kw)),
                    'recall': np.nanmean(recall_score(y_true, y_pred, zero_division=np.nan, **kw)),
                    'f1': np.nanmean(f1_score(y_true, y_pred, zero_division=np.nan, **kw))}
        mean = np.sum(w * y_true) / np.sum(w)
        rss = np.sum(w * (y_true - y_pred) ** 2)
        return {'local_metric': 1 - rss / np.sum(w * (y_true - mean) ** 2), 'local_rmse': np.sqrt(rss / np.sum(w))}

    @pytest.mark.parametrize('task', ['regression', 'classification'])
    def test_neighbours_own_predictions_weighted_by_the_location(self, fake_automl, monkeypatch, task):
        self._shifted_fake(fake_automl, monkeypatch, task)
        model = GALAX(**self._data(task))
        results = model.fit()
        assert results.failed_locations == []
        for record in results.results:
            for key, value in self._expected(model, results, record['location_index'], task).items():
                assert np.isclose(record[key], value), (record['location_index'], key)

    def test_failed_neighbours_are_left_out(self, fake_automl, monkeypatch):
        self._shifted_fake(fake_automl, monkeypatch, 'regression')
        shifted_fit = fake_automl.fit

        def fit(self, X, y, sample_weight=None, **kwargs):
            if len(fake_automl.instances) == 6:
                raise RuntimeError("boom")
            return shifted_fit(self, X, y, sample_weight=sample_weight, **kwargs)
        monkeypatch.setattr(fake_automl, 'fit', fit)
        model = GALAX(**self._data('regression'))
        with pytest.warns(UserWarning, match="1 of 30 locations failed"):
            results = model.fit()
        assert [f['location_index'] for f in results.failed_locations] == [5]
        neighbours_of_5 = 0
        for record in results.results:
            i = record['location_index']
            neighbours_of_5 += model._build_wi(i)[5] > 0
            for key, value in self._expected(model, results, i, 'regression').items():
                assert np.isclose(record[key], value), (i, key)
        assert neighbours_of_5 > 0

    @pytest.mark.parametrize('task', ['regression', 'classification'])
    def test_metric_error_keeps_the_location(self, fake_automl, monkeypatch, capsys, task):
        self._shifted_fake(fake_automl, monkeypatch, task)
        original = GALAX._add_local_metrics

        def add_local_metrics(self, records):
            build_wi = self._build_wi

            def failing_build_wi(i):
                if i == 7:
                    raise RuntimeError("boom")
                return build_wi(i)
            self._build_wi = failing_build_wi
            try:
                original(self, records)
            finally:
                del self._build_wi
        monkeypatch.setattr(GALAX, '_add_local_metrics', add_local_metrics)
        model = GALAX(**self._data(task))
        with pytest.warns(UserWarning, match="Local metrics failed at 1 locations"):
            results = model.fit()
        assert results.failed_locations == [] and results.n_successful == 30
        record = next(r for r in results.results if r['location_index'] == 7)
        assert record['metric_error'] == "RuntimeError: boom"
        assert record['prediction'] is not None and record['raw_shap_values_neighbors'] is not None
        keys = ['local_metric', 'precision', 'recall', 'f1'] if task == 'classification' else ['local_metric', 'local_rmse']
        assert all(np.isnan(record[key]) for key in keys)
        for other in results.results:
            if other['location_index'] != 7:
                assert 'metric_error' not in other
                for key, value in self._expected(model, results, other['location_index'], task).items():
                    assert np.isclose(other[key], value), (other['location_index'], key)
        capsys.readouterr()
        results.summary()
        out = capsys.readouterr().out
        assert "Local metrics failed at 1 locations" in out and "nan" not in out and "Undefined" not in out

    def test_classification_summary_prints_local_accuracy(self, fake_automl, monkeypatch, capsys):
        self._shifted_fake(fake_automl, monkeypatch, 'classification')
        results = GALAX(**self._data('classification')).fit()
        capsys.readouterr()
        results.summary()
        out = capsys.readouterr().out
        assert f"Local Accuracy Statistics:\n  - Mean: {np.mean(results.local_metrics):.4f}" in out


class TestGroupLabels:
    @staticmethod
    def _kw(**extra):
        rng = np.random.default_rng(3)
        n = 30
        X = rng.normal(0, 1, (n, 3))
        kw = dict(coords=np.column_stack([np.arange(n) * 1000.0 + 2e5, np.full(n, 3e5)]), y=X[:, 0], X=X, bw=12,
                  n_jobs=1, spherical=False, automl_settings={'groups': np.arange(n) + 100, 'split_type': 'group'})
        kw.update(extra)
        return kw

    @pytest.mark.parametrize('bw', [12, 'performance'])
    @pytest.mark.parametrize('mode', ['gwr_automl', 'local_holdout'])
    def test_each_fit_gets_the_labels_of_its_rows(self, fake_automl, monkeypatch, mode, bw):
        seen = []
        real_fit = fake_automl.fit

        def fit(self, X, y, sample_weight=None, **kwargs):
            seen.append((np.asarray(X).copy(), np.asarray(kwargs['groups'])))
            return real_fit(self, X, y, sample_weight=sample_weight, **kwargs)
        monkeypatch.setattr(fake_automl, 'fit', fit)
        kw = self._kw(evaluation_mode=mode, bw=bw)
        GALAX(**kw).fit()
        assert len(seen) > (30 if bw == 'performance' else 29)
        for X_fit, groups in seen:
            np.testing.assert_array_equal(X_fit, kw['X'][groups - 100])
        np.testing.assert_array_equal(kw['automl_settings']['groups'], np.arange(30) + 100)

    @pytest.mark.parametrize('groups', [np.arange(29), np.zeros((30, 1)), [5, 10, 15]])
    def test_groups_need_one_label_per_observation(self, groups):
        with pytest.raises(ValueError, match='one group label per observation'):
            GALAX(**self._kw(automl_settings={'groups': groups}))


class TestSearchMetricLabel:
    @pytest.mark.parametrize('task', ['regression', 'classification'])
    def test_prints_leave_one_out_metric(self, fake_automl, capsys, task):
        n = 30
        y = np.arange(n) % 2
        X = np.column_stack([y, np.random.default_rng(11).normal(0, 1, (n, 2))])
        model = GALAX(coords=np.column_stack([np.arange(n) * 1000.0 + 2e5, np.full(n, 3e5)]),
                      y=y.astype(float) if task == 'regression' else y, X=X, bw='performance', task=task, n_jobs=1, spherical=False)
        model.fit()
        label = 'accuracy' if task == 'classification' else 'R²'
        assert f'- Optimization metric: leave-one-out focal {label}' in capsys.readouterr().out


class TestShapUnits:
    @staticmethod
    def _three_classes(n=30, bw=12):
        idx = np.arange(n)
        y = np.where(idx < 20, idx % 2, 2)
        X = np.column_stack([y, np.random.default_rng(1).normal(0, 1, (n, 2))])
        return dict(coords=np.column_stack([idx * 1000.0 + 2e5, np.full(n, 3e5)]), y=y, X=X, bw=bw,
                    task='classification', n_jobs=1, spherical=False)

    def test_classification_values_are_probabilities_in_one_class_order(self, fake_automl):
        kw = self._three_classes()
        results = GALAX(**kw).fit()
        assert results.failed_locations == []
        for record in (results.results[0], results.results[29]):
            values = np.asarray(record['raw_shap_values_neighbors'])
            X_neighbors = np.asarray(record['X_neighbors_values'])
            background = np.asarray(record['shap_background'])
            assert record['shap_classes'] == [0, 1, 2]
            assert values.shape == X_neighbors.shape + (3,)

            def proba(rows):
                return (rows[:, [0]] == np.array([[0, 1, 2]])).astype(float)
            np.testing.assert_allclose(values.sum(axis=1), proba(X_neighbors) - proba(background).mean(axis=0), atol=1e-10)
            np.testing.assert_allclose(values[:, 1:, :], 0, atol=1e-10)
        first = results.results[0]
        assert first['shap_class_present'] == [True, True, False]
        assert np.all(np.asarray(first['raw_shap_values_neighbors'])[:, :, 2] == 0)
        assert results.results[29]['shap_class_present'] == [True, True, True]

    def test_classification_explains_250_features(self, fake_automl):
        n = 20
        idx = np.arange(n)
        y = idx % 3
        X = np.column_stack([y, np.random.default_rng(7).normal(0, 1, (n, 249))])
        results = GALAX(coords=np.column_stack([idx * 1000.0 + 2e5, np.full(n, 3e5)]), y=y, X=X, bw=10,
                        task='classification', n_jobs=1, spherical=False).fit()
        assert results.failed_locations == []
        record = results.results[0]
        assert record['shap_error'] is None
        values = np.asarray(record['raw_shap_values_neighbors'])
        X_neighbors = np.asarray(record['X_neighbors_values'])
        background = np.asarray(record['shap_background'])
        assert values.shape == (10, 250, 3)

        def proba(rows):
            return (rows[:, [0]] == np.array([[0, 1, 2]])).astype(float)
        np.testing.assert_allclose(values.sum(axis=1), proba(X_neighbors) - proba(background).mean(axis=0), atol=1e-10)

    @pytest.mark.parametrize('n_features', [10, 250])
    def test_regression_non_tree_explains_many_features(self, fake_automl, n_features):
        n = 20
        rng = np.random.default_rng(8)
        X = rng.normal(0, 1, (n, n_features))
        results = GALAX(coords=np.column_stack([np.arange(n) * 1000.0 + 2e5, np.full(n, 3e5)]), y=X[:, 0], X=X,
                        bw=10, n_jobs=1, spherical=False).fit()
        assert results.failed_locations == []
        for record in results.results:
            assert record['shap_error'] is None
            values = np.asarray(record['raw_shap_values_neighbors'])
            X_neighbors = np.asarray(record['X_neighbors_values'])
            assert values.shape == X_neighbors.shape and X_neighbors.shape[1] == n_features
            np.testing.assert_allclose(values.sum(axis=1), X_neighbors[:, 0] - X_neighbors[:, 0].mean(), atol=1e-10)

    @pytest.mark.parametrize('n_features', [3, 12])
    def test_regression_non_tree_counts_only_equal_values_as_unchanged(self, fake_automl, n_features):
        n = 20
        X = np.random.default_rng(9).normal(0, 1, (n, n_features))
        X[:, 0] += 1e9
        results = GALAX(coords=np.column_stack([np.arange(n) * 1000.0 + 2e5, np.full(n, 3e5)]), y=X[:, 0], X=X,
                        bw=10, n_jobs=1, spherical=False).fit()
        assert results.failed_locations == []
        for record in results.results:
            assert record['shap_error'] is None
            values = np.asarray(record['raw_shap_values_neighbors'])
            X_neighbors = np.asarray(record['X_neighbors_values'])
            np.testing.assert_allclose(values.sum(axis=1), X_neighbors[:, 0] - X_neighbors[:, 0].mean(), atol=1e-5)

    def test_regression_non_tree_shap_is_reproducible(self, fake_automl, monkeypatch):
        monkeypatch.setattr(fake_automl, 'predict', lambda self, X: np.asarray(X)[:, 0] * np.asarray(X)[:, 1] * np.asarray(X)[:, 2])
        n = 20
        X = np.random.default_rng(10).normal(0, 1, (n, 12))
        kw = dict(coords=np.column_stack([np.arange(n) * 1000.0 + 2e5, np.full(n, 3e5)]), y=X[:, 0], X=X, bw=10,
                  n_jobs=1, spherical=False)
        first, second = (GALAX(**kw)._process_location(0) for _ in range(2))
        assert first['shap_error'] is None
        np.testing.assert_array_equal(first['raw_shap_values_neighbors'], second['raw_shap_values_neighbors'])

    def test_masker_treats_only_equal_values_as_unchanged(self):
        import shap
        from PyGALAX.model import _ExactIndependent
        rng = np.random.default_rng(6)
        X = rng.normal(0, 1, (20, 3))
        X[:10, 0] = 1.0
        X[10:, 0] = 1.0 + 1e-7

        def proba(Z):
            high = (np.asarray(Z)[:, 0] > 1.0 + 5e-8).astype(float)
            return np.column_stack([1 - high, high])
        expected = proba(X) - proba(X).mean(axis=0)
        assert not np.array_equal(shap.maskers.Independent(X).invariants(X[0]), _ExactIndependent(X).invariants(X[0]))
        values = shap.explainers.Permutation(proba, _ExactIndependent(X), seed=0)(X, silent=True).values
        np.testing.assert_allclose(values.sum(axis=1), expected, atol=1e-12)
        loose = shap.explainers.Permutation(proba, shap.maskers.Independent(X), seed=0)(X, silent=True).values
        assert np.abs(loose.sum(axis=1) - expected).max() > 0.1

    def test_classification_without_probabilities_keeps_the_prediction(self, fake_automl, monkeypatch):
        def no_proba(self, X):
            raise AttributeError("this estimator has no predict_proba")
        monkeypatch.setattr(fake_automl, 'predict_proba', no_proba)
        with pytest.warns(UserWarning, match="SHAP failed at 30 locations"):
            results = GALAX(**self._three_classes()).fit()
        assert results.failed_locations == [] and results.global_accuracy == 1.0
        assert all('predict_proba' in r['shap_error'] for r in results.results)
        assert all('shap_classes' not in r for r in results.results)

    def test_regression_explains_the_full_automl(self, fake_automl, monkeypatch):
        original_init = fake_automl.__init__

        def init(self):
            original_init(self)
            self.model = types.SimpleNamespace(estimator=types.SimpleNamespace(predict=lambda X: np.asarray(X)[:, 1]))
        monkeypatch.setattr(fake_automl, '__init__', init)
        rng = np.random.default_rng(2)
        X = rng.normal(0, 1, (30, 3))
        results = GALAX(coords=rng.uniform(2e5, 3e5, (30, 2)), y=X[:, 0], X=X, bw=12, n_jobs=1).fit()
        values = np.asarray(results.results[0]['raw_shap_values_neighbors'])
        X_neighbors = np.asarray(results.results[0]['X_neighbors_values'])
        np.testing.assert_allclose(values[:, 0], X_neighbors[:, 0] - X_neighbors[:, 0].mean(), atol=1e-10)
        np.testing.assert_allclose(values[:, 1:], 0, atol=1e-10)

    @pytest.mark.slow
    def test_real_xgboost_classification_gives_probabilities(self):
        n = 60
        idx = np.arange(n)
        y = np.where(idx < 20, idx % 2, np.where(idx < 40, idx % 3, 1 + idx % 2))
        rng = np.random.default_rng(3)
        X = np.column_stack([y + rng.normal(0, 0.5, n), rng.normal(0, 1, (n, 2))])
        settings = {"time_budget": -1, "max_iter": 3, "learner_selector": 'roundrobin', "sample": False,
                    "estimator_list": ['xgboost'], "seed": 42, "verbose": 0}
        results = GALAX(coords=np.column_stack([idx * 1000.0 + 2e5, np.full(n, 3e5)]), y=y, X=X, bw=20,
                        task='classification', automl_settings=settings, n_jobs=4, spherical=False).fit()
        checked = 0
        for record in results.results:
            if record['shap_error'] is not None:
                continue
            values = np.asarray(record['raw_shap_values_neighbors'])
            X_neighbors = np.asarray(record['X_neighbors_values'])
            model, present = record['model'], np.asarray(record['shap_class_present'])

            def proba(rows):
                full = np.zeros((len(rows), 3))
                full[:, present] = model.predict_proba(rows)
                return full
            expected = proba(X_neighbors) - proba(np.asarray(record['shap_background'])).mean(axis=0)
            np.testing.assert_allclose(values.sum(axis=1), expected, atol=1e-6)
            checked += 1
        assert checked >= 50
        assert results.results[0]['shap_class_present'] == [True, True, False]



class TestLocalHoldoutSHAP:
    """local_holdout explains each location's leave-one-out model at all its neighbours."""

    @staticmethod
    def _data(n=30, task='regression'):
        rng = np.random.default_rng(1)
        coords = rng.uniform(2e5, 3e5, (n, 2))
        X = rng.normal(0, 1, (n, 3))
        if task == 'classification':
            y = (np.arange(n) % 2)
            X[:, 0] = y
            return coords, y, X
        X[:, 0] = np.arange(n)
        return coords, np.arange(n, dtype=float), X

    def test_regression_explains_every_neighbour_with_the_training_rows_as_background(self, fake_automl):
        coords, y, X = self._data()
        model = GALAX(coords=coords, y=y, X=X, bw=12, n_jobs=1, evaluation_mode='local_holdout', spherical=False)
        results = model.fit()
        assert results.n_valid == 30 and results.failed_locations == []
        for k, r in enumerate(results.results):
            i = r['location_index']
            nb = np.flatnonzero(model._build_wi(i) > 0)
            np.testing.assert_array_equal(r['neighbor_indices'], nb)
            assert nb[r['focal_row']] == i and results.focal_rows[k] == r['focal_row']
            np.testing.assert_array_equal(r['X_neighbors_values'], X[nb])
            np.testing.assert_array_equal(r['weights_neighbors'], model._build_wi(i)[nb])
            assert r['model'].predict(X[i:i + 1])[0] == r['focal_pred']
            assert r['shap_error'] is None
            values = np.asarray(r['raw_shap_values_neighbors'])
            assert values.shape == (len(nb), 3)
            train = nb[nb != i]
            np.testing.assert_allclose(values[:, 0], X[nb, 0] - X[train, 0].mean(), atol=1e-9)
            np.testing.assert_allclose(values[:, 1:], 0, atol=1e-9)
        assert len(results.raw_shap_values_neighbors) == 30

    def test_class_seen_only_at_the_location_gets_zero_shap(self, fake_automl, monkeypatch):
        class Classifier(fake_automl):
            def predict_proba(self, X):
                proba = (np.asarray(X)[:, 0][:, None] == self.classes_[None, :]).astype(float)
                proba[proba.sum(axis=1) == 0] = 1.0 / len(self.classes_)
                return proba

            def predict(self, X):
                return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

        monkeypatch.setattr('PyGALAX.model.AutoML', Classifier)
        coords, y, X = self._data(task='classification')
        y = y.copy()
        y[0] = 2
        X[0, 0] = 2
        results = GALAX(coords=coords, y=y, X=X, bw=12, task='classification', n_jobs=1,
                        evaluation_mode='local_holdout', spherical=False).fit()
        r = results.results[0]
        assert r['location_index'] == 0 and r['shap_error'] is None
        assert r['shap_classes'] == [0, 1, 2] and r['shap_class_present'] == [True, True, False]
        values = np.asarray(r['raw_shap_values_neighbors'])
        assert values.shape == (len(r['neighbor_indices']), 3, 3)
        assert np.all(values[:, :, 2] == 0)
        nb = np.asarray(r['neighbor_indices'])
        np.testing.assert_array_equal(r['shap_background'], X[np.delete(nb, r['focal_row'])])

    def test_performance_search_explains_the_winner_without_refit(self, fake_automl):
        coords, y, X = self._data()
        y = y + np.random.default_rng(2).normal(0, 3, 30)
        model = GALAX(coords=coords, y=y, X=X, bw='performance', n_jobs=1, evaluation_mode='local_holdout', spherical=False)
        results = model.fit()
        n_fits = sum(a.fit_calls for a in fake_automl.instances)
        assert n_fits % 30 == 0 and n_fits >= 60
        assert results.bw == model.bw and results.n_valid == 30
        for r in results.results:
            assert r['shap_error'] is None and r['raw_shap_values_neighbors'] is not None
            assert r['model'].predict(X[r['location_index']:r['location_index'] + 1])[0] == r['focal_pred']
            nb = np.flatnonzero(model._build_wi(r['location_index']) > 0)
            np.testing.assert_array_equal(r['neighbor_indices'], nb)

    def test_shap_failure_keeps_predictions_and_metrics(self, fake_automl, monkeypatch):
        coords, y, X = self._data()

        def broken(self, i, automl, X_explain, X_background):
            return None, 'RuntimeError: broken', {}
        monkeypatch.setattr(GALAX, '_explain', broken)
        with pytest.warns(UserWarning, match='SHAP failed at 30 locations'):
            results = GALAX(coords=coords, y=y, X=X, bw=12, n_jobs=1, evaluation_mode='local_holdout', spherical=False).fit()
        assert results.n_valid == 30 and np.isfinite(results.global_r2)
        assert all(s is None for s in results.raw_shap_values_neighbors)


class TestMacroMetrics:
    @pytest.mark.parametrize('mode', ['gwr_automl', 'local_holdout'])
    def test_global_metrics_are_sklearn_macro(self, fake_automl, mode):
        from sklearn.metrics import precision_score, recall_score, f1_score
        n = 40
        rng = np.random.default_rng(5)
        y = np.zeros(n, dtype=int)
        y[:6] = 1
        X = rng.normal(0, 1, (n, 3))
        X[:, 0] = y
        X[3:6, 0] = 0
        X[6:8, 0] = 1
        results = GALAX(coords=rng.uniform(2e5, 3e5, (n, 2)), y=y, X=X, bw=20, task='classification',
                        n_jobs=1, evaluation_mode=mode, spherical=False).fit()
        valid = [r['location_index'] for r in results.results]
        assert len(valid) >= 38
        pred, y = X[valid, 0].astype(int), y[valid]
        assert np.isclose(results.global_precision, precision_score(y, pred, average='macro', zero_division=0))
        assert np.isclose(results.global_recall, recall_score(y, pred, average='macro'))
        assert np.isclose(results.global_f1, f1_score(y, pred, average='macro'))
        assert not np.isclose(results.global_f1, f1_score(y, pred, average='weighted'))

    def test_macro_metrics_on_a_99_to_1_example(self):
        from PyGALAX.results import _macro_prf
        y_true = np.array([0] * 99 + [1])
        s = _macro_prf(y_true, np.zeros(100, dtype=int))
        assert np.isclose(s['precision'], 0.495) and np.isclose(s['recall'], 0.5)
        assert np.isclose(s['f1'], (2 * 0.99 * 1 / 1.99) / 2)

    def test_local_and_global_share_one_definition(self):
        from PyGALAX.results import _macro_prf
        y_true = np.array([0, 0, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 0, 2])
        w = np.array([1.0, 0.5, 0.2, 0.9, 0.3])
        local = GALAX._local_classification_metrics(y_true, y_pred, w)
        shared = _macro_prf(y_true, y_pred, w)
        assert (local['precision'], local['recall'], local['f1']) == (shared['precision'], shared['recall'], shared['f1'])
        assert GALAX._macro_prf(y_true, y_pred, w) == (shared['precision'], shared['recall'], shared['f1'])


class TestLocalHoldoutSHAPRealFLAML:
    SETTINGS = {"time_budget": -1, "max_iter": 2, "learner_selector": 'roundrobin', "sample": False,
                "estimator_list": ['rf'], "n_jobs": 1, "seed": 42, "verbose": 0}

    @staticmethod
    def _model(task, n_jobs=1):
        rng = np.random.default_rng(7)
        n = 20
        X = rng.normal(0, 1, (n, 3))
        y = (X[:, 0] > 0).astype(int) if task == 'classification' else X[:, 0] * 2 + rng.normal(0, 0.1, n)
        return GALAX(coords=rng.uniform(2e5, 3e5, (n, 2)), y=y, X=X, bw=14, task=task, n_jobs=n_jobs,
                     automl_settings=TestLocalHoldoutSHAPRealFLAML.SETTINGS, evaluation_mode='local_holdout', spherical=False)

    @pytest.mark.slow
    @pytest.mark.parametrize('task', ['regression', 'classification'])
    def test_predictions_and_metrics_equal_with_and_without_shap(self, task):
        with_shap = self._model(task).fit()
        model = self._model(task)
        model._explain_holdout = lambda rec: {}
        without = model.fit()
        assert [r['focal_pred'] for r in with_shap.results] == [r['focal_pred'] for r in without.results]
        keys = ('global_accuracy', 'global_precision', 'global_recall', 'global_f1') \
            if task == 'classification' else ('global_r2', 'global_rmse')
        for key in keys:
            assert getattr(with_shap, key) == getattr(without, key)
        assert with_shap.local_stats == without.local_stats
        assert all(r['shap_error'] is None for r in with_shap.results)

    @pytest.mark.slow
    @pytest.mark.parametrize('task', ['regression', 'classification'])
    def test_parallel_second_pass_equals_inline_shap(self, task):
        inline = self._model(task).fit()
        model = self._model(task, n_jobs=2)
        records = [{k: v for k, v in r.items() if k not in ('raw_shap_values_neighbors', 'shap_error')}
                   for r in inline.results]
        model._explain_holdout_records(records)
        for a, b in zip(inline.results, records):
            assert b['shap_error'] is None
            np.testing.assert_array_equal(a['raw_shap_values_neighbors'], b['raw_shap_values_neighbors'])


class TestSearchRangeAndBudget:
    @staticmethod
    def _kw(**extra):
        rng = np.random.default_rng(4)
        n = 30
        X = rng.normal(0, 1, (n, 3))
        X[:, 0] = np.arange(n)
        y = np.arange(n, dtype=float) + rng.normal(0, 3, n)
        return dict(coords=rng.uniform(2e5, 3e5, (n, 2)), y=y, X=X, n_jobs=1, spherical=False, **extra)

    @staticmethod
    def _budgets(fake_automl, monkeypatch):
        seen = []
        real_fit = fake_automl.fit

        def fit(self, X, y, sample_weight=None, **kwargs):
            seen.append(kwargs.get('time_budget'))
            return real_fit(self, X, y, sample_weight=sample_weight, **kwargs)
        monkeypatch.setattr(fake_automl, 'fit', fit)
        return seen

    def test_isa_gets_the_range(self, fake_automl, monkeypatch):
        got = {}

        def isa(**kwargs):
            got.update(kwargs)
            return 14, 0.3, 0.01
        monkeypatch.setattr('PyGALAX.model.search_bw_lw_ISA', isa)
        GALAX(**self._kw(bw='isa', bw_min=12, bw_max=20, step=4, min_samples_per_class=3)).fit()
        assert (got['bw_min'], got['bw_max'], got['step'], got['min_samples_per_class']) == (12, 20, 4, 3)

    def test_gwr_automl_search_gets_the_range_and_budget(self, fake_automl, monkeypatch):
        got = {}

        def search(X, y, coords, settings, **kwargs):
            got.update(kwargs, time_budget=settings['time_budget'])
            return {'best_bandwidth': 14}
        monkeypatch.setattr('PyGALAX.model.search_bandwidth', search)
        seen = self._budgets(fake_automl, monkeypatch)
        results = GALAX(**self._kw(bw='performance', bw_min=12, bw_max=20, step=4, search_time_budget=7, min_samples_per_class=3)).fit()
        assert (got['bw_min'], got['bw_max'], got['step'], got['time_budget']) == (12, 20, 4, 7)
        assert got['min_samples_per_class'] == 3
        assert results.bw == 14 and set(seen) == {180}

    @pytest.mark.parametrize('search_budget, refit', [(None, False), (180, False), (7, True)])
    def test_local_holdout_search(self, fake_automl, monkeypatch, capsys, search_budget, refit):
        seen = self._budgets(fake_automl, monkeypatch)
        model = GALAX(**self._kw(bw='performance', bw_min=12, bw_max=16, step=2, search_time_budget=search_budget, evaluation_mode='local_holdout'))
        results = model.fit()
        out = capsys.readouterr().out
        tried = [bw for bw in range(10, 31) if f"Bandwidth {bw}:" in out]
        assert tried == [12, 14, 16]
        if refit:
            assert seen == [7] * 90 + [180] * 30
        else:
            assert seen == [180] * 90
        assert results.bw == model.bw and results.n_valid == 30
        assert all(r['shap_error'] is None for r in results.results)

    def test_local_holdout_search_gets_the_minimum_class_size(self, monkeypatch):
        got = []

        def reject(w, y, n_vars, task, min_samples_per_class):
            got.append(min_samples_per_class)
            return "rejected"
        monkeypatch.setattr('PyGALAX.model.loo_candidate_rejection', reject)
        model = GALAX(**self._kw(bw='performance', bw_min=12, bw_max=16, step=2, evaluation_mode='local_holdout', min_samples_per_class=3))
        with pytest.raises(ValueError, match='No bandwidth'):
            model.fit()
        assert got == [3, 3, 3]

    @pytest.mark.parametrize('extra, match', [
        (dict(min_samples_per_class=0), 'at least 1'),
        (dict(min_samples_per_class=2.5), 'at least 1'),
        (dict(bw_min=20, bw_max=12), 'must not exceed'),
        (dict(bw_min=12.5), 'whole number'),
        (dict(bw_min=1), 'at least 2'),
        (dict(step=0), 'positive'),
        (dict(step=True), 'finite number'),
        (dict(search_time_budget=0), 'search_time_budget'),
        (dict(search_time_budget=np.nan), 'finite number')])
    def test_invalid_settings(self, extra, match):
        with pytest.raises(ValueError, match=match):
            GALAX(**self._kw(**extra))

    def test_defaults_are_unchanged(self):
        model = GALAX(**self._kw())
        assert (model.bw_min, model.bw_max, model.step, model.search_time_budget) == (None, None, None, None)
        assert model.min_samples_per_class == 5
        assert model._search_settings() is model.automl_settings

    def test_fixed_step_applies_without_both_bounds(self):
        from PyGALAX.bandwidth import bandwidth_candidates
        coords = np.column_stack([np.arange(60) * 1000.0, np.zeros(60)])
        default = bandwidth_candidates(coords, 3, fixed=True)
        assert len(default) == 57 - 20 + 1
        for bounds in ({}, {'bw_min': 5000.0}, {'bw_max': 50000.0}):
            stepped = bandwidth_candidates(coords, 3, step=10000, fixed=True, **bounds)
            assert len(stepped) < 10
            np.testing.assert_allclose(np.diff(stepped), 10000)


class TestGwrAutomlFocalRowAndShapSummary:
    def test_focal_row_and_saved_summary(self, fake_automl, tmp_path):
        from joblib import load
        rng = np.random.default_rng(1)
        n = 30
        coords = rng.uniform(2e5, 3e5, (n, 2))
        X = rng.normal(0, 1, (n, 3))
        X[:, 0] = np.arange(n)
        model = GALAX(coords=coords, y=np.arange(n, dtype=float), X=X, bw=12, n_jobs=1, spherical=False)
        results = model.fit()
        for k, r in enumerate(results.results):
            i = r['location_index']
            nb = np.flatnonzero(model._build_wi(i) > 0)
            np.testing.assert_array_equal(r['neighbor_indices'], nb)
            assert nb[r['focal_row']] == i and results.focal_rows[k] == r['focal_row']
        np.testing.assert_allclose(results.global_shap_percent, [100, 0, 0], atol=1e-9)
        assert (results.local_shap_direction[:, 0] == 1).all()
        results.save_results(str(tmp_path / 'r.joblib'))
        saved = load(tmp_path / 'r.joblib')['shap_summary']
        assert saved['variables'] == ['x0', 'x1', 'x2'] and len(saved['local_percent']) == n
