"""
Tests for results.py module.
"""

import types
import numpy as np
import pytest
from PyGALAX.results import GALAXResults, LocalHoldoutResults
from PyGALAX.model import GALAX


def _galax_records(X, y, task, rng):
    n, p = X.shape
    recs = []
    for i in range(n):
        rec = {'location_index': i, 'prediction': y[i], 'local_metric': rng.random(),
               'neighbor_indices': list(range(n)), 'focal_row': i, 'X_neighbors_values': X,
               'y_neighbors_values': y, 'weights_neighbors': rng.random(n)}
        if task == 'regression':
            rec.update(local_rmse=rng.random(), raw_shap_values_neighbors=rng.normal(0, 0.1, (n, p)))
        else:
            rec.update(precision=rng.random(), recall=rng.random(), f1=rng.random(),
                       raw_shap_values_neighbors=rng.normal(0, 0.1, (n, p, 2)), shap_classes=[0, 1],
                       shap_class_present=[True, True])
        recs.append(rec)
    return recs


class TestGALAXResults:
    def setup_method(self):
        self.rng = np.random.default_rng(42)
        self.n, self.p = 10, 3
        self.coords = self.rng.uniform(0, 10, (self.n, 2))
        self.X = self.rng.normal(0, 1, (self.n, self.p))
        self.y = {'regression': self.rng.normal(0, 1, self.n), 'classification': np.array([0, 1] * 5)}

    def _results(self, task, recs=None):
        model = GALAX(coords=self.coords, y=self.y[task], X=self.X, bw=2.0, task=task)
        recs = recs if recs is not None else _galax_records(self.X, self.y[task], task, self.rng)
        return GALAXResults(model=model, results=recs), recs

    def test_regression_metrics(self):
        results, recs = self._results('regression')
        assert len(results.params) == self.n and results.n_successful == self.n
        assert np.isclose(results.global_r2, 1.0) and np.isclose(results.global_rmse, 0.0)
        np.testing.assert_array_equal(results.local_metrics, [r['local_metric'] for r in recs])
        np.testing.assert_array_equal(results.local_rmse, [r['local_rmse'] for r in recs])

    def test_classification_metrics(self):
        results, recs = self._results('classification')
        assert results.global_accuracy == 1.0
        assert results.global_precision == 1.0 and results.global_recall == 1.0 and results.global_f1 == 1.0
        np.testing.assert_array_equal(results.local_metrics, [r['local_metric'] for r in recs])
        np.testing.assert_array_equal(results.local_precision, [r['precision'] for r in recs])
        np.testing.assert_array_equal(results.local_recall, [r['recall'] for r in recs])
        np.testing.assert_array_equal(results.local_f1, [r['f1'] for r in recs])

    @pytest.mark.parametrize('task', ['regression', 'classification'])
    def test_shap_summaries_come_from_the_records(self, task):
        results, recs = self._results(task)
        S = [np.abs(np.asarray(r['raw_shap_values_neighbors'])) for r in recs]
        imp = np.array([s.mean(axis=0) if s.ndim == 2 else s.mean(axis=2).mean(axis=0) for s in S])
        np.testing.assert_allclose(results.local_shap_importance, imp)
        np.testing.assert_allclose(results.global_shap_importance, imp.mean(axis=0))
        focal = np.array([np.asarray(r['raw_shap_values_neighbors'])[r['focal_row']] for r in recs])
        np.testing.assert_allclose(results.focal_shap_values, focal)

    def test_summary(self, capsys):
        results, _ = self._results('regression')
        results.summary()
        out = capsys.readouterr().out
        assert 'PyGALAX Model Results Summary' in out and 'Global R²: 1.0000' in out
        assert 'Global SHAP importance' in out

    def test_failure_records_are_separated(self, capsys):
        recs = _galax_records(self.X, self.y['regression'], 'regression', self.rng)
        failure = {'location_index': 3, 'failed': True, 'step': 'fit', 'reason': 'RuntimeError: boom'}
        recs[3] = failure
        results, _ = self._results('regression', recs)
        assert results.n_attempted == self.n and results.n_successful == self.n - 1
        assert results.failed_locations == [failure]
        assert 3 not in results.location_original_indices
        results.summary()
        assert 'Successful locations: 9 / 10' in capsys.readouterr().out


def _holdout_model(task='regression'):
    return types.SimpleNamespace(task=task, bw=8, kernel='bisquare', fixed=False, coords=np.zeros((10, 2)), x_vars=None)


def _reg_rec(i, **kw):
    rec = {'location_index': i, 'focal_pred': float(i), 'focal_true': float(i) + 0.1,
           'n_train': 7, 'train_r2': 0.9, 'train_rmse': 0.1, 'local_metric': 0.6, 'local_rmse': 0.2}
    rec.update(kw)
    return rec


class TestLocalHoldoutResults:
    def test_regression_aggregation_exact(self):
        r = LocalHoldoutResults(_holdout_model(), [_reg_rec(0, local_metric=0.6), _reg_rec(1, local_metric=0.8)])
        assert r.n_valid == 2
        assert set(r.local_stats) == {'local_r2', 'local_rmse', 'train_r2', 'train_rmse'}
        assert np.isclose(r.local_stats['local_r2']['mean'], 0.7)
        assert r.local_stats['local_r2']['n'] == 2
        assert np.isclose(r.local_stats['local_rmse']['mean'], 0.2)
        assert np.isclose(r.local_stats['train_r2']['mean'], 0.9)
        assert np.isclose(r.global_r2, 0.96)
        assert np.isclose(r.global_rmse, 0.1)

    def test_none_and_nan_handling(self):
        recs = [_reg_rec(0, local_metric=0.6), None, _reg_rec(2, local_metric=np.nan)]
        r = LocalHoldoutResults(_holdout_model(), recs)
        assert r.n_valid == 2
        assert r.local_stats['local_r2']['n'] == 1
        assert np.isclose(r.local_stats['local_r2']['mean'], 0.6)

    def test_all_none(self):
        r = LocalHoldoutResults(_holdout_model(), [None, None])
        assert r.n_valid == 0
        assert np.isnan(r.global_r2)
        r.summary()

    def test_classification_records(self, capsys):
        recs = [{'location_index': i, 'focal_pred': i % 2, 'focal_true': i % 2, 'n_train': 7,
                 'train_accuracy': 0.9, 'train_precision': 0.8, 'train_recall': 0.85, 'train_f1': 0.82,
                 'local_metric': 0.7, 'precision': 0.6, 'recall': 0.65, 'f1': 0.62} for i in range(4)]
        r = LocalHoldoutResults(_holdout_model('classification'), recs)
        assert r.n_valid == 4
        assert np.isclose(r.global_accuracy, 1.0)
        assert set(r.local_stats) == {'local_accuracy', 'local_precision', 'local_recall', 'local_f1',
                                      'train_accuracy', 'train_precision', 'train_recall', 'train_f1'}
        assert np.isclose(r.local_stats['local_accuracy']['mean'], 0.7)
        assert np.isclose(r.local_stats['local_f1']['mean'], 0.62)
        r.summary()
        out = capsys.readouterr().out
        assert "\nLocal F1 (valid: " in out
        assert "\nLocal train F1 (valid: " in out

    def test_metric_failure_is_counted(self, capsys):
        recs = [_reg_rec(0), _reg_rec(1, local_metric=np.nan, local_rmse=np.nan, metric_error='ValueError: x')]
        r = LocalHoldoutResults(_holdout_model(), recs)
        assert r.local_stats['local_r2']['n'] == 1 and r.local_stats['local_rmse']['n'] == 1
        r.summary()
        assert 'Local metrics failed at 1 locations' in capsys.readouterr().out

    def test_saved_keys(self, tmp_path):
        from joblib import load
        r = LocalHoldoutResults(_holdout_model(), [_reg_rec(0), _reg_rec(1)])
        r.save_results(str(tmp_path / 'r.joblib'))
        saved = load(tmp_path / 'r.joblib')
        assert saved['evaluation_mode'] == 'local_holdout' and saved['local_stats'] == r.local_stats


class TestUndefinedLocalR2:
    def test_summary(self, capsys):
        model = types.SimpleNamespace(task='regression', bw=8, kernel='bisquare', fixed=False, y=np.array([1.0, 2.0, 4.0]))
        recs = [{'location_index': i, 'prediction': p, 'local_metric': m, 'local_rmse': 0.5,
                 'raw_shap_values_neighbors': None, 'shap_error': None, 'X_neighbors_values': [[0.0]],
                 'y_neighbors_values': [0.0], 'weights_neighbors': [1.0]}
                for i, (p, m) in enumerate([(1.5, 0.5), (2.0, np.nan), (3.5, 0.7)])]
        results = GALAXResults(model, recs)
        results.summary()
        out = capsys.readouterr().out
        assert 'Undefined at 1 locations' in out
        assert 'Mean: 0.6000' in out and 'Min: 0.5000' in out and 'Max: 0.7000' in out
        assert np.isfinite(results.global_r2)

    def test_constant_global_target(self):
        model = types.SimpleNamespace(task='regression', bw=8, kernel='bisquare', fixed=False, y=np.full(3, 0.1))
        recs = [{'location_index': i, 'prediction': 0.1, 'local_metric': np.nan, 'local_rmse': 0.0,
                 'raw_shap_values_neighbors': None, 'shap_error': None, 'X_neighbors_values': [[0.0]],
                 'y_neighbors_values': [0.0], 'weights_neighbors': [1.0]} for i in range(3)]
        assert np.isnan(GALAXResults(model, recs).global_r2)
        holdout = [_reg_rec(i, focal_pred=0.1 + i, focal_true=0.1) for i in range(3)]
        assert np.isnan(LocalHoldoutResults(_holdout_model(), holdout).global_r2)


class TestShapSummary:
    X_ALL = np.array([[0, 5], [1, 5], [2, 6], [3, 7], [4, 0], [5, 1]], float)
    LOCS = [(1, [0, 1, 2], 1, [[-1, 0.5], [0, 0.5], [1, -1]], [0.9, 0.5, 0.2]),
            (2, [1, 2, 3], 1, [[2, 0], [2, 0], [2, 0]], [0.2, 1.0, 0.3]),
            (4, [4, 5], 0, [[3, -2], [4, -3]], [1.0, 0.4])]

    def _results(self):
        recs = [_reg_rec(k, neighbor_indices=nb, focal_row=f, X_neighbors_values=self.X_ALL[nb].tolist(),
                         raw_shap_values_neighbors=s, weights_neighbors=w) for k, nb, f, s, w in self.LOCS]
        return LocalHoldoutResults(_holdout_model(), recs)

    def test_the_fixture_is_consistent(self):
        for k, nb, f, s, w in self.LOCS:
            assert nb[f] == k and len(s) == len(nb) == len(w)

    def test_regression_summaries(self):
        r = self._results()
        imp = np.array([np.abs(np.array(s)).mean(axis=0) for _, _, _, s, _ in self.LOCS])
        weighted = np.array([np.average(np.abs(np.array(s)), axis=0, weights=w) for _, _, _, s, w in self.LOCS])
        assert not np.allclose(imp, weighted)
        np.testing.assert_allclose(r.local_shap_importance, imp)
        np.testing.assert_allclose(r.local_shap_percent, imp / imp.sum(axis=1, keepdims=True) * 100)
        np.testing.assert_allclose(r.local_shap_percent.sum(axis=1), 100)
        np.testing.assert_allclose(r.global_shap_importance, imp.mean(axis=0))
        np.testing.assert_allclose(r.global_shap_percent, imp.mean(axis=0) / imp.mean(axis=0).sum() * 100)
        np.testing.assert_allclose(r.local_shap_correlation[[0, 2]], [[1, -1], [1, -1]])
        assert np.isnan(r.local_shap_correlation[1]).all()
        np.testing.assert_array_equal(r.local_shap_direction[[0, 2]], [[1, -1], [1, -1]])
        fx = np.array([self.X_ALL[nb[f]] for _, nb, f, _, _ in self.LOCS])
        fs = np.array([s[f] for _, _, f, s, _ in self.LOCS], float)
        np.testing.assert_array_equal(r.focal_X_values, fx)
        np.testing.assert_array_equal(r.focal_shap_values, fs)
        expected = [np.corrcoef(fx[:, j], fs[:, j])[0, 1] for j in range(2)]
        np.testing.assert_allclose(r.global_shap_correlation, expected)
        table = r.shap_table()
        assert list(table['variable']) == ['x0', 'x1'] and np.isclose(table['percent'].sum(), 100)

    def test_scatter_data_for_one_location(self):
        r = self._results()
        d = r.shap_scatter_data(1)
        assert len(d) == 6 and set(d.loc[d['focal'], 'neighbor_index']) == {1}
        np.testing.assert_array_equal(d.loc[d['variable'] == 'x1', 'shap'], [0.5, 0.5, -1])
        np.testing.assert_array_equal(d.loc[d['variable'] == 'x0', 'x'], self.X_ALL[[0, 1, 2], 0])
        X_original = np.arange(20.0).reshape(10, 2) * 10
        d = r.shap_scatter_data(4, X_original=X_original)
        np.testing.assert_array_equal(d.loc[d['variable'] == 'x0', 'x'], X_original[[4, 5], 0])
        with pytest.raises(ValueError):
            r.shap_scatter_data(7)

    def test_classification_uses_the_classes_the_model_knows(self):
        rec = {'location_index': 0, 'focal_pred': 'a', 'focal_true': 'a', 'n_train': 1, 'train_accuracy': 1.0,
               'train_precision': 1.0, 'train_recall': 1.0, 'train_f1': 1.0, 'local_metric': 1.0,
               'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'neighbor_indices': [0, 1], 'focal_row': 0,
               'X_neighbors_values': [[0.0], [1.0]], 'shap_classes': ['a', 'b', 'c'],
               'shap_class_present': [True, True, False],
               'raw_shap_values_neighbors': [[[0.2, -0.2, 0.0]], [[-0.4, 0.4, 0.0]]]}
        r = LocalHoldoutResults(_holdout_model('classification'), [rec])
        np.testing.assert_allclose(r.local_shap_importance, [[0.3]])
        np.testing.assert_allclose(r.local_shap_correlation[0, 0, :2], [-1, 1])
        assert np.isnan(r.local_shap_correlation[0, 0, 2]) and np.isnan(r.focal_shap_values[0, 0, 2])
        d = r.shap_scatter_data(0)
        assert len(d) == 6 and list(d['class'][:3]) == ['a', 'b', 'c']
        assert 'direction[b]' in r.shap_table().columns

    def test_save_only_the_chosen_parts(self, tmp_path, capsys):
        from joblib import load
        r = self._results()
        r.save_results(str(tmp_path / 'r.joblib'), include=['metrics', 'shap_summary'])
        saved = load(tmp_path / 'r.joblib')
        assert saved['saved_parts'] == ['metrics', 'shap_summary'] and 'shap_summary' in saved
        assert 'local_stats' in saved and 'global_r2' in saved
        rec = saved['location_results'][0]
        assert 'location_index' in rec and 'local_metric' in rec
        assert not {'raw_shap_values_neighbors', 'X_neighbors_values', 'neighbor_indices', 'focal_pred'} & set(rec)
        assert 'raw_shap_values_neighbors' in r.results[0]
        with pytest.raises(ValueError):
            r.save_results(str(tmp_path / 'x.joblib'), include=['shap'])
        r.summary(shap=False)
        assert 'Global SHAP importance' not in capsys.readouterr().out
        r.summary()
        assert 'Global SHAP importance' in capsys.readouterr().out

    def test_classification_without_shap_keeps_the_classes_and_large_values_keep_their_sign(self):
        from PyGALAX.results import _column_correlation
        model = _holdout_model('classification')
        model.y = np.array(['a', 'b', 'c', 'a'])
        rec = {'location_index': 0, 'focal_pred': 'a', 'focal_true': 'a', 'n_train': 1, 'train_accuracy': 1.0,
               'train_precision': 1.0, 'train_recall': 1.0, 'train_f1': 1.0, 'local_metric': 1.0,
               'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'X_neighbors_values': [[0.0, 1.0]],
               'raw_shap_values_neighbors': None, 'shap_error': 'failed'}
        r = LocalHoldoutResults(model, [rec])
        assert r.shap_classes == ['a', 'b', 'c'] and r.local_shap_correlation.shape == (1, 2, 3)
        x = np.array([[0.0], [1e80], [2e80]])
        np.testing.assert_allclose(_column_correlation(x, x), [1.0])
