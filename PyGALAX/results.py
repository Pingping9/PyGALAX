"""
Results handling for PyGALAX models.
"""

import numpy as np
np.float = float
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, r2_score, mean_squared_error
from joblib import dump


def _target_varies(y, weights=None):
    y = np.asarray(y).ravel()
    if weights is not None:
        y = y[np.asarray(weights).ravel() > 0]
    return np.unique(y).size > 1


def _macro_prf(y_true, y_pred, sample_weight=None):
    """
    Macro precision, recall and F1.

    Returns
    -------
    dict
        'precision', 'recall' and 'f1' (floats), the per-class arrays 'precision_per_class',
        'recall_per_class' and 'f1_per_class', and 'labels', the classes in sorted order
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = labels[~pd.isna(labels)]
    common = dict(labels=labels, average=None, sample_weight=sample_weight)
    precision = precision_score(y_true, y_pred, zero_division=0, **common)
    recall = recall_score(y_true, y_pred, zero_division=np.nan, **common)
    f1 = f1_score(y_true, y_pred, zero_division=np.nan, **common)
    return {'precision': float(np.nanmean(precision)), 'recall': float(np.nanmean(recall)),
            'f1': float(np.nanmean(f1)), 'precision_per_class': precision, 'recall_per_class': recall,
            'f1_per_class': f1, 'labels': labels}


def _shap_array(values):
    if values is None:
        return None
    if isinstance(values, list) and all(isinstance(item, list) for item in values):
        return [np.array(s) for s in values]
    return np.array(values)


def _column_correlation(x, s):
    x, s = np.asarray(x, dtype=float), np.asarray(s, dtype=float)
    r = np.full(x.shape[1], np.nan)
    if len(x) < 2:
        return r
    ok = (np.ptp(x, axis=0) > 0) & (np.ptp(s, axis=0) > 0)
    if ok.any():
        xc = x[:, ok] / np.abs(x[:, ok]).max(axis=0)
        sc = s[:, ok] / np.abs(s[:, ok]).max(axis=0)
        xc = xc - xc.mean(axis=0)
        sc = sc - sc.mean(axis=0)
        norm = np.sqrt((xc ** 2).sum(axis=0)) * np.sqrt((sc ** 2).sum(axis=0))
        with np.errstate(invalid='ignore', divide='ignore'):
            r[ok] = np.where(norm > 0, np.clip((xc * sc).sum(axis=0) / norm, -1.0, 1.0), np.nan)
    return r


SAVE_PARTS = ('metrics', 'predictions', 'shap_summary', 'shap_raw', 'neighbourhood', 'models')
_RECORD_PARTS = {
    'metrics': ('local_metric', 'local_rmse', 'precision', 'recall', 'f1', 'precision_per_class',
                'recall_per_class', 'f1_per_class', 'classes_present', 'metric_error', 'train_accuracy',
                'train_precision', 'train_recall', 'train_f1', 'train_r2', 'train_rmse'),
    'predictions': ('prediction', 'focal_pred'),
    'shap_raw': ('raw_shap_values_neighbors', 'shap_background'),
    'neighbourhood': ('X_neighbors_values', 'y_neighbors_values', 'weights_neighbors', 'neighbor_indices', 'focal_row'),
    'models': ('model', 'raw_estimator'),
}


def _save_parts(include):
    if include is None:
        return set(SAVE_PARTS)
    parts = {include} if isinstance(include, str) else set(include)
    unknown = parts - set(SAVE_PARTS)
    if unknown:
        raise ValueError(f"Unknown include part(s) {sorted(unknown)}; choose from {list(SAVE_PARTS)}.")
    return parts


def _records_to_save(records, parts):
    drop = {key for part, keys in _RECORD_PARTS.items() if part not in parts for key in keys}
    return [{k: v for k, v in r.items() if k not in drop} for r in records] if drop else records



class _ShapSummary:
    """
    SHAP summaries shared by GALAXResults and LocalHoldoutResults.
    """

    def _shap_variable_names(self):
        names = getattr(self.model, 'x_vars', None)
        if names is not None:
            return [str(v) for v in names]
        X = getattr(self.model, 'X', None)
        if X is not None:
            n_features = np.asarray(X).shape[1]
        else:
            first = next((r['X_neighbors_values'] for r in self.results if r.get('X_neighbors_values') is not None), None)
            n_features = np.asarray(first).shape[1] if first is not None else 0
        return [f'x{j}' for j in range(n_features)]

    def _summarise_shap(self):
        names = self._shap_variable_names()
        n_loc, p = len(self.results), len(names)
        classes = None
        if self.model.task == 'classification':
            classes = next((list(r['shap_classes']) for r in self.results if r.get('shap_classes') is not None), None)
            if classes is None and getattr(self.model, 'y', None) is not None:
                classes = np.unique(np.asarray(self.model.y).ravel()).tolist()
        n_classes = None if classes is None else len(classes)
        shape = (n_loc, p) if n_classes is None else (n_loc, p, n_classes)
        importance = np.full((n_loc, p), np.nan)
        correlation = np.full(shape, np.nan)
        focal_shap = np.full(shape, np.nan)
        focal_x = np.full((n_loc, p), np.nan)
        for k, r in enumerate(self.results):
            values, X_nb = r.get('raw_shap_values_neighbors'), r.get('X_neighbors_values')
            if values is None or X_nb is None:
                continue
            try:
                s, x = np.asarray(values, dtype=float), np.asarray(X_nb, dtype=float)
            except (TypeError, ValueError):
                continue
            expected = (len(x), p) if n_classes is None else (len(x), p, n_classes)
            if x.ndim != 2 or x.shape[1] != p or s.shape != expected:
                continue
            focal = r.get('focal_row')
            if focal is not None:
                focal_x[k] = x[focal]
            if n_classes is None:
                importance[k] = np.abs(s).mean(axis=0)
                correlation[k] = _column_correlation(x, s)
                if focal is not None:
                    focal_shap[k] = s[focal]
                continue
            present = np.asarray(r.get('shap_class_present', [True] * n_classes), dtype=bool)
            if not present.any():
                continue
            importance[k] = np.abs(s[:, :, present]).mean(axis=(0, 2))
            for c in np.flatnonzero(present):
                correlation[k, :, c] = _column_correlation(x, s[:, :, c])
                if focal is not None:
                    focal_shap[k, :, c] = s[focal, :, c]

        total = importance.sum(axis=1, keepdims=True)
        with np.errstate(invalid='ignore', divide='ignore'):
            percent = np.where(total > 0, importance / total * 100.0, np.nan)
        valid = ~np.isnan(importance).any(axis=1)
        global_importance = importance[valid].mean(axis=0) if valid.any() else np.full(p, np.nan)
        global_total = global_importance.sum()
        global_percent = (global_importance / global_total * 100.0 if np.isfinite(global_total) and global_total > 0
                          else np.full(p, np.nan))
        global_correlation = np.full(shape[1:], np.nan)
        for j in range(p):
            for c in (range(n_classes) if n_classes is not None else [None]):
                s_j = focal_shap[:, j] if c is None else focal_shap[:, j, c]
                ok = np.isfinite(focal_x[:, j]) & np.isfinite(s_j)
                r_j = _column_correlation(focal_x[ok, j][:, None], s_j[ok][:, None])[0]
                if c is None:
                    global_correlation[j] = r_j
                else:
                    global_correlation[j, c] = r_j

        self.shap_variables, self.shap_classes = names, classes
        self.local_shap_importance, self.local_shap_percent = importance, percent
        self.local_shap_correlation, self.local_shap_direction = correlation, np.sign(correlation)
        self.focal_shap_values, self.focal_X_values = focal_shap, focal_x
        self.global_shap_importance, self.global_shap_percent = global_importance, global_percent
        self.global_shap_correlation, self.global_shap_direction = global_correlation, np.sign(global_correlation)

    def _shap_summary_dict(self):
        return {
            'variables': self.shap_variables,
            'classes': self.shap_classes,
            'location_indices': list(self.location_original_indices),
            'local_importance': self.local_shap_importance.tolist(),
            'local_percent': self.local_shap_percent.tolist(),
            'local_correlation': self.local_shap_correlation.tolist(),
            'local_direction': self.local_shap_direction.tolist(),
            'focal_shap': self.focal_shap_values.tolist(),
            'focal_X': self.focal_X_values.tolist(),
            'global_importance': self.global_shap_importance.tolist(),
            'global_percent': self.global_shap_percent.tolist(),
            'global_correlation': self.global_shap_correlation.tolist(),
            'global_direction': self.global_shap_direction.tolist(),
        }

    def shap_table(self):
        """
        Global SHAP importance per variable.

        Returns
        -------
        pandas.DataFrame
            'variable', 'mean_abs_shap', 'percent'
            and the direction: 'correlation' and 'direction' for regression, or 'correlation[<class>]' and
            'direction[<class>]' per class for classification
        """
        table = pd.DataFrame({'variable': self.shap_variables, 'mean_abs_shap': self.global_shap_importance, 'percent': self.global_shap_percent})
        if self.shap_classes is None:
            table['correlation'] = self.global_shap_correlation
            table['direction'] = self.global_shap_direction
        else:
            for c, label in enumerate(self.shap_classes):
                table[f'correlation[{label}]'] = self.global_shap_correlation[:, c]
                table[f'direction[{label}]'] = self.global_shap_direction[:, c]
        return table.sort_values('percent', ascending=False, na_position='last', ignore_index=True)

    def shap_scatter_data(self, location, X_original=None):
        """
        One location's SHAP values at every row of its bandwidth sample.

        Parameters
        ----------
        location : int
            The location's row index in the data
        X_original : array-like of shape (n_samples, n_features), optional
            The variables in their original units, in the rows and columns of the X given to PyGALAX. 
            The rows are taken by 'neighbor_index'. None (default) uses the X given to PyGALAX.

        Returns
        -------
        pandas.DataFrame
            One row per bandwidth-sample row and variable (and class, for classification): 'neighbor_index' (the
            row in the data), 'focal' (True for the location itself), 'variable', 'x' and 'shap', and 'class'
            for classification
        """
        try:
            k = list(self.location_original_indices).index(location)
        except ValueError:
            raise ValueError(f"Location {location} has no result.") from None
        r = self.results[k]
        if r.get('raw_shap_values_neighbors') is None:
            raise ValueError(f"SHAP failed at location {location}: {r.get('shap_error')}")
        s = np.asarray(r['raw_shap_values_neighbors'], dtype=float)
        neighbours = r.get('neighbor_indices')
        if X_original is None:
            x = np.asarray(r['X_neighbors_values'])
        else:
            if neighbours is None:
                raise ValueError(f"Location {location} has no 'neighbor_indices', so X_original cannot be aligned.")
            X_original = np.asarray(X_original)
            if X_original.ndim != 2 or X_original.shape != (len(self.model.coords), len(self.shap_variables)):
                raise ValueError(f"X_original must have shape ({len(self.model.coords)}, {len(self.shap_variables)}), "
                                 f"got {X_original.shape}.")
            x = X_original[np.asarray(neighbours)]
        if x.ndim != 2 or s.shape[:2] != x.shape:
            raise ValueError(f"Location {location}'s SHAP values do not match its bandwidth-sample rows.")
        m, p = x.shape
        index = np.asarray(neighbours) if neighbours is not None else np.full(m, -1)
        focal_row = r.get('focal_row')
        focal = np.arange(m) == focal_row if focal_row is not None else np.zeros(m, dtype=bool)
        names = np.asarray(self.shap_variables, dtype=object)
        if s.ndim == 2:
            return pd.DataFrame({'neighbor_index': np.repeat(index, p), 'focal': np.repeat(focal, p),
                                 'variable': np.tile(names, m), 'x': x.ravel(), 'shap': s.ravel()})
        n_classes = s.shape[2]
        classes = np.asarray(self.shap_classes if self.shap_classes is not None else range(n_classes), dtype=object)
        return pd.DataFrame({'neighbor_index': np.repeat(index, p * n_classes),
                             'focal': np.repeat(focal, p * n_classes),
                             'variable': np.tile(np.repeat(names, n_classes), m),
                             'class': np.tile(classes, m * p),
                             'x': np.repeat(x.ravel(), n_classes), 'shap': s.ravel()})

    def _print_shap_summary(self):
        if not np.isfinite(self.global_shap_importance).any():
            return
        table = self.shap_table()
        print("\nGlobal SHAP importance:")
        for _, row in table.iterrows():
            if self.shap_classes is None:
                d = {1.0: '+', -1.0: '-', 0.0: '0'}.get(row['direction'], 'n/a')
            else:
                d = ', '.join(f"{label}: {({1.0: '+', -1.0: '-', 0.0: '0'}).get(row[f'direction[{label}]'], 'n/a')}"
                              for label in self.shap_classes)
            print(f"  - {row['variable']}: {row['percent']:.1f}% (mean |SHAP| {row['mean_abs_shap']:.4g}; "
                  f"direction {d})")


class GALAXResults(_ShapSummary):
    """
    Results class for PyGALAX models.
    
    Parameters
    ----------
    model : GALAX
        The fitted PyGALAX model instance
    results : list
        List of location-specific results from model fitting, including failure records

    Attributes
    ----------
    model : GALAX
        The original PyGALAX model
    results : list
        Successful location results
    failed_locations : list
        One record per failed location, with its 'location_index', 'step' and 'reason'
    n_attempted : int
        Number of locations attempted
    n_successful : int
        Number of locations with a result
    params : array
        Focal-location prediction for each successful location
    local_metrics : array
        Local performance metrics (R² for regression, accuracy for classification).
    global_r2 : float
        Global R² score (regression only)
    global_rmse : float
        Global RMSE (regression only)
    global_accuracy : float
        Global accuracy (classification only)
    global_precision : float
        Global macro precision (classification only)
    global_recall : float
        Global macro recall (classification only)
    global_f1 : float
        Global macro F1 score (classification only)
    neighbor_indices, focal_rows : list
        Each location's positive-weight neighbours as row indices in the data and the position of the location itself among them
    shap_variables : list
        The variable names; shap_classes : list or None, the class columns (classification)
    local_shap_importance, local_shap_percent : array of shape (n_locations, n_features)
        Each location's mean |SHAP| over its bandwidth sample and that mean as a percentage of the variables'
        total. NaN where SHAP is missing.
    local_shap_correlation, local_shap_direction : array
        Each location's Pearson correlation between each variable's values and its SHAP values over the
        bandwidth sample, and its sign. Shape (n_locations, n_features), or (n_locations, n_features, n_classes) for classification.
    focal_shap_values, focal_X_values : array
        Each location's own row: its signed SHAP values and its values
    global_shap_importance, global_shap_percent : array of shape (n_features,)
        The mean over the locations of local_shap_importance and its percentage
    global_shap_correlation, global_shap_direction : array
        The correlation between each variable's value and its SHAP value at the locations' own rows and its sign; shape (n_features,) or (n_features, n_classes)
    """
    def __init__(self, model, results):
        self.model = model
        self.bw, self.kernel, self.fixed = model.bw, model.kernel, model.fixed
        self.bandwidth_source = getattr(model, 'bandwidth_source', None)
        self.n_attempted = len(results)
        self.results = [r for r in results if r is not None and not r.get('failed')]
        self.failed_locations = [r for r in results if r is not None and r.get('failed')]
        self.n_successful = len(self.results)
        self._process_results()

        if self.model.task == 'regression':
            self.local_rmse = np.array([r['local_rmse'] for r in self.results])
        self._summarise_shap()

    def _process_results(self):
        self.params = np.array([r['prediction'] for r in self.results])
        self.local_metrics = np.array([r['local_metric'] for r in self.results])

        self.raw_shap_values_neighbors = []
        self.X_neighbors_values = []
        self.y_neighbors_values = []
        self.weights_neighbors = []
        self.location_original_indices = [r['location_index'] for r in self.results]

        for r in self.results:
            self.raw_shap_values_neighbors.append(_shap_array(r['raw_shap_values_neighbors']))

            self.X_neighbors_values.append(np.array(r['X_neighbors_values']))
            self.y_neighbors_values.append(np.array(r['y_neighbors_values']))
            self.weights_neighbors.append(np.array(r['weights_neighbors']))
        self.neighbor_indices = [np.array(r['neighbor_indices']) if r.get('neighbor_indices') is not None else None for r in self.results]
        self.focal_rows = [int(r['focal_row']) if r.get('focal_row') is not None else None for r in self.results]

        if self.model.task == 'classification':
            self.local_precision = np.array([r['precision'] for r in self.results])
            self.local_recall = np.array([r['recall'] for r in self.results])
            self.local_f1 = np.array([r['f1'] for r in self.results])

            y_pred = self.params
            y_true = self.model.y[self.location_original_indices]

            if len(y_true) == 0 or len(y_pred) == 0:
                self.global_accuracy = np.nan
                self.global_precision = np.nan
                self.global_recall = np.nan
                self.global_f1 = np.nan
            else:
                self.global_accuracy = accuracy_score(y_true, y_pred)
                scores = _macro_prf(y_true, y_pred)
                self.global_precision, self.global_recall, self.global_f1 = (
                    scores['precision'], scores['recall'], scores['f1'])
        else:
            y_pred = self.params.reshape(-1, 1)
            y_true = self.model.y[self.location_original_indices].reshape(-1, 1)

            if len(y_true) == 0 or len(y_pred) == 0:
                self.global_r2 = np.nan
                self.global_rmse = np.nan
            else:
                self.global_r2 = r2_score(y_true, y_pred) if _target_varies(y_true) else np.nan
                self.global_rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    def summary(self, shap=True):
        print("PyGALAX Model Results Summary")
        print("-" * 50)
        print(f"Task: {self.model.task}")
        print(f"Bandwidth: {self.bw}")
        print(f"Kernel function: {self.kernel}")
        print(f"Bandwidth type: {'Fixed' if self.fixed else 'Adaptive'}")
        if self.failed_locations:
            print(f"Successful locations: {self.n_successful} / {self.n_attempted} ")
        n_shap_failed = sum(1 for r in self.results if r.get('shap_error'))
        if n_shap_failed:
            print(f"SHAP failed at {n_shap_failed} locations; their predictions and metrics are kept")
        n_metric_failed = sum(1 for r in self.results if r.get('metric_error'))
        if n_metric_failed:
            print(f"Local metrics failed at {n_metric_failed} locations")

        if self.model.task == 'classification':
            print(f"Global Accuracy: {self.global_accuracy:.4f}")
            print(f"Global Precision: {self.global_precision:.4f}")
            print(f"Global Recall: {self.global_recall:.4f}")
            print(f"Global F1 Score: {self.global_f1:.4f}")
            print("\nLocal Accuracy Statistics:")
            print(f"  - Mean: {np.nanmean(self.local_metrics):.4f}")
            print(f"  - Min: {np.nanmin(self.local_metrics):.4f}")
            print(f"  - Max: {np.nanmax(self.local_metrics):.4f}")
            print(f"  - Std: {np.nanstd(self.local_metrics):.4f}")
            print("\nLocal Precision Statistics:")
            print(f"  - Mean: {np.nanmean(self.local_precision):.4f}")
            print(f"  - Min: {np.nanmin(self.local_precision):.4f}")
            print(f"  - Max: {np.nanmax(self.local_precision):.4f}")
            print(f"  - Std: {np.nanstd(self.local_precision):.4f}")
            print("\nLocal Recall Statistics:")
            print(f"  - Mean: {np.nanmean(self.local_recall):.4f}")
            print(f"  - Min: {np.nanmin(self.local_recall):.4f}")
            print(f"  - Max: {np.nanmax(self.local_recall):.4f}")
            print(f"  - Std: {np.nanstd(self.local_recall):.4f}")
            print("\nLocal F1 Statistics:")
            print(f"  - Mean: {np.nanmean(self.local_f1):.4f}")
            print(f"  - Min: {np.nanmin(self.local_f1):.4f}")
            print(f"  - Max: {np.nanmax(self.local_f1):.4f}")
            print(f"  - Std: {np.nanstd(self.local_f1):.4f}")
        else:
            print(f"Global R²: {self.global_r2:.4f}")
            print(f"Global RMSE: {self.global_rmse:.4f}")
            print("\nLocal R² Statistics:")
            n_undefined = int(np.isnan(self.local_metrics).sum()) - n_metric_failed
            if n_undefined:
                print(f"  - Undefined at {n_undefined} locations")
            print(f"  - Mean: {np.nanmean(self.local_metrics):.4f}")
            print(f"  - Min: {np.nanmin(self.local_metrics):.4f}")
            print(f"  - Max: {np.nanmax(self.local_metrics):.4f}")
            print(f"  - Std: {np.nanstd(self.local_metrics):.4f}")
            print("\nLocal RMSE Statistics:")
            print(f"  - Mean: {np.nanmean(self.local_rmse):.4f}")
            print(f"  - Min: {np.nanmin(self.local_rmse):.4f}")
            print(f"  - Max: {np.nanmax(self.local_rmse):.4f}")
            print(f"  - Std: {np.nanstd(self.local_rmse):.4f}")
        if shap:
            self._print_shap_summary()

    def save_results(self, filename, include=None):
        """
        Save results to a joblib file.

        Parameters
        ----------
        filename : str
            Path to save results
        include : str, list of str or None, optional
            The parts to save; None (default) saves them all.
            The parts are:
            - 'metrics': the global and local metrics;
            - 'predictions': each location's prediction;
            - 'shap_summary': the SHAP summaries;
            - 'shap_raw': each location's raw SHAP values at every bandwidth-sample row, and the SHAP background;
            - 'neighbourhood': each location's bandwidth sample: X, y, kernel weights, neighbor_indices and focal_row;
            - 'models': each location's fitted model.
        """
        parts = _save_parts(include)
        successful_results = self.results
        total_locations = len(self.model.coords)
        successful_locations = len(successful_results)
        results_dict = {
            'task': self.model.task,
            'bandwidth': self.bw,
            'kernel': self.kernel,
            'fixed': self.fixed,
            'coords': self.model.coords.tolist(),
            'location_results': _records_to_save(successful_results, parts),
            'x_variables': self.model.x_vars if self.model.x_vars is not None else [],
            'total_locations': total_locations,
            'successful_locations': successful_locations,
            'failed_locations': self.failed_locations,
            'saved_parts': [part for part in SAVE_PARTS if part in parts],
        }
        if 'predictions' in parts:
            results_dict['predictions'] = self.params.tolist()
        if 'metrics' in parts and self.model.task == 'classification':
            results_dict.update({
                'global_accuracy': self.global_accuracy,
                'global_precision': self.global_precision,
                'global_recall': self.global_recall,
                'global_f1': self.global_f1,
                'local_accuracy': self.local_metrics.tolist(),
                'local_precision': self.local_precision.tolist(),
                'local_recall': self.local_recall.tolist(),
                'local_f1': self.local_f1.tolist()
            })
        elif 'metrics' in parts:
            results_dict.update({
                'global_r2': self.global_r2,
                'global_rmse': self.global_rmse,
                'local_r2': self.local_metrics.tolist(),
                'local_rmse': self.local_rmse.tolist()
            })
        if 'shap_summary' in parts:
            results_dict['shap_summary'] = self._shap_summary_dict()
        dump(results_dict, filename)
        print(f"Results saved to {filename}")


class LocalHoldoutResults(_ShapSummary):
    """
    Results for PyGALAX fitted with evaluation_mode='local_holdout' (leave-one-out).

    Parameters
    ----------
    model : GALAX
        The fitted PyGALAX model instance
    results : list
        List of per-location leave-one-out results from model fitting, including failure records

    Attributes
    ----------
    results : list
        Valid location results
    failed_locations : list
        One record per failed location, with its 'location_index', 'step' and 'reason'
    n_attempted, n_valid : int
        Number of locations attempted and with a valid result
    local_stats : dict
        Mean, min, max, std and count over the locations of each local metric
    global_accuracy, global_precision, global_recall, global_f1 : float
        Classification: the pooled held-out focal predictions' accuracy and precision, recall and F1
    global_r2, global_rmse : float
        Regression: the pooled held-out focal predictions' R² and RMSE
    location_original_indices : list
        The valid locations' indices
    raw_shap_values_neighbors : list
        Each valid location's SHAP values for its leave-one-out model, at every row of its neighbourhood
    X_neighbors_values, y_neighbors_values, weights_neighbors : list
        Each valid location's explained rows: all its positive-weight neighbours, the location included with their kernel weights
    neighbor_indices : list
        The row indices of those neighbours in the data
    focal_rows : list
        The position of the location itself among them
    shap_variables : list
        The variable names; shap_classes : list or None, the class columns (classification)
    local_shap_importance, local_shap_percent : array of shape (n_locations, n_features)
        Each location's mean |SHAP| over its bandwidth sample and that mean as a percentage of the variables'
        total. NaN where SHAP is missing.
    local_shap_correlation, local_shap_direction : array
        Each location's Pearson correlation between each variable's values and its SHAP values over the
        bandwidth sample, and its sign. Shape (n_locations, n_features), or (n_locations, n_features, n_classes) for classification.
    focal_shap_values, focal_X_values : array
        Each location's own row: its signed SHAP values and its values
    global_shap_importance, global_shap_percent : array of shape (n_features,)
        The mean over the locations of local_shap_importance and its percentage
    global_shap_correlation, global_shap_direction : array
        The correlation between each variable's value and its SHAP value at the locations' own rows and its sign; shape (n_features,) or (n_features, n_classes)
    """

    LOCAL_KEYS = {'classification': {'local_accuracy': 'local_metric', 'local_precision': 'precision', 'local_recall': 'recall', 'local_f1': 'f1'},
                  'regression': {'local_r2': 'local_metric', 'local_rmse': 'local_rmse'}}
    TRAIN_KEYS = {'classification': ['train_accuracy', 'train_precision', 'train_recall', 'train_f1'],
                  'regression': ['train_r2', 'train_rmse']}

    def __init__(self, model, results):
        self.model = model
        self.bw, self.kernel, self.fixed = model.bw, model.kernel, model.fixed
        self.bandwidth_source = getattr(model, 'bandwidth_source', None)
        self.n_attempted = len(results)
        self.results = [r for r in results if r is not None and not r.get('failed')]
        self.failed_locations = [r for r in results if r is not None and r.get('failed')]
        self.n_valid = len(self.results)
        self._collect_shap()
        self._aggregate()
        self._summarise_shap()

    def _collect_shap(self):
        def column(key, convert=np.array):
            return [convert(r[key]) if r.get(key) is not None else None for r in self.results]
        self.location_original_indices = [r['location_index'] for r in self.results]
        self.raw_shap_values_neighbors = [_shap_array(r.get('raw_shap_values_neighbors')) for r in self.results]
        self.X_neighbors_values = column('X_neighbors_values')
        self.y_neighbors_values = column('y_neighbors_values')
        self.weights_neighbors = column('weights_neighbors')
        self.neighbor_indices = column('neighbor_indices')
        self.focal_rows = column('focal_row', int)

    @staticmethod
    def _stats(values):
        vals = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
        if vals.size == 0:
            return {'mean': np.nan, 'min': np.nan, 'max': np.nan, 'std': np.nan, 'n': 0}
        return {'mean': float(np.mean(vals)), 'min': float(np.min(vals)),
                'max': float(np.max(vals)), 'std': float(np.std(vals)), 'n': int(vals.size)}

    def _aggregate(self):
        task = self.model.task
        if self.n_valid == 0:
            self.local_stats = {}
            if task == 'classification':
                self.global_accuracy = self.global_precision = self.global_recall = self.global_f1 = np.nan
            else:
                self.global_r2 = self.global_rmse = np.nan
            return

        focal_pred = np.array([r['focal_pred'] for r in self.results])
        focal_true = np.array([r['focal_true'] for r in self.results])
        self.local_stats = {name: self._stats([r.get(key, np.nan) for r in self.results]) for name, key in self.LOCAL_KEYS[task].items()}
        self.local_stats.update({k: self._stats([r[k] for r in self.results]) for k in self.TRAIN_KEYS[task]})

        if task == 'classification':
            self.global_accuracy = float(accuracy_score(focal_true, focal_pred))
            scores = _macro_prf(focal_true, focal_pred)
            self.global_precision, self.global_recall, self.global_f1 = (
                scores['precision'], scores['recall'], scores['f1'])
        else:
            yt = focal_true.astype(float)
            yp = focal_pred.astype(float)
            self.global_r2 = float(r2_score(yt, yp)) if _target_varies(yt) else np.nan
            self.global_rmse = float(np.sqrt(mean_squared_error(yt, yp))) if yt.size >= 1 else np.nan

    def summary(self, shap=True):
        print("PyGALAX Local-Holdout Results Summary")
        print("-" * 50)
        print(f"Task: {self.model.task}")
        print(f"Bandwidth: {self.bw}")
        print(f"Kernel function: {self.kernel}")
        print(f"Bandwidth type: {'Fixed' if self.fixed else 'Adaptive'}")
        print("Evaluation mode: local_holdout")
        print(f"Valid locations: {self.n_valid} / {self.n_attempted}")
        if self.failed_locations:
            print("Global and local metrics use the valid locations only; see failed_locations")
        n_shap_failed = sum(1 for r in self.results if r.get('shap_error'))
        if n_shap_failed:
            print(f"SHAP failed at {n_shap_failed} locations; their predictions and metrics are kept")
        n_metric_failed = sum(1 for r in self.results if r.get('metric_error'))
        if n_metric_failed:
            print(f"Local metrics failed at {n_metric_failed} locations")
        if self.n_valid == 0:
            print("No valid locations; all holdout metrics are undefined.")
            return

        def _pstats(title, s):
            print(f"\n{title} (valid: {s['n']} / {self.n_valid}):")
            print(f"- Mean: {s['mean']:.4f}")
            print(f"- Min: {s['min']:.4f}")
            print(f"- Max: {s['max']:.4f}")
            print(f"- Std: {s['std']:.4f}")

        if self.bandwidth_source == 'user':
            print("\nGlobal focal-holdout metrics (pooled, out-of-sample):")
        else:
            print("\nGlobal focal-holdout metrics (pooled):")
        if self.model.task == 'classification':
            print(f"Accuracy: {self.global_accuracy:.4f}")
            print(f"Precision: {self.global_precision:.4f}")
            print(f"Recall: {self.global_recall:.4f}")
            print(f"F1 Score: {self.global_f1:.4f}")
        else:
            print(f"R²: {self.global_r2:.4f}")
            print(f"RMSE: {self.global_rmse:.4f}")

        names = {'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall', 'f1': 'F1', 'r2': 'R²', 'rmse': 'RMSE'}
        for key, s in self.local_stats.items():
            kind, metric = key.split('_', 1)
            if kind == 'local':
                title = f"Local {names[metric]}"
            else:
                title = f"Local train {names[metric]}"
            _pstats(title, s)
        if shap:
            self._print_shap_summary()

    def save_results(self, filename, include=None):
        """
        Save local-holdout results to a joblib file.

        Parameters
        ----------
        filename : str
            Path to save results
        include : str, list of str or None, optional
            The parts to save; None (default) saves them all.
            The parts are:
            - 'metrics': the global and local metrics;
            - 'predictions': each location's prediction;
            - 'shap_summary': the SHAP summaries;
            - 'shap_raw': each location's raw SHAP values at every bandwidth-sample row, and the SHAP background;
            - 'neighbourhood': each location's bandwidth sample: X, y, kernel weights, neighbor_indices and focal_row;
            - 'models': each location's fitted model.
        """
        parts = _save_parts(include)
        results_dict = {
            'evaluation_mode': 'local_holdout',
            'task': self.model.task,
            'bandwidth': self.bw,
            'kernel': self.kernel,
            'fixed': self.fixed,
            'n_attempted': self.n_attempted,
            'n_valid': self.n_valid,
            'coords': self.model.coords.tolist(),
            'x_variables': self.model.x_vars if self.model.x_vars is not None else [],
            'location_results': _records_to_save(self.results, parts),
            'failed_locations': self.failed_locations,
            'saved_parts': [part for part in SAVE_PARTS if part in parts],
        }
        if 'metrics' in parts:
            results_dict['local_stats'] = self.local_stats
        if 'metrics' in parts and self.model.task == 'classification':
            results_dict.update({
                'global_accuracy': self.global_accuracy,
                'global_precision': self.global_precision,
                'global_recall': self.global_recall,
                'global_f1': self.global_f1,
            })
        elif 'metrics' in parts:
            results_dict.update({
                'global_r2': self.global_r2,
                'global_rmse': self.global_rmse,
            })
        if 'shap_summary' in parts:
            results_dict['shap_summary'] = self._shap_summary_dict()
        dump(results_dict, filename)
        print(f"Results saved to {filename}")
