"""
Core PyGALAX implementation.
"""

import functools
import numbers
import sys
import warnings
import numpy as np
np.float = float
import pandas as pd
from joblib import Parallel, delayed
from flaml import AutoML
from flaml.automl.task.factory import task_factory
from sklearn.metrics import r2_score
from sklearn.utils.multiclass import type_of_target
import shap

from .kernel import Kernel, is_geographic
from .bandwidth import bandwidth_candidates, loo_candidate_rejection, search_bw_lw_ISA, search_bandwidth
from .results import GALAXResults, LocalHoldoutResults, _target_varies, _macro_prf as _macro_scores

TREE_ESTIMATORS = {'rf', 'extra_tree', 'xgboost', 'xgb_limitdepth', 'lgbm', 'catboost', 'histgb'}
SUPPORTED_KERNELS = ('bisquare', 'gaussian', 'exponential', 'triangular', 'uniform', 'quadratic', 'quartic')
FLAML_TASKS = {'regression': {'regression'}, 'classification': {'classification', 'binary', 'multiclass'}}
ESTIMATORS_WITHOUT_SAMPLE_WEIGHT = {'kneighbor', 'lassolars'}
CLASSIFICATION_ONLY_METRICS = {'accuracy', 'ap', 'f1', 'log_loss', 'macro_f1', 'micro_f1', 'roc_auc', 'roc_auc_ovo',
                               'roc_auc_ovo_weighted', 'roc_auc_ovr', 'roc_auc_ovr_weighted', 'roc_auc_weighted'}
RESERVED_AUTOML_SETTINGS = {'X_train', 'y_train', 'dataframe', 'label', 'sample_weight'}
MIN_SAMPLES_FOR_DEFAULT_CV = 10


def _invalid_predictions(values):
    values = np.asarray(values).ravel()
    if values.dtype.kind in 'biuf':
        return not np.isfinite(values.astype(float)).all()
    return any(pd.isna(v) or (isinstance(v, numbers.Real) and not np.isfinite(v)) for v in values)


class _ExactIndependent(shap.maskers.Independent):
    def invariants(self, x):
        return np.asarray(x) == self.data


def _as_array(values):
    array = np.array(values)
    if array.dtype == object and isinstance(values, pd.DataFrame) and all(
            pd.api.types.is_bool_dtype(t) or (pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_complex_dtype(t))
            for t in values.dtypes):
        return values.to_numpy(dtype=float, na_value=np.nan)
    return array


def _settings_for_rows(settings, rows):
    if settings.get('groups') is None:
        return settings
    return {**settings, 'groups': np.asarray(settings['groups'])[rows]}


def _failure(i, step, reason):
    return {'location_index': i, 'failed': True, 'step': step, 'reason': reason}


def _report_failures(results):
    failed = results.failed_locations
    if failed and len(failed) == results.n_attempted:
        first = failed[0]
        raise RuntimeError(f"All {len(failed)} locations failed. Location {first['location_index']} failed at "
                           f"'{first['step']}': {first['reason']}")
    if failed:
        steps = pd.Series([f['step'] for f in failed]).value_counts()
        by_step = ', '.join(f"{count} at '{step}'" for step, count in steps.items())
        warnings.warn(f"{len(failed)} of {results.n_attempted} locations failed ({by_step}) and are left out of "
                      "the results; global metrics cover the other locations only. See results.failed_locations.",
                      UserWarning, stacklevel=3)
    shap_failed = [r['location_index'] for r in results.results if r.get('shap_error')]
    if shap_failed:
        warnings.warn(f"SHAP failed at {len(shap_failed)} locations; their predictions and metrics are kept. "
                      "See 'shap_error' in results.results.", UserWarning, stacklevel=3)
    metric_failed = [r['location_index'] for r in results.results if r.get('metric_error')]
    if metric_failed:
        warnings.warn(f"Local metrics failed at {len(metric_failed)} locations and are NaN there; their predictions "
                      "and SHAP values are kept. See 'metric_error' in results.results.", UserWarning, stacklevel=3)


def _check_numeric_bandwidth(bw, fixed, n):
    if isinstance(bw, (bool, np.bool_)) or not isinstance(bw, numbers.Real) or not np.isfinite(bw):
        raise ValueError(f"bw must be a finite number, None, 'isa' or 'performance', got {bw!r}.")
    if fixed:
        if bw <= 0:
            raise ValueError(f"A fixed bandwidth is a distance and must be positive, got {bw}.")
    else:
        if bw != int(bw):
            raise ValueError(f"An adaptive bandwidth is a neighbour count and must be a whole number, got {bw}.")
        if not 2 <= bw <= n:
            raise ValueError(f"An adaptive bandwidth must be between 2 and the number of observations ({n}), got {bw}.")


def _check_search_settings(bw_min, bw_max, step, search_time_budget, fixed, min_samples_per_class=5):
    """
    Raise ValueError unless the bandwidth search range, time budget and minimum class size are usable.

    Returns
    -------
    tuple
        (bw_min, bw_max, step), as integers for an adaptive bandwidth, which is a neighbour count,
        and min_samples_per_class as an integer
    """
    def check_real(name, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}.")

    for name, value in (('bw_min', bw_min), ('bw_max', bw_max), ('step', step)):
        if value is None:
            continue
        check_real(name, value)
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}.")
        if not fixed and value != int(value):
            raise ValueError(f"With an adaptive bandwidth, {name} is a neighbour count and must be a whole number, " f"got {value}.")
    if not fixed:
        bw_min, bw_max, step = (None if v is None else int(v) for v in (bw_min, bw_max, step))
        if bw_min is not None and bw_min < 2:
            raise ValueError(f"An adaptive bw_min is a neighbour count and must be at least 2, got {bw_min}.")
    if bw_min is not None and bw_max is not None and bw_min > bw_max:
        raise ValueError(f"bw_min ({bw_min}) must not exceed bw_max ({bw_max}).")
    if search_time_budget is not None:
        check_real('search_time_budget', search_time_budget)
        if search_time_budget <= 0 and search_time_budget != -1:
            raise ValueError("search_time_budget must be a positive number of seconds, -1 (FLAML's no time limit) " f"or None, got {search_time_budget}.")
    check_real('min_samples_per_class', min_samples_per_class)
    if min_samples_per_class < 1 or min_samples_per_class != int(min_samples_per_class):
        raise ValueError(f"min_samples_per_class must be a whole number of at least 1, got {min_samples_per_class}.")
    return bw_min, bw_max, step, int(min_samples_per_class)


def _validate_inputs(coords, y, X, bw, kernel, fixed, automl_settings, n_jobs, x_vars, task, spherical):
    """
    Reject invalid inputs before the model is fitted.

    Returns
    -------
    array
        y, flattened to 1-D for classification so that labels and predictions share a shape
    """
    if task not in FLAML_TASKS:
        raise ValueError(f"Invalid task: {task!r}. Must be 'regression' or 'classification'.")
    if not isinstance(kernel, str) or kernel.lower() not in SUPPORTED_KERNELS:
        raise ValueError(f"Invalid kernel: {kernel!r}. Must be one of {SUPPORTED_KERNELS}.")
    if not isinstance(fixed, (bool, np.bool_)):
        raise ValueError(f"fixed must be True or False, got {fixed!r}.")
    if spherical is not None and not isinstance(spherical, (bool, np.bool_)):
        raise ValueError(f"spherical must be True, False or None, got {spherical!r}.")

    if X.ndim != 2 or X.size == 0:
        raise ValueError(f"X must be a non-empty 2-D array of shape (n_samples, n_features), got shape {X.shape}.")
    if X.dtype.kind not in 'biuf':
        raise ValueError(f"X must be numeric, got dtype {X.dtype}. Encode non-numeric columns first.")
    if X.dtype.kind == 'f' and np.isinf(X).any():
        raise ValueError("X contains infinite values. Replace or remove them; missing values (NaN) are allowed.")
    n = X.shape[0]

    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must have shape (n_samples, 2), got shape {coords.shape}.")
    if coords.shape[0] != n:
        raise ValueError(f"coords has {coords.shape[0]} rows but X has {n}.")
    if coords.dtype.kind not in 'iuf' or not np.isfinite(coords.astype(float)).all():
        raise ValueError("coords must be numeric with no missing or infinite values.")
    if spherical and (np.abs(coords[:, 0]).max() > 360 or np.abs(coords[:, 1]).max() > 90):
        raise ValueError("spherical=True needs longitude within +-360 degrees and latitude within +-90 degrees.")

    if not (y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1)):
        raise ValueError(f"y must have shape (n_samples,) or (n_samples, 1), got {y.shape}.")
    if y.shape[0] != n:
        raise ValueError(f"y has {y.shape[0]} rows but X has {n}.")
    if pd.isna(y).any():
        raise ValueError("y contains missing values.")
    if task == 'regression':
        if y.dtype.kind not in 'biuf' or not np.isfinite(y.astype(float)).all():
            raise ValueError("y must be numeric and finite for regression.")
    else:
        y = y.ravel()
        labels = y.tolist()
        if not all(isinstance(label, str) for label in labels):
            if not all(isinstance(label, numbers.Real) for label in labels):
                raise ValueError("Class labels in y must be all strings or all real numbers.")
            numeric_labels = np.array(labels, dtype=float)
            if not np.isfinite(numeric_labels).all():
                raise ValueError("y contains infinite class labels.")
            if np.any(numeric_labels != np.floor(numeric_labels)):
                raise ValueError("y looks continuous. Classification needs class labels.")
            if y.dtype.kind == 'O':
                y = np.array(labels)
        if np.unique(y).size < 2:
            raise ValueError("Classification needs at least two classes in y.")
        with np.errstate(invalid='ignore'):
            target_type = type_of_target(y)
        if target_type not in ('binary', 'multiclass'):
            raise ValueError(f"scikit-learn reads y as {target_type!r}, not as class labels. Use strings or whole numbers within the 64-bit integer range.")

    if x_vars is not None and len(x_vars) != X.shape[1]:
        raise ValueError(f"x_vars has {len(x_vars)} names but X has {X.shape[1]} columns.")

    if automl_settings is not None and not isinstance(automl_settings, dict):
        raise ValueError(f"automl_settings must be a dict or None, got {type(automl_settings).__name__}.")
    settings = automl_settings or {}
    settings_task = settings.get('task')
    if isinstance(settings_task, str) and settings_task not in FLAML_TASKS[task]:
        raise ValueError(f"automl_settings['task'] is {settings_task!r} but PyGALAX task is {task!r}.")
    reserved = sorted(RESERVED_AUTOML_SETTINGS.intersection(settings))
    if reserved:
        raise ValueError(f"automl_settings must not contain {reserved}; PyGALAX supplies them for each location.")
    groups = settings.get('groups')
    if groups is not None and (np.ndim(groups) != 1 or len(groups) != n):
        raise ValueError(f"automl_settings['groups'] must give one group label per observation ({n}).")
    estimator_list = settings.get('estimator_list')
    if isinstance(estimator_list, (list, tuple, set)):
        if len(estimator_list) == 0:
            raise ValueError("automl_settings['estimator_list'] must not be empty.")
        unsupported = sorted(ESTIMATORS_WITHOUT_SAMPLE_WEIGHT.intersection(estimator_list))
        if unsupported:
            raise ValueError(f"Estimators {unsupported} cannot be used because they do not accept sample weights.")
        known = task_factory(task).estimators
        unknown = [name for name in estimator_list if name not in known]
        if unknown:
            raise ValueError(f"Unknown FLAML estimators in automl_settings['estimator_list']: {unknown}.")
    metric = settings.get('metric')
    if task == 'regression' and isinstance(metric, str) and metric in CLASSIFICATION_ONLY_METRICS:
        raise ValueError(f"The metric {metric!r} cannot be used for regression.")

    if n_jobs is not None and (isinstance(n_jobs, (bool, np.bool_)) or not isinstance(n_jobs, numbers.Integral) or n_jobs == 0):
        raise ValueError(f"n_jobs must be a non-zero integer or None, got {n_jobs!r}.")

    if isinstance(bw, str):
        if bw not in ('isa', 'performance'):
            raise ValueError(f"Invalid bandwidth method: '{bw}'. Must be 'isa' or 'performance'.")
    elif bw is not None:
        _check_numeric_bandwidth(bw, fixed, n)

    return y


class GALAX:
    """
    Geographically Weighted Regression/Classification with AutoML and eXplainable AI.
    
    Parameters
    ----------
    coords : array
        Spatial coordinates of observations
    y : array
        Dependent variable
    X : array
        Independent variables
    bw : int, float, str, or None, optional
        Bandwidth specification:
        - int/float: Use this specific bandwidth value
        - None: Use ISA method first, fall back to performance-based if ISA fails
        - 'isa': Use ISA method only
        - 'performance': Use performance-based optimization method only.
    kernel : str, optional
        Kernel function type ('bisquare', 'gaussian', 'exponential', etc.)
    fixed : bool, optional
        Whether to use fixed (True) or adaptive (False) bandwidth
    automl_settings : dict, optional
        Settings for AutoML model
    n_jobs : int, optional
        Number of parallel jobs
    x_vars : list, optional
        Names of independent variables
    task : str, optional
        Type of task: 'regression' or 'classification'
    evaluation_mode : str, optional
        'gwr_automl' (default) fits each location's full-neighborhood model.
        'local_holdout' is leave-one-out: each location's model is fitted on 
        all its neighbours except the location itself, with their kernel weights, 
        and predicts the location.
    spherical : bool or None, optional
        Distance metric override. None (default) auto-detects geographic (longitude/latitude) coordinates 
        and uses great-circle distance for them, Euclidean otherwise. 
        Pass True to force great-circle distance or False to force Euclidean.
    bw_min, bw_max : int, float or None, optional
        Range of the bandwidth searches (ISA and performance-based), as neighbour
        counts (adaptive) or distances (fixed). None (default) uses the default
        range, the neighbour counts from max(round(0.05n), number of predictors + 2,
        20) to max(round(0.95n), number of predictors + 2).
    step : int, float or None, optional
        Step between candidate bandwidths. None (default) is 1 neighbour for an
        adaptive bandwidth. For a fixed bandwidth it is 1 distance unit when both
        bw_min and bw_max are given, and otherwise one candidate per default
        neighbour count.
    search_time_budget : float or None, optional
        FLAML time_budget, in seconds, of each location's fit during the
        performance-based search; -1 is FLAML's no time limit (bound it with
        max_iter). None (default) uses automl_settings' time_budget, 180 s by default.
    min_samples_per_class : int, optional
        Classification only: the minimum class size that ISA and both
        performance-based searches require of a candidate bandwidth (default 5).

    Raises
    ------
    ValueError
        If the inputs are invalid. The constructor checks values and shapes;
        ``fit`` checks the neighbourhoods implied by the final bandwidth.
    """
    def __init__(self, coords, y, X, bw=None, kernel='bisquare', fixed=False, automl_settings=None, n_jobs=None, x_vars=None, task='regression',
                 evaluation_mode='gwr_automl', spherical=None, bw_min=None, bw_max=None, step=None,
                 search_time_budget=None, min_samples_per_class=5):
        self.coords = _as_array(coords)
        self.X = _as_array(X)
        self.y = _validate_inputs(self.coords, np.array(y), self.X, bw, kernel, fixed, automl_settings, n_jobs, x_vars, task, spherical)
        self.bw_min, self.bw_max, self.step, self.min_samples_per_class = _check_search_settings(
            bw_min, bw_max, step, search_time_budget, fixed, min_samples_per_class)
        self.search_time_budget = search_time_budget
        self.bw = bw
        self.kernel = kernel
        self.fixed = fixed
        self.x_vars = x_vars
        self.task = task
        self.spherical = is_geographic(self.coords) if spherical is None else bool(spherical)

        if evaluation_mode not in ('gwr_automl', 'local_holdout'):
            raise ValueError(f"Invalid evaluation_mode: '{evaluation_mode}'. Must be 'gwr_automl' or 'local_holdout'.")
        self.evaluation_mode = evaluation_mode
        self.bandwidth_source = None
        self._selected_bw = None

        default_settings = {
            "time_budget": 180,
            "estimator_list": ['rf', 'xgboost', 'xgb_limitdepth', 'extra_tree'],
            "task": task,
            "metric": 'accuracy' if task == 'classification' else 'r2',
            "seed": 42,
            "verbose": 0,
        }
        self.automl_settings = {**default_settings, **(automl_settings or {})}
        default_jobs = 4
        self.n_jobs = n_jobs if n_jobs is not None else default_jobs

    def _build_wi(self, i):
        """
        Build weight matrix for location i.
        
        Parameters
        ----------
        i : int
            Index of location
            
        Returns
        -------
        array
            Weight vector for location i
        """
        kernel_obj = Kernel(self.coords[i], self.coords, self.bw, fixed=self.fixed, function=self.kernel, spherical=self.spherical)
        return kernel_obj.kernel

    def _check_neighbourhoods(self):
        """
        Check every location's neighbourhood at the final bandwidth before the model is trained.

        Returns
        -------
        dict
            Reason keyed by location index, for each location that cannot be trained
        """
        n = self.X.shape[0]
        _check_numeric_bandwidth(self.bw, self.fixed, n)
        unusable = {}
        smallest = n
        with np.errstate(divide='ignore', invalid='ignore'):
            for i in range(n):
                weights = self._build_wi(i)
                count = int(np.count_nonzero(weights > 0)) if np.isfinite(weights).all() else 0
                if count < 2:
                    if self.fixed:
                        hint = "Increase the fixed bandwidth, which is a distance in coordinate units."
                    else:
                        hint = "Too many points share its coordinates; increase bw or remove duplicates."
                    unusable[i] = f"No usable neighbours at bandwidth {self.bw}. {hint}"
                    continue
                if (self.task == 'classification' and self.evaluation_mode == 'gwr_automl'
                        and np.unique(self.y[weights > 0]).size < 2):
                    unusable[i] = f"Only one class within bandwidth {self.bw}. Increase the bandwidth."
                    continue
                smallest = min(smallest, count)
        if len(unusable) == n:
            raise ValueError(f"No location can be trained. Location 0: {unusable[0]}")
        training = smallest
        if self.evaluation_mode == 'local_holdout':
            training -= 1
        if training < MIN_SAMPLES_FOR_DEFAULT_CV:
            warnings.warn(f"The smallest neighbourhood leaves {training} training observations. FLAML's default 5-fold "
                          f"cross-validation needs at least {MIN_SAMPLES_FOR_DEFAULT_CV}, so those locations may fail.",
                          UserWarning, stacklevel=3)
        return unusable

    def _run_locations(self, process, unusable):
        records = Parallel(n_jobs=self.n_jobs)(
            delayed(process)(i)
            for i in range(len(self.y)) if i not in unusable
        )
        records.extend(_failure(i, 'neighbourhood', reason) for i, reason in unusable.items())
        return sorted(records, key=lambda r: r['location_index'])

    def fit(self):
        """
        Fit the PyGALAX model.
        
        Returns
        -------
        GALAXResults or LocalHoldoutResults
            Results object containing model outputs and statistics (LocalHoldoutResults when
            evaluation_mode='local_holdout')
        """
        holdout_results = None
        if isinstance(self.bw, numbers.Real):
            print(f"Using provided bandwidth: {self.bw}")
            if self.bandwidth_source not in ('isa', 'performance') or self.bw != self._selected_bw:
                self.bandwidth_source = 'user'
        elif self.bw is None:
            print("No bandwidth provided. Starting bandwidth selection...")
            try:
                print("Attempting ISA bandwidth selection...")
                self.bw, moran_i, p_val = search_bw_lw_ISA(
                    X=self.X,
                    y=self.y,
                    coords=self.coords,
                    kernel=self.kernel,
                    fixed=self.fixed,
                    task=self.task,
                    min_samples_per_class=self.min_samples_per_class,
                    spherical=self.spherical,
                    bw_min=self.bw_min,
                    bw_max=self.bw_max,
                    step=self.step
                )
                self.bandwidth_source = 'isa'
                print("ISA bandwidth selection successful:")
                print(f"- Optimal bandwidth: {self.bw}")
                print(f"- Moran's I: {moran_i:.4f}")
                print(f"- p-value: {p_val:.4f}")
            except Exception as e:
                print(f"ISA bandwidth search failed: {str(e)}")
                print("Falling back to performance-based bandwidth search...")
                holdout_results = self._performance_search()
        elif self.bw == 'isa':
            try:
                print("Starting ISA bandwidth selection...")
                self.bw, moran_i, p_val = search_bw_lw_ISA(
                    X=self.X,
                    y=self.y,
                    coords=self.coords,
                    kernel=self.kernel,
                    fixed=self.fixed,
                    task=self.task,
                    min_samples_per_class=self.min_samples_per_class,
                    spherical=self.spherical,
                    bw_min=self.bw_min,
                    bw_max=self.bw_max,
                    step=self.step
                )
                self.bandwidth_source = 'isa'
                print("ISA bandwidth selection successful:")
                print(f"- Optimal bandwidth: {self.bw}")
                print(f"- Moran's I: {moran_i:.4f}")
                print(f"- p-value: {p_val:.4f}")
            except Exception as e:
                raise ValueError(f"ISA bandwidth search failed: {str(e)}")
        elif self.bw == 'performance':
            try:
                print("Starting performance-based bandwidth selection...")
                holdout_results = self._performance_search()
            except Exception as e:
                raise ValueError(f"Performance-based bandwidth search failed: {str(e)}")

        if holdout_results is not None:
            results = holdout_results
        elif self.evaluation_mode == 'local_holdout':
            results = self._fit_local_holdout(self._check_neighbourhoods())
        else:
            records = self._run_locations(self._process_location, self._check_neighbourhoods())
            self._add_local_metrics(records)
            results = GALAXResults(self, records)
            print(f"Successfully processed locations: {results.n_successful} / {results.n_attempted}")

        if self.bandwidth_source != 'user':
            self._selected_bw = self.bw
        results.bw, results.kernel, results.fixed = self.bw, self.kernel, self.fixed
        results.bandwidth_source = self.bandwidth_source
        _report_failures(results)
        return results

    def _performance_search(self):
        """
        Run the performance-based bandwidth search.

        Returns
        -------
        LocalHoldoutResults or None
            The fit at the chosen bandwidth under 'local_holdout', otherwise None
        """
        results = None
        if self.evaluation_mode == 'local_holdout':
            results = self._search_bandwidth_holdout()
            metric = 'leave-one-out focal accuracy' if self.task == 'classification' else 'leave-one-out focal R²'
        else:
            search_result = search_bandwidth(self.X, self.y, self.coords,
                                          self._search_settings(),
                                          bw_min=self.bw_min,
                                          bw_max=self.bw_max,
                                          step=self.step,
                                          kernel=self.kernel,
                                          fixed=self.fixed,
                                          n_jobs=self.n_jobs,
                                          task=self.task,
                                          min_samples_per_class=self.min_samples_per_class,
                                          spherical=self.spherical)
            self.bw = search_result['best_bandwidth']
            metric = 'leave-one-out focal accuracy' if self.task == 'classification' else 'leave-one-out focal R²'
        self.bandwidth_source = 'performance'
        print("Performance-based bandwidth selection successful:")
        print(f"- Optimal bandwidth: {self.bw}")
        print(f"- Optimization metric: {metric}")
        return results

    def _search_reuses_fit_settings(self):
        return self.search_time_budget is None or self.search_time_budget == self.automl_settings.get('time_budget')

    def _search_settings(self):
        if self._search_reuses_fit_settings():
            return self.automl_settings
        return {**self.automl_settings, 'time_budget': self.search_time_budget}

    def _search_bandwidth_holdout(self):
        n = len(self.y)
        requested = self.bw
        try:
            best = self._holdout_candidates(n)
        except BaseException:
            self.bw = requested
            raise
        if best is None:
            self.bw = requested
            raise ValueError("No bandwidth gives a held-out focal prediction at every location.")
        self.bw, records = best[1], best[2]
        if not self._search_reuses_fit_settings():
            best = records = None
            print(f"Fitting the chosen bandwidth {self.bw} with automl_settings' time_budget")
            return self._fit_local_holdout(self._check_neighbourhoods())
        print(f"Explaining the {len(records)} leave-one-out models of bandwidth {self.bw} with SHAP")
        self._explain_holdout_records(records)
        return LocalHoldoutResults(self, records)

    def _holdout_candidates(self, n):
        candidates = bandwidth_candidates(self.coords, self.X.shape[1], self.bw_min, self.bw_max, self.step,
                                          fixed=self.fixed, spherical=self.spherical, largest_count=n)
        best = None
        for bw in candidates:
            self.bw = bw
            with np.errstate(divide='ignore', invalid='ignore'):
                w = np.vstack([self._build_wi(i) for i in range(n)])
            rejection = loo_candidate_rejection(w, self.y, self.X.shape[1], self.task, self.min_samples_per_class)
            if rejection is not None:
                print(f"Bandwidth {bw} rejected before training: {rejection}")
                continue
            splits = {i: self._loo_split(i, w[i]) for i in range(n)}
            failed = [s for s in splits.values() if s.get('failed')]
            if failed:
                print(f"Bandwidth {bw} rejected before training: {len(failed)} locations cannot be fitted "
                      f"(location {failed[0]['location_index']}: {failed[0]['reason']})")
                continue
            process = functools.partial(self._process_location_holdout, splits=splits, quiet=True, explain=False, settings=self._search_settings())
            records = results = None
            records = self._run_locations(process, {})
            if any(r.get('failed') for r in records):
                failed = [r for r in records if r.get('failed')]
                print(f"Bandwidth {bw} rejected: {len(failed)} locations failed "
                      f"(location {failed[0]['location_index']}: {failed[0]['reason']})")
                continue
            self._add_local_metrics(records, key='focal_pred')
            results = LocalHoldoutResults(self, records)
            if self.task == 'classification':
                score, shown = results.global_accuracy, f"accuracy {results.global_accuracy:.4f}"
            else:
                score, shown = results.global_r2, f"R² {results.global_r2:.4f}, RMSE {results.global_rmse:.4f}"
            print(f"Bandwidth {bw}: leave-one-out focal {shown}")
            if best is None or score > best[0]:
                best = (score, bw, records)
        return best

    def _process_location(self, i):
        step = 'fit'
        try:
            weights_i = self._build_wi(i)
            neighbors_indices = np.where(weights_i > 0)[0]
            focal_row = int(np.searchsorted(neighbors_indices, i))
            if focal_row >= len(neighbors_indices) or neighbors_indices[focal_row] != i:
                raise RuntimeError("the location's row is not in its neighbourhood")

            X_neighbors = self.X[neighbors_indices]
            y_neighbors = self.y[neighbors_indices]
            weights_neighbors = weights_i[neighbors_indices]

            automl = AutoML()
            automl.fit(X_neighbors, y_neighbors.ravel(), sample_weight=weights_neighbors,
                       **_settings_for_rows(self.automl_settings, neighbors_indices))
            if getattr(automl, 'model', None) is None:
                return _failure(i, step, "AutoML returned no model")

            step = 'prediction'
            y_pred_neighbors = automl.predict(X_neighbors)
            pred_i = automl.predict(self.X[i].reshape(1, -1))[0]
            if _invalid_predictions(y_pred_neighbors) or _invalid_predictions([pred_i]):
                raise ValueError("AutoML returned missing or non-finite predictions")

        except Exception as e:
            print(f"Error at location {i} ({step}): {str(e)}", file=sys.stderr)
            return _failure(i, step, f"{type(e).__name__}: {e}")

        raw_shap_values_serializable, shap_error, shap_details = self._explain(i, automl, X_neighbors, X_neighbors)

        location_results = {
            'location_index': i,
            'model': automl,
            'raw_estimator': getattr(automl.model, 'estimator', automl.model),
            'estimator_name': automl.best_estimator,
            'prediction': pred_i,
            'raw_shap_values_neighbors': raw_shap_values_serializable,
            'shap_error': shap_error,
            'neighbor_indices': neighbors_indices.tolist(),
            'focal_row': focal_row,
            'X_neighbors_values': X_neighbors.tolist(),
            'y_neighbors_values': y_neighbors.tolist(),
            'weights_neighbors': weights_neighbors.tolist(),
        }
        location_results.update(shap_details)
        print(f"Location {i}/{self.X.shape[0]} successfully trained ML model")

        return location_results

    def _explain(self, i, automl, X_explain, X_background):
        """
        SHAP values of location i's model at the rows X_explain.

        Returns
        -------
        tuple
            (values, shap_error, details): the SHAP values as nested lists, or None if SHAP failed; the
            error, or None; and, for classification, 'shap_classes', 'shap_class_present' and
            'shap_background'
        """
        shap_error = None
        shap_details = {}
        try:
            if self.task == 'classification':
                masker = _ExactIndependent(X_background)
                explainer = shap.explainers.Permutation(automl.predict_proba, masker, seed=self.automl_settings.get('seed'))
                local_values = explainer(X_explain, max_evals=max(500, 2 * X_explain.shape[1] + 1), silent=True).values
                classes = np.unique(self.y)
                local_classes = np.asarray(automl.classes_)
                raw_shap_values = np.zeros(local_values.shape[:2] + (len(classes),))
                raw_shap_values[:, :, np.searchsorted(classes, local_classes)] = local_values
                shap_details = {
                    'shap_classes': classes.tolist(),
                    'shap_class_present': np.isin(classes, local_classes).tolist(),
                    'shap_background': np.asarray(masker.data).tolist(),
                }
            else:
                raw_shap_values = None
                if automl.best_estimator in TREE_ESTIMATORS:
                    try:
                        raw_shap_values = shap.TreeExplainer(automl.model.estimator).shap_values(X_explain)
                    except Exception:
                        pass
                if raw_shap_values is None:
                    explainer = shap.Explainer(automl.predict, _ExactIndependent(X_background), seed=self.automl_settings.get('seed'))
                    budget = ({'max_evals': max(500, 2 * X_explain.shape[1] + 1)}
                              if isinstance(explainer, shap.explainers.Permutation) else {})
                    raw_shap_values = explainer(X_explain, **budget).values

            if isinstance(raw_shap_values, list):
                raw_shap_values_serializable = [s.tolist() for s in raw_shap_values]
            else:
                raw_shap_values_serializable = raw_shap_values.tolist()
        except Exception as e:
            print(f"SHAP failed at location {i}: {str(e)}", file=sys.stderr)
            raw_shap_values_serializable = None
            shap_error = f"{type(e).__name__}: {e}"

        return raw_shap_values_serializable, shap_error, shap_details

    def _add_local_metrics(self, records, key='prediction'):
        predictions = {r['location_index']: r[key] for r in records if not r.get('failed')}
        y = np.asarray(self.y).ravel()
        for record in records:
            if record.get('failed'):
                continue
            try:
                weights = self._build_wi(record['location_index'])
                neighbours = [j for j in np.where(weights > 0)[0] if j in predictions]
                w = weights[neighbours]
                y_true = y[neighbours]
                y_pred = np.array([predictions[j] for j in neighbours])
                if self.task == 'classification':
                    metrics = self._local_classification_metrics(y_true, y_pred, w)
                else:
                    y_true, y_pred = y_true.astype(float), y_pred.astype(float)
                    rss = np.sum(w * (y_true - y_pred) ** 2)
                    mean = np.sum(w * y_true) / np.sum(w)
                    metrics = {'local_metric': (1 - rss / np.sum(w * (y_true - mean) ** 2)
                                                if _target_varies(y_true, w) else np.nan),
                               'local_rmse': np.sqrt(rss / np.sum(w))}
            except Exception as e:
                print(f"Local metrics failed at location {record['location_index']}: {e}", file=sys.stderr)
                keys = ('local_metric', 'precision', 'recall', 'f1') if self.task == 'classification' \
                    else ('local_metric', 'local_rmse')
                metrics = dict.fromkeys(keys, np.nan)
                metrics['metric_error'] = f"{type(e).__name__}: {e}"
            record.update(metrics)

    @staticmethod
    def _local_classification_metrics(y_true, y_pred, w):
        scores = _macro_scores(y_true, y_pred, w)
        return {
            'local_metric': np.sum(w * (y_true == y_pred)) / np.sum(w),
            'precision': scores['precision'],
            'recall': scores['recall'],
            'f1': scores['f1'],
            'precision_per_class': scores['precision_per_class'].tolist(),
            'recall_per_class': scores['recall_per_class'].tolist(),
            'f1_per_class': scores['f1_per_class'].tolist(),
            'classes_present': scores['labels'].tolist(),
        }

    def _fit_local_holdout(self, unusable=None):
        records = self._run_locations(self._process_location_holdout, unusable or {})
        self._add_local_metrics(records, key='focal_pred')
        results = LocalHoldoutResults(self, records)
        print(f"local_holdout: valid locations {results.n_valid} / {results.n_attempted}")
        return results

    @staticmethod
    def _weighted_rmse(y_true, y_pred, w):
        return float(np.sqrt(np.average((y_true - y_pred) ** 2, weights=w)))

    def _loo_split(self, i, weights_i=None):
        """
        Location i's leave-one-out training set.

        Parameters
        ----------
        i : int
            Index of the location
        weights_i : array, optional
            Location i's kernel weights

        Returns
        -------
        dict
            'weights' (location i's kernel weights) and 'train' (the indices of the neighbours
            other than i, in index order), or a failure record
        """
        step = 'split'
        try:
            weights_i = self._build_wi(i) if weights_i is None else weights_i
            with np.errstate(invalid='ignore'):
                train = np.flatnonzero(weights_i > 0)
            train = train[train != i]
            if len(train) < 2:
                return _failure(i, step, f"Only {len(train)} neighbours besides the location; leave-one-out needs at least 2")
            if self.task == 'classification' and np.unique(self.y[train]).size < 2:
                return _failure(i, step, "The training set has only one class")
        except Exception as e:
            return _failure(i, step, f"{type(e).__name__}: {e}")
        return {'weights': weights_i, 'train': train}

    def _process_location_holdout(self, i, splits=None, quiet=False, explain=True, settings=None):
        step = 'split'
        try:
            split = self._loo_split(i) if splits is None else splits[i]
            if split.get('failed'):
                return split
            train = split['train']
            X_tr, y_tr, w_tr = self.X[train], self.y[train], split['weights'][train]

            step = 'fit'
            automl = AutoML()
            automl.fit(X_tr, y_tr.ravel(), sample_weight=w_tr,
                       **_settings_for_rows(self.automl_settings if settings is None else settings, train))
            if getattr(automl, 'model', None) is None:
                return _failure(i, step, "AutoML returned no model")

            step = 'prediction'
            yp_tr = np.asarray(automl.predict(X_tr)).ravel()
            focal = np.asarray(automl.predict(self.X[i:i + 1])).ravel()
            if focal.size != 1 or _invalid_predictions(yp_tr) or _invalid_predictions(focal):
                raise ValueError("AutoML returned missing or non-finite predictions")

            rec = {
                'location_index': i,
                'focal_pred': focal[0],
                'focal_true': np.asarray(self.y[i]).ravel()[0],
                'n_train': int(len(train)),
            }
            if self.task == 'classification':
                yt_tr = y_tr.ravel()
                rec['train_accuracy'] = float(np.sum(w_tr * (yt_tr == yp_tr)) / np.sum(w_tr))
                rec['train_precision'], rec['train_recall'], rec['train_f1'] = self._macro_prf(yt_tr, yp_tr, w_tr)
            else:
                yt_tr = y_tr.ravel().astype(float)
                rec['train_r2'] = (float(r2_score(yt_tr, yp_tr, sample_weight=w_tr, force_finite=False))
                                   if _target_varies(yt_tr, w_tr) else np.nan)
                rec['train_rmse'] = self._weighted_rmse(yt_tr, yp_tr, w_tr)

            neighbours = np.union1d(train, [i])
            focal_row = int(np.searchsorted(neighbours, i))
            if neighbours[focal_row] != i or len(neighbours) != len(train) + 1:
                raise RuntimeError("the location's row is not in its explained neighbourhood")
            rec.update({
                'model': automl,
                'raw_estimator': getattr(automl.model, 'estimator', automl.model),
                'estimator_name': automl.best_estimator,
                'neighbor_indices': neighbours.tolist(),
                'focal_row': focal_row,
                'X_neighbors_values': self.X[neighbours].tolist(),
                'y_neighbors_values': self.y[neighbours].tolist(),
                'weights_neighbors': split['weights'][neighbours].tolist(),
            })

        except Exception as e:
            print(f"Error at location {i} ({step}): {str(e)}", file=sys.stderr)
            return _failure(i, step, f"{type(e).__name__}: {e}")

        if explain:
            rec.update(self._explain_holdout(rec))
        if not quiet:
            print(f"local_holdout: location {i}/{self.X.shape[0]} done")
        return rec

    def _explain_holdout(self, rec):
        neighbours = np.asarray(rec['neighbor_indices'])
        train = np.delete(neighbours, rec['focal_row'])
        values, shap_error, details = self._explain(rec['location_index'], rec['model'], self.X[neighbours], self.X[train])
        return {'raw_shap_values_neighbors': values, 'shap_error': shap_error, **details}

    def _explain_holdout_records(self, records):
        valid = [r for r in records if not r.get('failed')]
        explained = Parallel(n_jobs=self.n_jobs)(delayed(self._explain_holdout)(r) for r in valid)
        for record, shap_values in zip(valid, explained):
            record.update(shap_values)

    @staticmethod
    def _macro_prf(y_true, y_pred, w):
        scores = _macro_scores(y_true, y_pred, w)
        return scores['precision'], scores['recall'], scores['f1']
