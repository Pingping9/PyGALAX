"""
Bandwidth selection methods.
"""

from collections.abc import Mapping

import numpy as np
np.float = float
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score
from flaml import AutoML
import libpysal
from esda import Moran
from scipy import stats

from .kernel import Kernel, is_geographic

# FLAML and estimator fit arguments that supply validation data from outside the training neighbours.
VALIDATION_SETTINGS = {'X_val', 'y_val', 'sample_weight_val', 'groups_val', 'eval_set'}


def check_search_range(bw_min, bw_max, step, n_samples, n_vars, largest_allowed=None):
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}.")
    if bw_min > bw_max or (largest_allowed is not None and bw_max > largest_allowed):
        raise ValueError(f"Cannot search bandwidths {bw_min} to {bw_max} with {n_samples} observations and "
                         f"{n_vars} predictors. Provide a numeric bw, or more observations or fewer predictors.")


def bandwidth_candidates(coords, n_vars, bw_min=None, bw_max=None, step=None, fixed=False, spherical=False, largest_count=None):
    """
    Candidate bandwidths shared by ISA and the performance-based search.

    Parameters
    ----------
    coords : array
        Spatial coordinates
    n_vars : int
        Number of predictors
    bw_min, bw_max : int or float, optional
        Search bounds, as neighbour counts (adaptive) or distances (fixed)
    step : int, float or None, optional
        Step between candidates. None (default) is 1 for an adaptive bandwidth and for a
        fixed one with both bounds given, and one candidate per default count between the
        ends of a fixed range with a missing bound.
    fixed : bool, optional
        Whether the bandwidth is a fixed distance
    spherical : bool, optional
        Whether distances are great-circle distances
    largest_count : int, optional
        Largest neighbour count the caller can use

    Returns
    -------
    list
        Candidate bandwidths in increasing order
    """
    coords = np.asarray(coords)
    n_samples = len(coords)
    k_min = max(round(n_samples * 0.05), n_vars + 2, 20)
    k_max = max(round(n_samples * 0.95), n_vars + 2)
    if not fixed:
        step = 1 if step is None else step
        bw_min = k_min if bw_min is None else bw_min
        bw_max = k_max if bw_max is None else bw_max
        check_search_range(bw_min, bw_max, step, n_samples, n_vars, largest_count)
        return list(range(bw_min, bw_max + 1, step))
    if bw_min is not None and bw_max is not None:
        step = 1 if step is None else step
        check_search_range(bw_min, bw_max, step, n_samples, n_vars)
        return [bw_min + step * j for j in range(int(np.floor((bw_max - bw_min) / step + 1e-9)) + 1)]
    check_search_range(k_min, k_max, 1, n_samples, n_vars, n_samples)
    distances = np.sort([Kernel(c, coords, 1.0, fixed=True, spherical=spherical).local_cdist() for c in coords], axis=1)
    low = distances[:, k_min - 1].max() * (1 + 1e-7) if bw_min is None else bw_min
    high = distances[:, k_max - 1].max() * (1 + 1e-7) if bw_max is None else bw_max
    check_search_range(low, high, 1 if step is None else step, n_samples, n_vars)
    if step is None:
        return [float(d) for d in np.linspace(low, high, k_max - k_min + 1)]
    return [float(low + step * j) for j in range(int(np.floor((high - low) / step + 1e-9)) + 1)]


def check_class_sizes(weights, y_values, min_samples):
    """
    Check if each location has at least two classes and each present class 
    has at least min_samples samples within its bandwidth.
    
    Parameters
    ----------
    weights : array
        Weight matrix for current bandwidth
    y_values : array
        Target values
    min_samples : int
        Minimum required samples per class
        
    Returns
    -------
    bool
        True if class size requirements are met
    """
    n_locations = len(y_values)
    all_valid = True
    problem_locations = []

    for i in range(n_locations):
        if isinstance(weights, libpysal.weights.KNN):
            neighbor_indices = weights.neighbors[i]
        else:
            neighbor_indices = np.where(weights[i] > 0)[0]

        if len(neighbor_indices) == 0:
            all_valid = False
            problem_locations.append({
                'location': i,
                'problems': ['No neighbors found within bandwidth'],
                'class_counts': {}
            })
            continue

        neighbor_classes = y_values[neighbor_indices]

        unique_local_classes, class_counts = np.unique(neighbor_classes, return_counts=True)
        class_count_dict = dict(zip(unique_local_classes, class_counts))

        location_valid = True
        problems = []

        # Check requirements:
        # 1. At least 2 classes present
        if len(unique_local_classes) < 2:
            location_valid = False
            problems.append(f"Only {len(unique_local_classes)} classes present")

        # 2. Each present class must have at least min_samples samples
        insufficient_classes = []
        for cls, count in class_count_dict.items():
            if count < min_samples:
                location_valid = False
                insufficient_classes.append((cls, count))

        if insufficient_classes:
            problems.append(f"Classes with insufficient samples: {insufficient_classes}")

        if not location_valid:
            all_valid = False
            problem_locations.append({
                'location': i,
                'problems': problems,
                'class_counts': class_count_dict
            })

    if not all_valid:
        print(f"\nFound {len(problem_locations)} locations with class size issues:")
        for loc in problem_locations[:5]:
            print(f"Location {loc['location']}:")
            print(f"  Problems: {', '.join(loc['problems'])}")
            print(f"  Class counts: {loc['class_counts']}")
        if len(problem_locations) > 5:
            print(f"... and {len(problem_locations) - 5} more locations with issues")

    return all_valid


def _two_sided_p(z):
    return 2.0 * (stats.norm.sf(z) if z > 0 else stats.norm.cdf(z))


def search_bw_lw_ISA(X, y, coords, bw_min=None, bw_max=None, step=None, kernel='bisquare', fixed=False, task='regression', min_samples_per_class=5, spherical=None):
    """
    Search for optimal bandwidth using Incremental Spatial Autocorrelation (ISA).

    Parameters
    ----------
    X : array
        Independent variables
    y : array
        Dependent variable
    coords : array
        Spatial coordinates
    bw_min : int, optional
        Minimum bandwidth to consider
    bw_max : int, optional
        Maximum bandwidth to consider
    step : int, float or None, optional
        Step between candidate bandwidths; None (default) as in bandwidth_candidates
    kernel : str, optional
        Not used by ISA, whose weights are binary; kept for compatibility
    fixed : bool, optional
        Whether to use fixed or adaptive bandwidth
    task : str, optional
        Type of task: 'regression' or 'classification'
    min_samples_per_class : int, optional
        Minimum required samples per class
    spherical : bool or None, optional
        Distance metric. None (default) auto-detects geographic (longitude/latitude)
        coordinates and uses great-circle distance, Euclidean otherwise; True forces
        great-circle distance, False forces Euclidean.

    Returns
    -------
    tuple
        (optimal bandwidth, Moran's I, p-value); for classification the classes' mean
        Moran's I and the p-value of their mean z-score
    """
    n_samples = X.shape[0]
    n_vars = X.shape[1]
    coords_array = np.array(coords)
    spherical = is_geographic(coords_array) if spherical is None else bool(spherical)

    candidates = bandwidth_candidates(coords_array, n_vars, bw_min, bw_max, step, fixed, spherical,
                                      None if fixed else n_samples - 1)

    print("\nStarting ISA bandwidth search:")
    print(f"- Minimum bandwidth: {candidates[0]}")
    print(f"- Maximum bandwidth: {candidates[-1]}")
    print(f"- Candidates: {len(candidates)}")
    if task == 'classification':
        print(f"- Minimum samples per class: {min_samples_per_class}")
    print("-" * 50)

    if spherical:
        kd = libpysal.cg.KDTree(coords_array, distance_metric='Arc', radius=libpysal.cg.RADIUS_EARTH_KM)
    else:
        kd = libpysal.cg.KDTree(coords_array)

    bandwidth_list = []
    moran_I_list = []
    z_score_list = []
    p_value_list = []

    if task == 'classification':
        print("Task: Classification")
        print(f"Number of samples: {len(y)}")
        print(f"Unique classes: {np.unique(y)}")
        y_reshaped = y.reshape(-1, 1)
        encoder = OneHotEncoder(sparse_output=False)
        y_onehot = encoder.fit_transform(y_reshaped)
        n_classes = y_onehot.shape[1]
        print(f"Number of classes: {n_classes}")
        print("-" * 50)

    total_bandwidths = len(candidates)
    accepted_bandwidths = 0

    for number, current_bw in enumerate(candidates, 1):
        print(f"\nTesting bandwidth {current_bw} ({number}/{total_bandwidths})...")
        if fixed:
            band = np.zeros((len(y), len(y)))
            for i in range(len(y)):
                distances = Kernel(coords_array[i], coords_array, current_bw, fixed=True, spherical=spherical).local_cdist()
                band[i] = distances < current_bw
            np.fill_diagonal(band, 0.0)
            w_check = band
            w_moran = libpysal.weights.full2W(band)
        else:
            w = libpysal.weights.KNN(kd, current_bw)
            w_check = w.full()[0]
            w_moran = w

        if task == 'classification':
            has_enough_samples = check_class_sizes(w_check, y, min_samples_per_class)
            if not has_enough_samples:
                print(f"x Bandwidth {current_bw} rejected: insufficient samples per class")
                continue

            accepted_bandwidths += 1
            print(f"- Bandwidth {current_bw} accepted: class size requirements met")

            morans = []
            zscores = []
            for class_idx in range(n_classes):
                class_values = y_onehot[:, class_idx]
                moran = Moran(class_values, w_moran)
                morans.append(moran.I)
                zscores.append(moran.z_norm)
            moran_I = np.mean(morans)
            z_score = np.mean(zscores)
            p_value = _two_sided_p(z_score)
        else:
            moran = Moran(y, w_moran)
            moran_I = moran.I
            z_score = moran.z_norm
            p_value = moran.p_norm
            pass

        bandwidth_list.append(current_bw)
        moran_I_list.append(moran_I)
        z_score_list.append(z_score)
        p_value_list.append(p_value)

    print("\nBandwidth search completed:")
    print(f"- Tested {total_bandwidths} bandwidths")
    if task == 'classification':
        print(f"- {accepted_bandwidths} bandwidths accepted")
        print(f"- {total_bandwidths - accepted_bandwidths} bandwidths rejected")

    if not bandwidth_list:
        raise ValueError("No bandwidth found that satisfies the minimum class size requirements")

    significant_indices = [i for i, p in enumerate(p_value_list) if p < 0.05]
    if not significant_indices:
        raise ValueError("No significant bandwidth found")

    max_index = max(significant_indices, key=lambda i: z_score_list[i])
    found_bandwidth = bandwidth_list[max_index]
    found_moran_I = moran_I_list[max_index]
    found_p_value = p_value_list[max_index]

    print(f"\nOptimal bandwidth found: {found_bandwidth}")
    print(f"Moran's I: {found_moran_I:.4f}")
    print(f"p-value: {found_p_value:.4f}")

    return found_bandwidth, found_moran_I, found_p_value


def loo_candidate_rejection(w, y, n_vars, task, min_samples_per_class):
    """
    Both evaluation modes apply these rules before training.

    Parameters
    ----------
    w : array
        The candidate's kernel weights
    y : array
        Dependent variable
    n_vars : int
        Number of predictors
    task : str
        'regression' or 'classification'
    min_samples_per_class : int
        Minimum samples per present class within every neighbourhood (classification)

    Returns
    -------
    str or None
        The reason for rejecting the candidate, or None if it can be scored
    """
    counts = np.count_nonzero(w > 0, axis=1)
    if not np.isfinite(w).all() or np.any(counts < 2):
        return "some locations have no usable neighbours"
    if task == 'classification' and not check_class_sizes(w, y, min_samples_per_class):
        return "insufficient samples per class"
    short = np.flatnonzero(counts < n_vars + 2)
    if short.size:
        return f"location {short[0]} has fewer than {n_vars + 2} neighbours"
    return None


def search_bandwidth(X, y, coords, automl_settings, bw_min=None, bw_max=None, step=None, kernel='bisquare', fixed=False, n_jobs=None, task='regression', min_samples_per_class=5, spherical=None):
    """
    Choose the bandwidth by leave-one-out AutoML performance.

    Parameters
    ----------
    X : array
        Independent variables
    y : array
        Dependent variable
    coords : array
        Spatial coordinates
    automl_settings : dict
        AutoML configuration parameters
    bw_min : int, optional
        Minimum bandwidth to consider
    bw_max : int, optional
        Maximum bandwidth to consider
    step : int, float or None, optional
        Step between candidate bandwidths; None (default) as in bandwidth_candidates
    kernel : str, optional
        Kernel function to use
    fixed : bool, optional
        Whether to use fixed or adaptive bandwidth
    n_jobs : int, optional
        Number of parallel jobs
    task : str, optional
        Type of task: 'regression' or 'classification'
    min_samples_per_class : int, optional
        Minimum required samples per class
    spherical : bool or None, optional
        Distance metric. None (default) auto-detects geographic (longitude/latitude)
        coordinates and uses great-circle distance, Euclidean otherwise; True forces
        great-circle distance, False forces Euclidean.

    Returns
    -------
    dict
        Search results including optimal bandwidth
    """
    from .model import _invalid_predictions, _settings_for_rows

    given = sorted(VALIDATION_SETTINGS.intersection(automl_settings))
    by_estimator = automl_settings.get('fit_kwargs_by_estimator')
    if isinstance(by_estimator, Mapping):
        given += [f"fit_kwargs_by_estimator[{name!r}][{key!r}]" for name, kwargs in by_estimator.items()
                  if isinstance(kwargs, Mapping) for key in sorted(VALIDATION_SETTINGS.intersection(kwargs))]
    if given:
        raise ValueError(f"The leave-one-out bandwidth search cannot use external validation data ({', '.join(given)}).")

    n_jobs = n_jobs if n_jobs is not None else 4

    n_samples = X.shape[0]
    n_vars = X.shape[1]
    spherical = is_geographic(np.asarray(coords)) if spherical is None else bool(spherical)

    candidates = bandwidth_candidates(coords, n_vars, bw_min, bw_max, step, fixed, spherical, None if fixed else n_samples)

    def evaluate_bandwidth(bw):
        focal_predictions = []

        w = np.zeros((n_samples, n_samples))
        with np.errstate(divide='ignore', invalid='ignore'):
            for i in range(n_samples):
                kernel_obj = Kernel(coords[i], coords, bw, fixed=fixed, function=kernel, spherical=spherical)
                w[i] = kernel_obj.kernel

        rejection = loo_candidate_rejection(w, y, n_vars, task, min_samples_per_class)
        if rejection is not None:
            print(f"Bandwidth {bw} rejected: {rejection}")
            return float('-inf')

        for i in range(n_samples):
            mask = w[i] > 0
            mask[i] = False

            try:
                automl = AutoML()
                automl.fit(X[mask], y[mask].ravel(), sample_weight=w[i][mask], **_settings_for_rows(automl_settings, mask))
                if getattr(automl, 'model', None) is None:
                    raise ValueError("AutoML returned no model")
                prediction = np.asarray(automl.predict(X[i:i + 1])).ravel()
                if prediction.size != 1 or _invalid_predictions(prediction):
                    raise ValueError("AutoML returned a missing or non-finite prediction")
                focal_predictions.append(prediction[0])
            except Exception as e:
                print(f"Bandwidth {bw} rejected: location {i} failed ({e})")
                return float('-inf')

        y_true, y_pred = np.ravel(y), np.asarray(focal_predictions)
        if task == 'classification':
            return float(np.mean(y_true == y_pred))
        return float(r2_score(y_true, y_pred, force_finite=False))

    bandwidth_scores = Parallel(n_jobs=n_jobs)(
        delayed(evaluate_bandwidth)(bw)
        for bw in candidates
    )

    df_scores = pd.DataFrame({
        'bandwidth': candidates,
        'score': bandwidth_scores
    })

    df_scores = df_scores[df_scores['score'] > float('-inf')]
    if df_scores.empty:
        reason = "usable neighbours at every location"
        if task == 'classification':
            reason += " and the minimum class size requirements"
        raise ValueError(f"No bandwidth found that gives {reason}")

    optimal_bw = df_scores.loc[df_scores['score'].idxmax(), 'bandwidth']

    return {
        'bandwidth_search_result': df_scores,
        'best_bandwidth': optimal_bw,
        'metric': 'accuracy' if task == 'classification' else 'r2'
    }
