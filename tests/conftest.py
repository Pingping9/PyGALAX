"""Shared test fixtures for PyGALAX."""

import types
import numpy as np
import pytest


class FirstColumnEstimator:
    """Raw-estimator stand-in that predicts the first column, so SHAP can explain it."""

    def predict(self, X):
        return np.asarray(X)[:, 0]


class FakeAutoML:
    """Deterministic stand-in for flaml.AutoML."""
    instances = []

    def __init__(self):
        self.model = types.SimpleNamespace(estimator=FirstColumnEstimator())
        self.best_estimator = 'first_column'
        self.X_train = None
        self.sample_weight = None
        self.fit_calls = 0
        self.predict_inputs = []
        FakeAutoML.instances.append(self)

    def fit(self, X, y, sample_weight=None, **kwargs):
        self.fit_calls += 1
        self.X_train = np.asarray(X)
        self.sample_weight = None if sample_weight is None else np.asarray(sample_weight)
        self.classes_ = np.unique(np.asarray(y))

    def predict(self, X):
        X = np.asarray(X)
        self.predict_inputs.append(X.copy())
        return X[:, 0]

    def predict_proba(self, X):
        labels = np.asarray(X)[:, 0]
        return (labels[:, None] == self.classes_[None, :]).astype(float)

    def score(self, X, y, sample_weight=None):
        return 0.0


@pytest.fixture
def fake_automl(monkeypatch):
    """Patch AutoML in model and bandwidth with the deterministic fake."""
    FakeAutoML.instances = []
    monkeypatch.setattr('PyGALAX.model.AutoML', FakeAutoML)
    monkeypatch.setattr('PyGALAX.bandwidth.AutoML', FakeAutoML)
    return FakeAutoML


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: runs real FLAML (deselect with -m 'not slow')")
