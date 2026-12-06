import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import FEATURES, load_data  # noqa: E402


def _predict(age, salary):
    model = joblib.load(ROOT / "model.pkl")
    scaler = joblib.load(ROOT / "scaler.pkl")
    row = scaler.transform(pd.DataFrame([[age, salary]], columns=FEATURES))
    return model.predict(row)[0], model.predict_proba(row)[0]


def test_data_is_clean():
    X, y = load_data()
    assert X.notna().all().all()
    assert set(y.unique()) <= {0, 1}
    assert list(X.columns) == FEATURES


def test_probabilities_sum_to_one():
    _, proba = _predict(40, 60000)
    assert abs(proba.sum() - 1) < 1e-9


def test_young_customer_does_not_buy():
    label, _ = _predict(20, 50000)
    assert label == 0


def test_model_accuracy_reasonable():
    model = joblib.load(ROOT / "model.pkl")
    scaler = joblib.load(ROOT / "scaler.pkl")
    X, y = load_data()
    assert model.score(scaler.transform(X), y) > 0.8
