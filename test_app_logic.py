"""
Automated test suite validating model loading, feature ordering, input validation,
and prediction behavior for the Titanic Survival Streamlit application.
"""

import sys
import types
from pathlib import Path

# Provide a lightweight stub if pytest runs in an environment without streamlit installed
if "streamlit" not in sys.modules:
    st_stub = types.ModuleType("streamlit")
    st_stub.cache_resource = lambda fn=None, **kw: (fn if fn else (lambda f: f))
    st_stub.cache_data = lambda fn=None, **kw: (fn if fn else (lambda f: f))
    st_stub.set_page_config = lambda **kw: None
    sys.modules["streamlit"] = st_stub

from app import FEATURES, load_model, validate_inputs, build_feature_row, explain_decision_path


def test_model_file_exists_and_loads():
    model_file = Path(__file__).resolve().parent.parent / "model.joblib"
    assert model_file.exists(), "model.joblib must exist in repository root."
    model = load_model(str(model_file))
    assert hasattr(model, "predict_proba")
    assert list(model.feature_names_in_) == FEATURES


def test_input_validation():
    ok, msg = validate_inputs(1, "female", 28, 85.0)
    assert ok and msg == ""

    bad_class, _ = validate_inputs(4, "female", 28, 85.0)
    assert not bad_class

    bad_sex, _ = validate_inputs(1, "unknown", 28, 85.0)
    assert not bad_sex

    bad_age, _ = validate_inputs(1, "male", -5, 20.0)
    assert not bad_age

    bad_fare, _ = validate_inputs(2, "male", 30, -10.0)
    assert not bad_fare


def test_predictions_and_domain_sanity():
    model_file = Path(__file__).resolve().parent.parent / "model.joblib"
    model = load_model(str(model_file))

    high_surv_row = build_feature_row(pclass=1, sex="female", age=28, fare=120.0)
    low_surv_row = build_feature_row(pclass=3, sex="male", age=30, fare=8.0)

    assert list(high_surv_row.columns) == FEATURES
    prob_high = float(model.predict_proba(high_surv_row)[0][1])
    prob_low = float(model.predict_proba(low_surv_row)[0][1])

    assert 0.0 <= prob_high <= 1.0
    assert 0.0 <= prob_low <= 1.0
    assert prob_high > prob_low, "1st-class female should have higher survival probability than 3rd-class male."

    rules = explain_decision_path(model, high_surv_row)
    assert len(rules) >= 2
