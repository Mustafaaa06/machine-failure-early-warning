"""Run from the project root:  python -m pytest -q   (or: python tests/test_app.py)"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app_utils import build_input_frame, validate_inputs  # noqa: E402

meta = json.loads((ROOT / "models" / "model_metadata.json").read_text())
GOOD = dict(Type="M", Air_temperature_K=300.0, Process_temperature_K=310.0,
            Rotational_speed_rpm=1500, Torque_Nm=40.0, Tool_wear_min=100)


def test_valid_input_has_no_errors():
    assert validate_inputs(GOOD, meta) == ([], [])


def test_missing_and_non_numeric_are_errors():
    e, _ = validate_inputs({**GOOD, "Torque_Nm": None, "Tool_wear_min": "abc"}, meta)
    assert len(e) == 2


def test_nan_inf_are_errors():
    e, _ = validate_inputs({**GOOD, "Torque_Nm": float("nan"), "Rotational_speed_rpm": float("inf")}, meta)
    assert len(e) == 2


def test_unknown_category_is_error():
    e, _ = validate_inputs({**GOOD, "Type": "X"}, meta)
    assert e and "Unknown" in e[0]


def test_process_below_air_is_error():
    e, _ = validate_inputs({**GOOD, "Process_temperature_K": 299.0}, meta)
    assert e


def test_out_of_training_range_is_warning_not_error():
    e, w = validate_inputs({**GOOD, "Torque_Nm": 120.0}, meta)
    assert not e and w


def test_impossible_value_is_error():
    e, _ = validate_inputs({**GOOD, "Rotational_speed_rpm": -5}, meta)
    assert e


def test_app_schema_equals_pipeline_schema_and_prediction_works():
    pipe = joblib.load(ROOT / "models" / "best_pipeline.joblib")
    X = build_input_frame(GOOD, meta)
    assert list(X.columns) == list(pipe.feature_names_in_)
    p = pipe.predict_proba(X)[0, 1]
    assert 0 <= p <= 1 and np.isfinite(p)


def test_streamlit_app_end_to_end():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.sidebar.selectbox(key="example").select("Heat-dissipation risk (low temp. difference, low speed)").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any("HIGH RISK" in e.value for e in at.error)
    # invalid combination -> friendly error, no crash
    at.sidebar.number_input(key="Process_temperature_K").set_value(290.0)
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any("higher than air" in e.value for e in at.error)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
