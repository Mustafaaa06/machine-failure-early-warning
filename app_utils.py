"""Pure helper functions for the Streamlit app (no Streamlit import -> easy to unit-test)."""
import math

import numpy as np
import pandas as pd

RAW_FIELDS = ["Air_temperature_K", "Process_temperature_K", "Rotational_speed_rpm", "Torque_Nm", "Tool_wear_min"]

LABELS = {
    "Air_temperature_K": ("Air temperature", "K"),
    "Process_temperature_K": ("Process temperature", "K"),
    "Rotational_speed_rpm": ("Rotational speed", "rpm"),
    "Torque_Nm": ("Torque", "Nm"),
    "Tool_wear_min": ("Tool wear", "min"),
    "Temp_diff": ("Temperature difference (process - air)", "K"),
    "Power": ("Mechanical power proxy (torque x speed)", "Nm*rpm"),
}

# Hard physical limits: anything outside is rejected (typing error / sensor fault), regardless of training range.
HARD_LIMITS = {
    "Air_temperature_K": (250.0, 350.0),
    "Process_temperature_K": (250.0, 350.0),
    "Rotational_speed_rpm": (1.0, 10000.0),
    "Torque_Nm": (0.0, 500.0),
    "Tool_wear_min": (0.0, 1000.0),
}


def _is_number(v):
    if v is None or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def validate_inputs(values, meta):
    """Return (errors, warnings). `values` maps Type + the five raw sensor names to user input.

    errors   -> block the prediction (missing, non-numeric, impossible, unknown category)
    warnings -> allowed, but the value lies outside the range seen in training (extrapolation)
    """
    errors, warnings = [], []
    categories = meta["categories"]["Type"]

    t = values.get("Type")
    if t is None or t == "":
        errors.append("Machine quality type is required.")
    elif t not in categories:
        errors.append(f"Unknown machine quality type '{t}'. Allowed values: {', '.join(categories)}.")

    for f in RAW_FIELDS:
        label, unit = LABELS[f]
        v = values.get(f)
        if v is None or (isinstance(v, str) and v.strip() == ""):
            errors.append(f"{label} is required (missing entry).")
            continue
        if not _is_number(v):
            errors.append(f"{label} must be a finite number (got '{v}').")
            continue
        lo, hi = HARD_LIMITS[f]
        if not lo <= float(v) <= hi:
            errors.append(f"{label} = {v} {unit} is outside the physically plausible range {lo:g}-{hi:g} {unit}.")
            continue
        r = meta["input_ranges"][f]
        if not r["min"] <= float(v) <= r["max"]:
            warnings.append(f"{label} = {v:g} {unit} is outside the range seen in training "
                            f"({r['min']:g}-{r['max']:g} {unit}); the prediction is an extrapolation and less reliable.")

    if not errors:
        if float(values["Process_temperature_K"]) <= float(values["Air_temperature_K"]):
            errors.append("Process temperature must be higher than air temperature "
                          "(this never happens in the training data).")
        else:
            d = float(values["Process_temperature_K"]) - float(values["Air_temperature_K"])
            r = meta["temp_diff_range"]
            if not r["min"] <= d <= r["max"]:
                warnings.append(f"Temperature difference {d:.1f} K is outside the training range "
                                f"({r['min']:.1f}-{r['max']:.1f} K).")
    return errors, warnings


def build_input_frame(values, meta):
    """One-row DataFrame with EXACTLY the training schema (column names and order) incl. engineered features."""
    row = {"Type": values["Type"]}
    for f in RAW_FIELDS:
        row[f] = float(values[f])
    row["Temp_diff"] = row["Process_temperature_K"] - row["Air_temperature_K"]
    row["Power"] = row["Torque_Nm"] * row["Rotational_speed_rpm"]
    return pd.DataFrame([row])[meta["feature_schema"]["columns"]]


def clean_feature_name(n):
    return n.replace("num__", "").replace("cat__", "")


def explain_in_words(feature_names, shap_values, input_row, top_k=3):
    """Plain-language sentences for the top_k features by |SHAP| (log-odds)."""
    order = np.argsort(-np.abs(shap_values))[:top_k]
    sentences = []
    for i in order:
        name = clean_feature_name(feature_names[i])
        direction = "raises" if shap_values[i] > 0 else "lowers"
        if name.startswith("Type_"):
            what = f"Product quality type {input_row['Type']}"
        else:
            label, unit = LABELS[name]
            what = f"{label} = {float(input_row[name]):,.1f} {unit}"
        sentences.append(f"**{what}** {direction} the risk score (SHAP {shap_values[i]:+.2f}).")
    return sentences
