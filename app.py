import json
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
import shap
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app_utils import (LABELS, RAW_FIELDS, build_input_frame, clean_feature_name,  # noqa: E402
                       explain_in_words, validate_inputs)

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "best_pipeline.joblib"
META_PATH = BASE / "models" / "model_metadata.json"

st.set_page_config(page_title="Machine Failure Early Warning", page_icon="⚙️", layout="wide")


# ----------------------------------------------------------------------------- load artefacts
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    pipeline = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    expected = meta["feature_schema"]["columns"]
    if list(pipeline.feature_names_in_) != expected:
        raise ValueError(f"Feature schema mismatch: pipeline expects {list(pipeline.feature_names_in_)}, "
                         f"metadata says {expected}.")
    explainer = shap.TreeExplainer(pipeline.named_steps["classifier"])
    return pipeline, meta, explainer


try:
    pipeline, meta, explainer = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `notebooks/01_pipeline_and_xai.ipynb` from top to bottom first "
             "(it creates `models/best_pipeline.joblib` and `models/model_metadata.json`).")
    st.stop()
except Exception as exc:  # corrupt file, library-version mismatch, schema mismatch ...
    st.error("The model files exist but could not be loaded. Install the versions in `requirements.txt` "
             "or re-run the notebook to regenerate them.")
    with st.expander("Technical details"):
        st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

THRESHOLD = meta["decision_threshold"]
RANGES = meta["input_ranges"]

# ----------------------------------------------------------------------------- header
st.title("⚙️ Machine Failure Early Warning System")
st.markdown("Estimate the **failure risk** of an industrial machine from its sensor readings, with "
            "**Explainable AI (SHAP)** showing which readings drive the result.")

# ----------------------------------------------------------------------------- sidebar: inputs
EXAMPLES = {
    "Custom values": None,
    "Typical healthy operation": dict(Type="M", Air_temperature_K=300.0, Process_temperature_K=310.0,
                                      Rotational_speed_rpm=1500, Torque_Nm=40.0, Tool_wear_min=100),
    "Heat-dissipation risk (low temp. difference, low speed)": dict(Type="L", Air_temperature_K=303.7,
                                                                    Process_temperature_K=312.1,
                                                                    Rotational_speed_rpm=1363, Torque_Nm=51.8,
                                                                    Tool_wear_min=90),
    "Overstrain risk (worn tool, high torque)": dict(Type="L", Air_temperature_K=299.0, Process_temperature_K=309.0,
                                                     Rotational_speed_rpm=1350, Torque_Nm=62.0, Tool_wear_min=215),
}
DEFAULTS = {"Type": "M", **{k: RANGES[k]["median"] for k in RANGES}}
DEFAULTS["Rotational_speed_rpm"] = int(DEFAULTS["Rotational_speed_rpm"])
DEFAULTS["Tool_wear_min"] = int(DEFAULTS["Tool_wear_min"])
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def load_example():
    ex = EXAMPLES[st.session_state["example"]]
    if ex:
        for k, v in ex.items():
            st.session_state[k] = v


st.sidebar.header("Sensor readings")
st.sidebar.selectbox("Load an example (optional)", list(EXAMPLES), key="example", on_change=load_example)

with st.sidebar.form("inputs"):
    st.selectbox("Machine quality type", options=meta["categories"]["Type"], key="Type",
                 help="L = low, M = medium, H = high quality product variant")
    st.number_input("Air temperature [K]", min_value=280.0, max_value=320.0, step=0.1, key="Air_temperature_K",
                    help=f"Training range: {RANGES['Air_temperature_K']['min']:g}-{RANGES['Air_temperature_K']['max']:g} K")
    st.number_input("Process temperature [K]", min_value=280.0, max_value=330.0, step=0.1,
                    key="Process_temperature_K",
                    help=f"Training range: {RANGES['Process_temperature_K']['min']:g}-{RANGES['Process_temperature_K']['max']:g} K")
    st.number_input("Rotational speed [rpm]", min_value=500, max_value=5000, step=10, key="Rotational_speed_rpm",
                    help=f"Training range: {RANGES['Rotational_speed_rpm']['min']:g}-{RANGES['Rotational_speed_rpm']['max']:g} rpm")
    st.number_input("Torque [Nm]", min_value=1.0, max_value=150.0, step=0.5, key="Torque_Nm",
                    help=f"Training range: {RANGES['Torque_Nm']['min']:g}-{RANGES['Torque_Nm']['max']:g} Nm")
    st.number_input("Tool wear [min]", min_value=0, max_value=500, step=5, key="Tool_wear_min",
                    help=f"Training range: {RANGES['Tool_wear_min']['min']:g}-{RANGES['Tool_wear_min']['max']:g} min")
    submitted = st.form_submit_button("Predict failure risk", type="primary")

st.sidebar.caption("Data: AI4I 2020 Predictive Maintenance (UCI, CC BY 4.0) - synthetic data. "
                   "Decision-support prototype, not a safety system.")

# ----------------------------------------------------------------------------- prediction
if not submitted:
    st.info("Enter the sensor readings in the sidebar (or load an example) and press **Predict failure risk**.")
else:
    values = {k: st.session_state.get(k) for k in ["Type", *RAW_FIELDS]}
    errors, warnings = validate_inputs(values, meta)

    if errors:
        for e in errors:
            st.error("⛔ " + e)
        st.stop()
    for w in warnings:
        st.warning("⚠️ " + w)

    try:
        input_df = build_input_frame(values, meta)
        assert list(input_df.columns) == list(pipeline.feature_names_in_), "input schema != training schema"
        score = float(pipeline.predict_proba(input_df)[0, 1])
        is_failure = score >= THRESHOLD
    except Exception as exc:
        st.error("The prediction could not be computed for these inputs. Please check the values and try again.")
        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")
        st.stop()

    col1, col2 = st.columns([1, 1.6])
    with col1:
        st.subheader("Prediction result")
        if is_failure:
            st.error("🚨 **HIGH RISK - failure likely.** Inspect this machine / tool.")
        else:
            st.success("✅ **NORMAL - no failure expected** for these readings.")
        st.metric("Failure risk score (0-1)", f"{score:.3f}")
        st.progress(min(max(score, 0.0), 1.0))
        st.caption(f"Alert threshold: {THRESHOLD:.2f}. This is a **model score, not a calibrated probability** - "
                   "the model was trained with class weights, so e.g. 0.70 does not mean a 70 % chance of failure "
                   "(see the reliability analysis in the notebook). Use it to rank machines.")
        st.markdown("**Engineered indicators**")
        st.write(f"- Temperature difference: `{input_df['Temp_diff'].iloc[0]:.1f} K`")
        st.write(f"- Mechanical power proxy: `{input_df['Power'].iloc[0]:,.0f} Nm·rpm`")

    with col2:
        st.subheader("Why this result? (SHAP)")
        try:
            pre = pipeline.named_steps["preprocessor"]
            names = [clean_feature_name(n) for n in pre.get_feature_names_out()]
            transformed = pd.DataFrame(pre.transform(input_df), columns=pre.get_feature_names_out())
            sv = explainer(transformed)
            sv.feature_names = names
            fig = plt.figure(figsize=(8, 4.5))
            shap.plots.waterfall(sv[0], show=False)
            st.pyplot(plt.gcf(), clear_figure=True)
            plt.close("all")
            st.caption("Bars = contribution of each feature (log-odds units, values shown are *scaled* features). "
                       "Red pushes towards failure, blue away from it.")
            st.markdown("**In plain words - the three biggest factors:**")
            for s in explain_in_words(names, sv.values[0], input_df.iloc[0]):
                st.markdown("- " + s)
        except Exception as exc:
            st.warning("The prediction above is valid, but the explanation chart could not be produced.")
            with st.expander("Technical details"):
                st.code(f"{type(exc).__name__}: {exc}")

# ----------------------------------------------------------------------------- model card
st.divider()
with st.expander("Global importance, model performance and limitations"):
    g = pd.Series(meta["global_importance"]).sort_values()
    st.markdown("**Global feature importance** (mean |SHAP| on the test set, from the notebook)")
    st.bar_chart(g)
    m = meta["test_metrics"]
    st.markdown("**Held-out test performance:** "
                f"recall {m['recall']:.2f} · precision {m['precision']:.2f} · F1 {m['f1']:.2f} · "
                f"ROC-AUC {m['roc_auc']:.3f} · PR-AUC {m['pr_auc']:.2f}  "
                f"(only {meta['class_balance']['n_test'] * meta['class_balance']['failure_rate_pct'] / 100:.0f} failures in the test set).")
    st.markdown(
        "- Trained on **synthetic** data; real machines need re-validation.\n"
        "- Detects condition-driven failures (heat dissipation, power, overstrain) well; "
        "**random / tool-wear-onset failures are mostly missed**.\n"
        "- Inputs outside the training ranges are flagged but are extrapolations.\n"
        "- SHAP explains the model, not physical causes.")
