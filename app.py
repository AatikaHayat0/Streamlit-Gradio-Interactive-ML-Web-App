"""
Project 05: Interactive Titanic Survival Prediction Web App (Streamlit)
Loads a trained Scikit-Learn DecisionTreeClassifier via joblib, validates user inputs,
displays real-time survival probabilities, explains decision rules, and compares
what-if scenarios across passenger ticket classes.
"""

import json
import math
from pathlib import Path
from typing import Tuple, List, Dict, Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Exact feature order used during model training — must never diverge
FEATURES: List[str] = ["pclass", "sex", "age", "fare"]
MODEL_PATH = Path(__file__).parent / "model.joblib"
METADATA_PATH = Path(__file__).parent / "model_metadata.json"

CLASS_LABELS: Dict[int, str] = {
    1: "1st Class — Upper Deck (Luxury)",
    2: "2nd Class — Middle Deck (Standard)",
    3: "3rd Class — Lower Deck (Economy)",
}

PRESETS: Dict[str, Dict[str, Any]] = {
    "Custom Passenger": {"pclass": 2, "sex": "female", "age": 29, "fare": 32},
    "1st Class Female (High Survival)": {"pclass": 1, "sex": "female", "age": 28, "fare": 120},
    "3rd Class Male (Low Survival)": {"pclass": 3, "sex": "male", "age": 24, "fare": 8},
    "Child in 2nd Class": {"pclass": 2, "sex": "male", "age": 7, "fare": 26},
}

st.set_page_config(
    page_title="Titanic Survival Predictor | ML Web App",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model(model_file: str = str(MODEL_PATH)):
    """Load the serialized Scikit-Learn model once and cache it across reruns."""
    path = Path(model_file)
    if not path.exists():
        raise FileNotFoundError(f"Saved model file not found at: {path}")
    loaded = joblib.load(path)
    if not hasattr(loaded, "predict_proba"):
        raise ValueError("Loaded artifact does not support predict_proba().")
    return loaded


@st.cache_data
def load_metadata(meta_file: str = str(METADATA_PATH)) -> Dict[str, Any]:
    """Load optional model diagnostics metadata if present."""
    path = Path(meta_file)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def validate_inputs(pclass: int, sex: str, age: float, fare: float) -> Tuple[bool, str]:
    """Validate user inputs before building the prediction DataFrame."""
    if pclass not in (1, 2, 3):
        return False, "Ticket class must be 1, 2, or 3."
    if sex not in ("female", "male"):
        return False, "Sex must be either 'female' or 'male'."
    if age is None or math.isnan(age) or math.isinf(age) or not (0 <= age <= 120):
        return False, "Age must be a valid number between 0 and 120 years."
    if fare is None or math.isnan(fare) or math.isinf(fare) or not (0 <= fare <= 1000):
        return False, "Fare paid must be a valid amount between $0 and $1,000."
    return True, ""


def build_feature_row(pclass: int, sex: str, age: float, fare: float) -> pd.DataFrame:
    """Create a strictly ordered single-row DataFrame matching training FEATURES."""
    sex_encoded = 1 if sex == "female" else 0
    return pd.DataFrame(
        [[int(pclass), int(sex_encoded), float(age), float(fare)]],
        columns=FEATURES,
    )


def explain_decision_path(model, input_df: pd.DataFrame) -> List[str]:
    """Extract human-readable decision rules traversed by this passenger in the tree."""
    if not hasattr(model, "tree_"):
        return []

    tree = model.tree_
    node_indicator = model.decision_path(input_df)
    node_index = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]

    friendly_names = {
        "pclass": "Ticket Class",
        "sex": "Sex (1=Female, 0=Male)",
        "age": "Age (years)",
        "fare": "Fare Paid ($)",
    }

    rules: List[str] = []
    for node_id in node_index:
        if tree.children_left[node_id] == tree.children_right[node_id]:
            # Leaf node
            counts = tree.value[node_id][0]
            total = counts.sum()
            surv_pct = (counts[1] / total * 100.0) if total > 0 else 0.0
            rules.append(
                f"Reached decision leaf ({int(total)} historical training samples -> {surv_pct:.1f}% survived)."
            )
        else:
            feat_idx = tree.feature[node_id]
            feat_key = FEATURES[feat_idx]
            threshold = tree.threshold[node_id]
            val = float(input_df.iloc[0, feat_idx])

            if feat_key == "sex":
                label = "Female" if val == 1 else "Male"
                rules.append(f"Passenger Sex is **{label}**")
            elif feat_key == "pclass":
                op = "<=" if val <= threshold else ">"
                rules.append(f"Ticket Class ({int(val)}) {op} {threshold:.2f}")
            elif feat_key == "fare":
                op = "<=" if val <= threshold else ">"
                rules.append(f"Fare Paid (${val:.2f}) {op} ${threshold:.2f}")
            else:
                op = "<=" if val <= threshold else ">"
                rules.append(f"{friendly_names[feat_key]} ({val:.1f}) {op} {threshold:.1f}")
    return rules


def main():
    # Custom lightweight styling for clean visual hierarchy
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: #F4F7FB;
            border: 1px solid #DCE4EF;
            border-radius: 10px;
            padding: 14px 18px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🚢 Would This Passenger Have Survived the Titanic?")
    st.markdown(
        "An interactive Machine Learning web app powered by **Scikit-Learn** and **Streamlit**. "
        "Adjust passenger attributes below to compute real-time survival probabilities and inspect the decision tree's reasoning."
    )

    # Load model safely with friendly recovery option if missing
    try:
        model = load_model()
    except FileNotFoundError:
        st.error(
            "⚠️ **Model file (`model.joblib`) is missing.** "
            "Please run `python train_model.py` first or click the button below to generate it now."
        )
        if st.button("Train & Generate model.joblib Now", type="primary"):
            from train_model import train_and_save

            train_and_save(str(MODEL_PATH), str(METADATA_PATH))
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()
        st.stop()
    except Exception as exc:
        st.error(f"⚠️ Unable to load the saved model artifact: {exc}")
        st.stop()

    metadata = load_metadata()
    hist_avg = float(metadata.get("historical_survival_rate", 0.406))

    # Top Model Diagnostics Strip
    if metadata:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model Algorithm", "Decision Tree (d=4)")
        m2.metric("Unseen Test Accuracy", f"{metadata.get('test_accuracy', 0.75):.1%}")
        m3.metric("Baseline Accuracy", f"{metadata.get('baseline_accuracy', 0.55):.1%}")
        m4.metric("Training Records", f"{metadata.get('dataset_rows', 714)} passengers")

    st.divider()

    # Sidebar: Quick Historical Presets & Model Info
    with st.sidebar:
        st.header("⚡ Quick Test Profiles")
        st.caption("Select a preset passenger profile or customize inputs on the main screen.")
        selected_preset = st.selectbox("Choose a passenger profile", list(PRESETS.keys()))
        preset_vals = PRESETS[selected_preset]

        st.divider()
        st.subheader("📊 Feature Importance")
        importances = metadata.get(
            "feature_importances",
            {"sex": 0.63, "pclass": 0.20, "age": 0.09, "fare": 0.08},
        )
        imp_df = (
            pd.DataFrame({
                "Feature": ["Sex", "Ticket Class", "Age", "Fare Paid"],
                "Importance": [
                    importances.get("sex", 0.0),
                    importances.get("pclass", 0.0),
                    importances.get("age", 0.0),
                    importances.get("fare", 0.0),
                ],
            })
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        st.dataframe(
            imp_df.style.format({"Importance": "{:.1%}"}),
            use_container_width=True,
            hide_index=True,
        )

    # Main Two-Column Interactive Workspace
    col_inputs, col_results = st.columns([1.05, 1.25], gap="large")

    with col_inputs:
        st.subheader("1. Passenger Details")

        pclass = st.selectbox(
            "Ticket Class (`pclass`)",
            options=[1, 2, 3],
            index=[1, 2, 3].index(preset_vals["pclass"]),
            format_func=lambda c: CLASS_LABELS[c],
            help="1st Class = Upper deck luxury cabins; 3rd Class = Lower deck economy.",
        )

        sex = st.radio(
            "Passenger Sex (`sex`)",
            options=["female", "male"],
            index=["female", "male"].index(preset_vals["sex"]),
            horizontal=True,
            format_func=lambda s: "Female" if s == "female" else "Male",
        )

        age = st.slider(
            "Age in Years (`age`)",
            min_value=1,
            max_value=80,
            value=int(preset_vals["age"]),
            step=1,
            help="Children under 12 had higher evacuation priority.",
        )

        fare = st.slider(
            "Ticket Fare Paid in USD (`fare`)",
            min_value=0,
            max_value=515,
            value=int(preset_vals["fare"]),
            step=1,
            help="Typical 1912 fares: ~$8 (3rd Class), ~$20 (2nd Class), ~$80+ (1st Class).",
        )

        predict_clicked = st.button("Predict Survival Probability", type="primary", use_container_width=True)

    # Validate inputs & compute prediction
    is_valid, err_msg = validate_inputs(pclass, sex, age, fare)

    with col_results:
        st.subheader("2. Prediction & Model Explanation")

        if not is_valid:
            st.warning(f"Invalid input detected: {err_msg}")
            st.stop()

        input_df = build_feature_row(pclass, sex, age, fare)

        try:
            proba = float(model.predict_proba(input_df)[0][1])
            pred_class = int(model.predict(input_df)[0])
        except Exception as exc:
            st.error(f"Prediction failed due to unexpected model input: {exc}")
            st.stop()

        # Primary KPI Metrics
        k1, k2 = st.columns(2)
        k1.metric(
            label="Estimated Chance of Survival",
            value=f"{proba:.1%}",
            delta=f"{(proba - hist_avg):+.1%} vs. average passenger",
        )
        outcome_label = "Likely Survived (1)" if pred_class == 1 else "Unlikely to Survive (0)"
        k2.metric(
            label="Predicted Classification",
            value=outcome_label,
            delta=f"Confidence: {max(proba, 1.0 - proba):.1%}",
            delta_color="off",
        )

        st.progress(min(max(proba, 0.0), 1.0))

        if predict_clicked:
            st.success("Prediction updated for your selected passenger profile!")

        # What-If Analysis Across Ticket Classes
        st.markdown("#### What-If Comparison: Same Passenger Across Ticket Classes")
        what_if_rows = []
        for cls_option in [1, 2, 3]:
            row_df = build_feature_row(cls_option, sex, age, fare)
            cls_prob = float(model.predict_proba(row_df)[0][1])
            what_if_rows.append({
                "Ticket Class": f"Class {cls_option}",
                "Survival Probability (%)": round(cls_prob * 100, 1),
            })
        what_if_df = pd.DataFrame(what_if_rows).set_index("Ticket Class")
        st.bar_chart(what_if_df, height=200)

        # Decision Tree Path Explanation
        with st.expander("🔍 How did the Decision Tree make this prediction?", expanded=True):
            rules = explain_decision_path(model, input_df)
            for idx, rule in enumerate(rules, start=1):
                st.markdown(f"{idx}. {rule}")

    st.divider()
    st.caption(
        "Educational Exercise Disclaimer: This prediction comes from a Scikit-Learn Decision Tree classifier "
        "(max_depth=4) trained on historical 1912 RMS Titanic passenger data (features: ticket class, sex, age, and fare). "
        "It illustrates supervised machine learning deployment and is not real-world advice."
    )


if __name__ == "__main__":
    main()
