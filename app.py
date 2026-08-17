"""
Career Compass - Streamlit web app.

Collects a student's profile (all dataset features), predicts the most
suitable job role using the trained model, and recommends courses for that
career.

Run locally:  streamlit run app.py
(Deploy on Streamlit Community Cloud by pointing it at this repo + app.py.)
"""
import os, json, joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.course_recommendations import recommend_courses

ART = os.environ.get("CC_ARTIFACTS", "artifacts")

st.set_page_config(page_title="Career Compass", page_icon="🧭", layout="centered")


@st.cache_resource
def load_artifacts():
    pre = joblib.load(os.path.join(ART, "preprocessor.joblib"))
    le = joblib.load(os.path.join(ART, "label_encoder.joblib"))
    with open(os.path.join(ART, "feature_metadata.json")) as f:
        meta = json.load(f)
    model = joblib.load(os.path.join(ART, "model_ml.joblib"))
    return pre, le, meta, model


def main():
    st.title("Career Compass")
    st.caption("ML-based career prediction & course recommendation for students")

    try:
        with st.spinner("Loading model artifacts..."):
            pre, le, meta, model = load_artifacts()
    except FileNotFoundError as e:
        st.error(
            f"Artifacts not found: `{e.filename}`\n\n"
            "Run the full pipeline first:\n"
            "```bash\n"
            "python src/preprocess.py\n"
            "python src/train_ml.py\n"
            "python src/evaluate.py\n"
            "```"
        )
        st.stop()
    except Exception as e:
        st.error(f"Failed to load artifacts: {e}")
        st.stop()

    st.subheader("Tell us about yourself")
    inputs = {}

    with st.form("profile"):
        st.markdown("**Aptitude ratings**")
        for c, spec in meta["numeric"].items():
            inputs[c] = st.slider(c, spec["min"], spec["max"], spec["median"])

        st.markdown("**Skills & self-assessment**")
        for c, cats in meta["ordinal"].items():
            inputs[c] = st.selectbox(c, cats, index=1)
        for c, opts in meta["binary"].items():
            inputs[c] = st.radio(c, opts, horizontal=True)

        st.markdown("**Interests & preferences**")
        for c, opts in meta["nominal"].items():
            inputs[c] = st.selectbox(c, opts)

        submitted = st.form_submit_button("Predict my career 🚀")

    if submitted:
        row = pd.DataFrame([inputs])
        with st.spinner("Predicting..."):
            X = pre.transform(row)
            if hasattr(X, "toarray"):
                X = X.toarray()
            pred_idx = int(model.predict(X)[0])
            role = le.inverse_transform([pred_idx])[0]

        st.success(f"### Suggested Job Role: **{role}**")

        # Confidence / top-3 when the model supports probabilities
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            top = np.argsort(proba)[::-1][:3]
            st.markdown("**Top matches:**")
            for i in top:
                st.write(f"- {le.inverse_transform([i])[0]} — {proba[i]*100:.1f}%")

        st.subheader("Recommended courses")
        for course in recommend_courses(role):
            st.write(f"- {course}")

        st.info("Note: this dataset has weak feature-to-role signal, so "
                "predicted confidence is intentionally modest. See the project "
                "report for the full accuracy discussion.")


if __name__ == "__main__":
    main()
    
  