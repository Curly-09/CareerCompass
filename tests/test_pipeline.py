"""Smoke tests for Career Compass pipeline."""
import os
import json
import joblib
import numpy as np
import pandas as pd
import pytest

ART = os.path.join(os.path.dirname(__file__), "..", "artifacts")
DATA = os.path.join(os.path.dirname(__file__), "..", "PS2_Dataset.csv")


def test_dataset_loads():
    df = pd.read_csv(DATA)
    assert df.shape == (6901, 20)
    assert df["Suggested Job Role"].nunique() == 12


def test_artifacts_exist():
    expected = [
        "preprocessor.joblib", "label_encoder.joblib", "splits.joblib",
        "model_ml.joblib", "model_dl.keras", "feature_metadata.json",
        "metrics_ml.json", "metrics_dl.json", "metrics_summary.json",
        "best_model.json", "cm_ml.png", "cm_dl.png",
    ]
    for f in expected:
        assert os.path.exists(os.path.join(ART, f)), f"Missing: {f}"


def test_preprocessor_transforms():
    pre = joblib.load(os.path.join(ART, "preprocessor.joblib"))
    le = joblib.load(os.path.join(ART, "label_encoder.joblib"))
    with open(os.path.join(ART, "feature_metadata.json")) as f:
        meta = json.load(f)
    row = {}
    for c, spec in meta["numeric"].items():
        row[c] = spec["median"]
    for c, cats in meta["ordinal"].items():
        row[c] = cats[1]
    for c, opts in meta["binary"].items():
        row[c] = opts[0]
    for c, opts in meta["nominal"].items():
        row[c] = opts[0]
    X = pre.transform(pd.DataFrame([row]))
    if hasattr(X, "toarray"):
        X = X.toarray()
    assert X.shape[1] > 0


def test_ml_model_predicts():
    model = joblib.load(os.path.join(ART, "model_ml.joblib"))
    pre = joblib.load(os.path.join(ART, "preprocessor.joblib"))
    le = joblib.load(os.path.join(ART, "label_encoder.joblib"))
    s = joblib.load(os.path.join(ART, "splits.joblib"))
    Xte = s["X_test"][:5]
    preds = model.predict(Xte)
    assert all(0 <= p < len(le.classes_) for p in preds)


def test_course_recommendations():
    from src.course_recommendations import COURSE_MAP
    assert len(COURSE_MAP) == 12
    for role, courses in COURSE_MAP.items():
        assert len(courses) == 4, f"{role} has {len(courses)} courses, expected 4"
        assert all(isinstance(c, str) for c in courses)


def test_metrics_ml_has_cv():
    with open(os.path.join(ART, "metrics_ml.json")) as f:
        m = json.load(f)
    for model_name in ["LogisticRegression", "RandomForest"]:
        assert "cv_accuracy_mean" in m[model_name], f"{model_name} missing CV mean"
        assert "cv_accuracy_std" in m[model_name], f"{model_name} missing CV std"


def test_metrics_summary_has_baseline():
    with open(os.path.join(ART, "metrics_summary.json")) as f:
        m = json.load(f)
    assert "Baseline (majority class)" in m
    assert m["Baseline (majority class)"]["macro_f1"] > 0.0
