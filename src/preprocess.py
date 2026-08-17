"""
Career Compass - Data preprocessing pipeline.

Reads PS2_Dataset.csv, builds a scikit-learn preprocessing pipeline
(ColumnTransformer), encodes the target, splits train/test (stratified),
and saves all artifacts needed by the training scripts and the Streamlit app.

Run:  python src/preprocess.py
"""
import os, json, joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

DATA_PATH = os.environ.get("PS2_DATA", "PS2_Dataset.csv")
ART = os.environ.get("CC_ARTIFACTS", "artifacts")
os.makedirs(ART, exist_ok=True)

TARGET = "Suggested Job Role"
NUM = ["Logical quotient rating", "hackathons", "coding skills rating", "public speaking points"]
ORD = ["reading and writing skills", "memory capability score"]
ORD_CATS = [["poor", "medium", "excellent"], ["poor", "medium", "excellent"]]
BIN = ["self-learning capability?", "Extra-courses did",
       "Taken inputs from seniors or elders", "worked in teams ever?", "Introvert"]
NOM = ["certifications", "workshops", "Interested subjects", "interested career area",
       "Type of company want to settle in?", "Interested Type of Books",
       "Management or Technical", "hard/smart worker"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    for c in df.select_dtypes(include="str").columns:
        df[c] = df[c].astype(str).str.strip()
    for c in BIN:
        df[c] = df[c].str.lower().str.strip()
    return df


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM),
            ("ord", OrdinalEncoder(categories=ORD_CATS,
                                   handle_unknown="use_encoded_value",
                                   unknown_value=-1), ORD),
            ("bin", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1), BIN),
            ("nom", OneHotEncoder(handle_unknown="ignore"), NOM),
        ],
        remainder="drop",
    )


def save_metadata(df):
    """Save the option lists / ranges the Streamlit form needs."""
    meta = {"numeric": {}, "ordinal": {}, "binary": {}, "nominal": {}, "target": TARGET}
    for c in NUM:
        meta["numeric"][c] = {"min": int(df[c].min()), "max": int(df[c].max()),
                               "median": int(df[c].median())}
    for c, cats in zip(ORD, ORD_CATS):
        meta["ordinal"][c] = cats
    for c in BIN:
        meta["binary"][c] = sorted(df[c].unique().tolist())
    for c in NOM:
        meta["nominal"][c] = sorted(df[c].unique().tolist())
    with open(os.path.join(ART, "feature_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main():
    df = load_data()
    print(f"Loaded {df.shape[0]} rows x {df.shape[1]} cols")

    X = df[NUM + ORD + BIN + NOM].copy()
    y_le = LabelEncoder()
    y = y_le.fit_transform(df[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    pre = build_preprocessor()
    Xtr = pre.fit_transform(X_train)
    Xte = pre.transform(X_test)
    if hasattr(Xtr, "toarray"):
        Xtr, Xte = Xtr.toarray(), Xte.toarray()

    joblib.dump(pre, os.path.join(ART, "preprocessor.joblib"))
    joblib.dump(y_le, os.path.join(ART, "label_encoder.joblib"))
    joblib.dump({"X_train": Xtr, "X_test": Xte, "y_train": y_train, "y_test": y_test},
                os.path.join(ART, "splits.joblib"))
    save_metadata(df)

    print(f"Encoded feature matrix: {Xtr.shape[1]} features")
    print(f"Classes ({len(y_le.classes_)}): {list(y_le.classes_)}")
    print(f"Artifacts written to ./{ART}/")


if __name__ == "__main__":
    main()
