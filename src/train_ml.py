"""
Career Compass - Classical ML training.

Trains and compares Logistic Regression and Random Forest on the encoded
splits produced by preprocess.py, then saves the best classical model.

Run:  python src/train_ml.py   (run preprocess.py first)
"""
import os, json, joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score

SEED = 42
ART = os.environ.get("CC_ARTIFACTS", "artifacts")


def main():
    s = joblib.load(os.path.join(ART, "splits.joblib"))
    Xtr, Xte, ytr, yte = s["X_train"], s["X_test"], s["y_train"], s["y_test"]
    le = joblib.load(os.path.join(ART, "label_encoder.joblib"))

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=12,
                                               min_samples_leaf=5, n_jobs=-1,
                                               random_state=SEED,
                                               class_weight="balanced"),
    }

    results = {}
    best_name, best_acc, best_model = None, -1.0, None
    for name, m in models.items():
        # 5-fold stratified cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        cv_scores = cross_val_score(m, Xtr, ytr, cv=cv, scoring="accuracy", n_jobs=-1)
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        acc = accuracy_score(yte, pred)
        f1 = f1_score(yte, pred, average="macro")
        results[name] = {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(f1), 4),
            "cv_accuracy_mean": round(float(cv_mean), 4),
            "cv_accuracy_std": round(float(cv_std), 4),
        }
        print(f"\n=== {name} ===")
        print(f"CV accuracy: {cv_mean:.4f} (+/- {cv_std:.4f})")
        print(f"Test accuracy={acc:.4f}  macro_f1={f1:.4f}")
        print(classification_report(yte, pred, target_names=le.classes_, zero_division=0))
        if acc > best_acc:
            best_name, best_acc, best_model = name, acc, m

    joblib.dump(best_model, os.path.join(ART, "model_ml.joblib"))
    results["best"] = best_name
    with open(os.path.join(ART, "metrics_ml.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nBest classical model: {best_name} (accuracy={best_acc:.4f}) -> model_ml.joblib")


if __name__ == "__main__":
    main()
