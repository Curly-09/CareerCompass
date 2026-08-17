"""
Career Compass - Model evaluation & comparison.

Loads the trained ML and DL models, evaluates both on the held-out test set,
saves confusion-matrix plots + a metrics summary, and records which model is
best (written to artifacts/best_model.json for the app to consume).

Run:  python src/evaluate.py   (run preprocess.py, train_ml.py, train_dl.py first)
"""
import os, json, joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)

ART = os.environ.get("CC_ARTIFACTS", "artifacts")


def plot_cm(cm, classes, title, path):
    plt.figure(figsize=(9, 8))
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=90, fontsize=7)
    plt.yticks(ticks, classes, fontsize=7)
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


def main():
    s = joblib.load(os.path.join(ART, "splits.joblib"))
    Xtr, Xte, ytr, yte = s["X_train"], s["X_test"], s["y_train"], s["y_test"]
    le = joblib.load(os.path.join(ART, "label_encoder.joblib"))
    classes = list(le.classes_)
    n_classes = len(classes)
    summary = {}

    # Majority-class baseline
    from collections import Counter
    most_common_val = Counter(yte).most_common(1)[0][0]
    most_common_count = Counter(yte).most_common(1)[0][1]
    baseline_acc = most_common_count / len(yte)
    y_pred_baseline = np.full_like(yte, most_common_val)
    baseline_f1 = f1_score(yte, y_pred_baseline, average="macro", zero_division=0)
    summary["Baseline (majority class)"] = {
        "accuracy": round(float(baseline_acc), 4),
        "macro_f1": round(float(baseline_f1), 4),
    }
    print(f"Majority-class baseline: accuracy={baseline_acc:.4f} "
          f"({most_common_count}/{len(yte)} samples)  macro_f1={baseline_f1:.4f}")

    # Classical ML
    ml = joblib.load(os.path.join(ART, "model_ml.joblib"))
    ml_pred = ml.predict(Xte)
    summary["ML"] = {"accuracy": round(float(accuracy_score(yte, ml_pred)), 4),
                      "macro_f1": round(float(f1_score(yte, ml_pred, average="macro")), 4)}
    plot_cm(confusion_matrix(yte, ml_pred), classes,
            "Confusion Matrix - ML", os.path.join(ART, "cm_ml.png"))

    # Deep Learning (required — problem statement mandates DL comparison)
    dl_path = os.path.join(ART, "model_dl.keras")
    if not os.path.exists(dl_path):
        raise FileNotFoundError(
            f"DL model not found at {dl_path}. "
            "Run 'python src/train_dl.py' first. "
            "Deep learning is a required deliverable per the problem statement."
        )
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    dl = tf.keras.models.load_model(dl_path)
    dl_pred = dl.predict(Xte).argmax(axis=1)
    summary["DL"] = {"accuracy": round(float(accuracy_score(yte, dl_pred)), 4),
                      "macro_f1": round(float(f1_score(yte, dl_pred, average="macro")), 4)}
    plot_cm(confusion_matrix(yte, dl_pred), classes,
            "Confusion Matrix - DL", os.path.join(ART, "cm_dl.png"))

    print("Model comparison:")
    for k, v in summary.items():
        print(f"  {k}: acc={v['accuracy']}  macro_f1={v['macro_f1']}")
    # Exclude baseline from "best model" selection
    model_keys = [k for k in summary if k != "Baseline (majority class)"]
    best = max(model_keys, key=lambda k: summary[k]["accuracy"])
    with open(os.path.join(ART, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ART, "best_model.json"), "w") as f:
        json.dump({"best": best,
                    "artifact": "model_ml.joblib" if best == "ML" else "model_dl.keras"}, f, indent=2)

    print(f"\nBest model: {best} (acc={summary[best]['accuracy']})")
    print(f"Baseline:   {summary['Baseline (majority class)']['accuracy']}")
    if summary[best]["accuracy"] <= summary["Baseline (majority class)"]["accuracy"]:
        print("WARNING: Best model does not beat the majority-class baseline.")
    print("\nDetailed ML report:")
    print(classification_report(yte, ml_pred, target_names=classes, zero_division=0))


if __name__ == "__main__":
    main()
