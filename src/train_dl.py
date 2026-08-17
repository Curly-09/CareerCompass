"""
Career Compass - Deep Learning training (Keras feed-forward network).

Trains a softmax neural network on the encoded splits and saves it.
Required by the project workflow (compare an ML model vs a DL model).

Run:  python src/train_dl.py   (run preprocess.py first)
"""
import os, json, joblib, random
import numpy as np

SEED = 42
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf
tf.random.set_seed(SEED)
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import accuracy_score, f1_score

ART = os.environ.get("CC_ARTIFACTS", "artifacts")


def build_model(n_features, n_classes):
    model = models.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def main():
    s = joblib.load(os.path.join(ART, "splits.joblib"))
    Xtr, Xte, ytr, yte = s["X_train"], s["X_test"], s["y_train"], s["y_test"]
    le = joblib.load(os.path.join(ART, "label_encoder.joblib"))
    n_classes = len(le.classes_)

    model = build_model(Xtr.shape[1], n_classes)
    es = callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    model.fit(Xtr, ytr, validation_split=0.2, epochs=100, batch_size=64,
              callbacks=[es], verbose=2,
              shuffle=False)  # reproducibility with fixed seed

    pred = model.predict(Xte).argmax(axis=1)
    acc = accuracy_score(yte, pred)
    f1 = f1_score(yte, pred, average="macro")
    print(f"\nDL test accuracy={acc:.4f}  macro_f1={f1:.4f}")

    model.save(os.path.join(ART, "model_dl.keras"))
    with open(os.path.join(ART, "metrics_dl.json"), "w") as f:
        json.dump({"accuracy": round(float(acc), 4), "macro_f1": round(float(f1), 4)}, f, indent=2)
    print("Saved DL model -> model_dl.keras")


if __name__ == "__main__":
    main()
