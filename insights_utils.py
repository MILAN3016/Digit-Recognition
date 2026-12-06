"""Shared helper: saves charts and metrics after training (used by the Insights page)."""
import io
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_IMG_DIR = os.path.join(BASE_DIR, "static", "img")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(STATIC_IMG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def save_reports(name, model, history, x_test, y_test):
    """Save accuracy/loss curves, confusion matrix and a metrics JSON for one model."""
    h = history.history

    plt.figure(figsize=(5, 3.5))
    plt.plot(h["accuracy"], label="train")
    plt.plot(h["val_accuracy"], label="validation")
    plt.title(f"{name.upper()} accuracy")
    plt.xlabel("epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, f"{name}_accuracy.png"), dpi=110)
    plt.close()

    plt.figure(figsize=(5, 3.5))
    plt.plot(h["loss"], label="train")
    plt.plot(h["val_loss"], label="validation")
    plt.title(f"{name.upper()} loss")
    plt.xlabel("epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, f"{name}_loss.png"), dpi=110)
    plt.close()

    pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(cm).plot(cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{name.upper()} confusion matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMG_DIR, f"{name}_confusion.png"), dpi=110)
    plt.close()

    # most confused digit pairs (true -> predicted)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(
        ((int(i), int(j), int(off[i, j])) for i in range(10) for j in range(10) if off[i, j] > 0),
        key=lambda t: -t[2],
    )[:5]

    buf = io.StringIO()
    model.summary(print_fn=lambda line, **kw: buf.write(line + "\n"))

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    metrics = {
        "name": name,
        "test_accuracy": round(float(acc) * 100, 2),
        "test_loss": round(float(loss), 4),
        "params": int(model.count_params()),
        "epochs": len(h["accuracy"]),
        "top_confusions": [{"true": a, "pred": b, "count": c} for a, b, c in pairs],
        "summary": buf.getvalue(),
    }
    with open(os.path.join(MODEL_DIR, f"metrics_{name}.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{name}] test accuracy: {metrics['test_accuracy']}%")
    return metrics
