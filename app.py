"""DigitAI - Handwritten digit recognition web app (Flask + TensorFlow/Keras)."""
import base64
import glob
import io
import json
import os
import time

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from PIL import Image
from scipy import ndimage

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2 MB max request
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# In production restrict this, e.g. CORS(app, origins=["https://yourdomain.com"])
CORS(app, origins=os.environ.get("CORS_ORIGINS", "*").split(","))

limiter = Limiter(get_remote_address, app=app, default_limits=["200/hour"], storage_uri="memory://")

MODEL_FILES = {
    "ann": os.path.join(BASE_DIR, "model", "mnist_ann.keras"),
    "cnn": os.path.join(BASE_DIR, "model", "mnist_cnn.keras"),
}
models_store = {}
for key, path in MODEL_FILES.items():
    if os.path.exists(path):
        models_store[key] = tf.keras.models.load_model(path)
        print(f"Loaded {key} model from {os.path.relpath(path, BASE_DIR)}")
    else:
        print(f"[warn] {os.path.relpath(path, BASE_DIR)} not found - run the matching training script.")

FEEDBACK_DIR = os.path.join(BASE_DIR, "feedback")
os.makedirs(FEEDBACK_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# Preprocessing: make the drawing look like an MNIST digit
# (crop -> fit in 20x20 -> centre by centre of mass in 28x28)
# --------------------------------------------------------------------------
def preprocess(img):
    """Return float32 array of shape (1, 28, 28) in [0, 1], or None if the canvas is empty."""
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("L")
    arr = np.array(img, dtype=np.float32)

    if arr.max() < 30:  # nothing drawn
        return None

    ys, xs = np.where(arr > 30)
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = arr.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = np.array(
        Image.fromarray(arr.astype("uint8")).resize((new_w, new_h), Image.LANCZOS),
        dtype=np.float32,
    )

    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = small

    # shift so the centre of mass is at (14, 14), like MNIST
    cy, cx = ndimage.center_of_mass(canvas)
    if not (np.isnan(cy) or np.isnan(cx)):
        canvas = ndimage.shift(canvas, (14 - cy, 14 - cx), order=1, mode="constant")

    canvas = np.clip(canvas / 255.0, 0.0, 1.0)
    return canvas.reshape(1, 28, 28).astype("float32")


def decode_image(data_url):
    return Image.open(io.BytesIO(base64.b64decode(data_url.split(",")[-1])))


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", models=list(models_store.keys()))


@app.route("/insights")
def insights():
    metrics = {}
    for f in glob.glob(os.path.join(BASE_DIR, "model", "metrics_*.json")):
        with open(f) as fh:
            m = json.load(fh)
            metrics[m["name"]] = m
    return render_template("insights.html", metrics=metrics)


@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404


@app.after_request
def security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    return resp


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
@app.route("/api/health")
@limiter.exempt
def health():
    return jsonify(status="ok", models=list(models_store.keys()))


@app.route("/api/predict", methods=["POST"])
@limiter.limit("30/minute")
def predict():
    data = request.get_json(silent=True) or {}
    name = data.get("model", "ann")
    if name not in models_store:
        return jsonify(error="Unknown model"), 400
    if "image" not in data:
        return jsonify(error="Missing image"), 400
    try:
        img = decode_image(data["image"])
        x = preprocess(img)
    except Exception:
        return jsonify(error="Invalid image"), 400
    if x is None:
        return jsonify(error="Canvas is empty - draw a digit first"), 400

    if name == "cnn":
        x = x.reshape(1, 28, 28, 1)
    probs = models_store[name].predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))
    return jsonify(
        prediction=pred,
        confidence=float(probs[pred]),
        probabilities=[float(p) for p in probs],
        model=name,
    )


@app.route("/api/feedback", methods=["POST"])
@limiter.limit("20/minute")
def feedback():
    d = request.get_json(silent=True) or {}
    label = d.get("label")
    if not isinstance(label, int) or isinstance(label, bool) or not 0 <= label <= 9:
        return jsonify(error="Label must be 0-9"), 400
    try:
        x = preprocess(decode_image(d["image"]))
    except Exception:
        return jsonify(error="Invalid image"), 400
    if x is None:
        return jsonify(error="Empty image"), 400
    np.save(os.path.join(FEEDBACK_DIR, f"{label}_{int(time.time() * 1000)}.npy"), x[0])
    return jsonify(status="saved")


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
