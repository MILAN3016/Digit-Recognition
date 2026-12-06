"""Fine-tune the ANN using corrected samples saved in feedback/*.npy (mixed with MNIST).

Usage: python retrain_feedback.py
"""
import glob
import os

import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEEDBACK_DIR = os.path.join(BASE_DIR, "feedback")
MODEL_PATH = os.path.join(BASE_DIR, "model", "mnist_ann.keras")
files = glob.glob(os.path.join(FEEDBACK_DIR, "*.npy"))
if not files:
    raise SystemExit(f"No feedback samples found in {FEEDBACK_DIR}. Submit some from the website first.")

fx = np.stack([np.load(f) for f in files]).astype("float32")        # (n, 28, 28)
fy = np.array([int(os.path.basename(f).split("_")[0]) for f in files])

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# mix a random MNIST subset with the feedback samples (repeated so they matter)
idx = np.random.choice(len(x_train), 10000, replace=False)
x = np.concatenate([x_train[idx], np.repeat(fx, 5, axis=0)])
y = np.concatenate([y_train[idx], np.repeat(fy, 5)])
p = np.random.permutation(len(x))
x, y = x[p], y[p]

model = tf.keras.models.load_model(MODEL_PATH)
model.compile(tf.keras.optimizers.Adam(1e-4), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x, y, epochs=3, batch_size=64, validation_split=0.1)
print("MNIST test:", model.evaluate(x_test, y_test, verbose=0))
model.save(MODEL_PATH)
print(f"Fine-tuned with {len(files)} feedback samples. Restart the app to load the new model.")
