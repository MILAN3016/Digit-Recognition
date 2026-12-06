"""Train the ANN (dense network) on MNIST and save model/mnist_ann.keras."""
import os

import tensorflow as tf
from tensorflow.keras import layers, models

from insights_utils import save_reports

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

model = models.Sequential([
    layers.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(10, activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])

history = model.fit(x_train, y_train, epochs=12, batch_size=128, validation_split=0.1)
print(model.evaluate(x_test, y_test))
model.save(os.path.join(MODEL_DIR, "mnist_ann.keras"))
save_reports("ann", model, history, x_test, y_test)
