"""Train the CNN on MNIST (with augmentation) and save model/mnist_cnn.keras."""
import os

import tensorflow as tf
from tensorflow.keras import layers, models

from insights_utils import save_reports

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train[..., None].astype("float32") / 255.0
x_test = x_test[..., None].astype("float32") / 255.0

aug = tf.keras.Sequential([
    layers.RandomRotation(0.08),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomZoom(0.1),
])

model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    aug,
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Flatten(), layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])

history = model.fit(x_train, y_train, epochs=12, batch_size=128, validation_split=0.1)
print(model.evaluate(x_test, y_test))
model.save(os.path.join(MODEL_DIR, "mnist_cnn.keras"))
save_reports("cnn", model, history, x_test, y_test)
