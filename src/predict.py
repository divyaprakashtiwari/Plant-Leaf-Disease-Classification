import json
import re
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

MODEL = keras.models.load_model(RES / "final_model.keras")
CLASS_NAMES = json.load(open(RES / "class_names.json"))
INFO = json.load(open(RES / "model_info.json"))
IMG = INFO["img_size"]
CONF_THRESHOLD = INFO["confidence_threshold"]


def pretty(name: str) -> str:
    return re.sub(r"_+", " ", name).replace("Tomato Tomato", "Tomato").strip()


def preprocess(image: Image.Image) -> np.ndarray:
    """Same steps as training: RGB, tf.image.resize, raw 0-255 values."""
    arr = np.array(image.convert("RGB"), dtype=np.float32)
    arr = tf.image.resize(arr, (IMG, IMG)).numpy()
    return np.expand_dims(arr, 0)


def predict(image: Image.Image, top_k: int = 3):
    probs = MODEL.predict(preprocess(image), verbose=0)[0]
    order = np.argsort(probs)[::-1][:top_k]
    top = [(pretty(CLASS_NAMES[i]), float(probs[i])) for i in order]
    return top, bool(top[0][1] >= CONF_THRESHOLD)