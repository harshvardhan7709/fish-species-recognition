"""
Fish Species Classifier - local web app
Run:  python app.py
Open: http://localhost:5000
"""
import io
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from PIL import Image

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "fish_model.keras"
CLASSES_PATH = BASE_DIR / "class_names.json"

# Fallback = alphabetical order of the dataset folders (what Keras uses).
# Better: use class_names.json created by save_model_snippet.py
DEFAULT_CLASSES = [
    "Black Sea Sprat", "Gilt Head Bream", "Hourse Mackerel",
    "Red Mullet", "Red Sea Bream", "Sea Bass",
    "Shrimp", "Striped Red Mullet", "Trout",
]

if CLASSES_PATH.exists():
    CLASS_NAMES = json.loads(CLASSES_PATH.read_text())
else:
    print("WARNING: class_names.json not found, using default class order.")
    CLASS_NAMES = DEFAULT_CLASSES

if not MODEL_PATH.exists():
    raise SystemExit(
        f"Model file not found: {MODEL_PATH}\n"
        "Run save_model_snippet.py code at the end of your notebook first, "
        "then copy fish_model.keras next to app.py."
    )

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded. Classes:", CLASS_NAMES)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Same preprocessing as the notebook: 224x224 RGB + MobileNetV2 scaling."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


@app.route("/")
def index():
    return render_template("index.html", classes=CLASS_NAMES)


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="No image uploaded."), 400
    try:
        x = preprocess(file.read())
    except Exception:
        return jsonify(error="Could not read that file as an image."), 400

    probs = model.predict(x, verbose=0)[0]
    order = np.argsort(probs)[::-1]
    results = [
        {"label": CLASS_NAMES[i], "confidence": float(probs[i])} for i in order
    ]
    return jsonify(prediction=results[0], all=results)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
