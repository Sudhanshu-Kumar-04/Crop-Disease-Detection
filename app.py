from flask import Flask, request, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import pickle
import os
from disease_info import disease_details   # ✅ NEW

app = Flask(__name__)

MODEL_PATH = "crop_disease_model.keras"
CLASSES_PATH = "class_names.pkl"
IMAGE_SIZE = 256

# Load model + classes
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "rb") as f:
        class_names = pickle.load(f)
    print("✅ Model + class names loaded")
except Exception as e:
    print(f"❌ Error loading model or class names: {e}")
    model = None
    class_names = []


def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return arr


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return "❌ Model not loaded", 500

    if "file" not in request.files:
        return render_template("index.html", error="No file uploaded")

    file = request.files["file"]

    if file.filename == "":
        return render_template("index.html", error="No file selected")

    try:
        # Save uploaded file
        upload_path = "static/uploads"
        os.makedirs(upload_path, exist_ok=True)
        save_path = os.path.join(upload_path, file.filename)
        file.save(save_path)

        # Preprocess
        with open(save_path, "rb") as f:
            image_bytes = f.read()

        processed = preprocess_image(image_bytes)

        # Predict
        preds = model.predict(processed)
        top_idx = np.argmax(preds[0])
        top_prob = float(preds[0][top_idx])
        top_class = class_names[top_idx]

        top5 = [
            (class_names[i], float(preds[0][i]))
            for i in preds[0].argsort()[::-1][:5]
        ]

        # ✅ Disease info
        info = disease_details.get(top_class, {
            "disease": "Unknown",
            "description": "No data available.",
            "treatment": ["No treatment listed."]
        })

        return render_template(
            "index.html",
            top_class=top_class,
            top_prob=top_prob,
            top5=top5,
            file_url="/" + save_path,
            disease_info=info
        )

    except Exception as e:
        return f"❌ Error: {e}", 500


if __name__ == "__main__":
    app.run(debug=True)
