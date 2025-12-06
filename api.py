"""
api.py — FastAPI backend for model prediction

Run:
    pip install fastapi uvicorn pillow
    uvicorn api:app --reload --port 8000

Open docs:
    http://127.0.0.1:8000/docs
"""

import io
import pickle
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from keras.models import load_model

IMAGE_SIZE = 256
MODEL_PATH = "crop_disease_model.keras"
CLASSES_PATH = "class_names.pkl"

# Load model + classes
try:
    model = load_model(MODEL_PATH)
    with open(CLASSES_PATH, "rb") as f:
        CLASS_NAMES = pickle.load(f)
    print("✅ Model + Class Names Loaded")
except Exception as e:
    print(f"❌ Error: {e}")
    model = None
    CLASS_NAMES = []

app = FastAPI(title="Crop Disease Detection API")

def preprocess_image_bytes(data: bytes):
    img = Image.open(io.BytesIO(data)).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(img, dtype=np.float32)   # No normalization → Rescaling layer inside model
    return np.expand_dims(arr, axis=0)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    if file.content_type not in ("image/jpeg", "image/png", "image/bmp", "image/webp"):
        raise HTTPException(status_code=400, detail="Unsupported file type")

    data = await file.read()
    x = preprocess_image_bytes(data)

    preds = model.predict(x, verbose=0)[0]
    idx_sorted = preds.argsort()[::-1][:5]

    top1 = CLASS_NAMES[idx_sorted[0]]
    prob1 = float(preds[idx_sorted[0]])

    top5 = [{"class": CLASS_NAMES[i], "prob": float(preds[i])} for i in idx_sorted]

    return JSONResponse({
        "top": {"class": top1, "prob": prob1},
        "top5": top5
    })
