"""
predict.py — CLI image prediction using your trained Keras model.

Usage:
    python predict.py path/to/leaf.jpg
"""

import argparse
import pickle
import numpy as np
from PIL import Image
from keras.models import load_model

IMAGE_SIZE = 256  

def load_class_names(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)

def preprocess_image(image_path: str):
    img = Image.open(image_path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(img, dtype=np.float32)    
    arr = np.expand_dims(arr, axis=0)      
    return arr

def predict_image(model_path: str, classes_path: str, image_path: str, top_k: int = 3):
    model = load_model(model_path)
    class_names = load_class_names(classes_path)

    x = preprocess_image(image_path)
    preds = model.predict(x, verbose=0)[0]
    idx_sorted = np.argsort(preds)[::-1][:top_k]

    results = [(class_names[i], float(preds[i])) for i in idx_sorted]
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("--model", default="crop_disease_model.keras", help="Model path")
    parser.add_argument("--classes", default="class_names.pkl", help="Class names file")
    parser.add_argument("--topk", type=int, default=3, help="Top-K predictions")
    args = parser.parse_args()

    results = predict_image(args.model, args.classes, args.image, args.topk)
    print("\nTop Predictions:")
    for label, prob in results:
        print(f"{label}: {prob:.4f}")
