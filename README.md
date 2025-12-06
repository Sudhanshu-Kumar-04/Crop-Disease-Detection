🌾 Crop Disease Detection using Deep Learning (CNN)

A deep learning-based system that detects plant diseases from leaf images using a Convolutional Neural Network (CNN).
This project helps farmers and agricultural researchers identify diseases early and prevent crop loss.

🚀 Tech Stack

Python

TensorFlow / Keras

Flask (Web App)

OpenCV

NumPy, Pandas

HTML/CSS (for web interface)

🧠 Model Overview

The model:

Uses CNN architecture for image classification

Takes leaf images as input

Outputs the predicted disease name & confidence score

📂 Project Structure
Crop-Disease-Detection/
│
├── app.py               # Flask web application
├── api.py               # Backend logic / APIs
├── predict.py           # Prediction script
├── train_model.py       # Model training script
├── disease_info.py      # Extra helper file for disease descriptions
├── templates/
│   └── index.html       # Web interface
├── static/
│   └── uploads/         # Uploaded images
├── crop_disease_model.keras  # Trained model (ignored recommended)
├── class_names.pkl          # Class labels
└── .gitignore

🎯 Features

Upload a leaf image

Automatically detects disease

Shows confidence percentage

Fast inference using TensorFlow

Clean, simple web UI

🖼 Web App UI

Open the app

Upload a plant leaf image

View prediction instantly

▶️ How to Run Locally
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Run the Flask app
python app.py

3️⃣ Open browser
http://127.0.0.1:5000

📦 Dataset

Use PlantVillage dataset or your custom dataset.
Images should be arranged like:

Dataset/
│
├── Healthy/
└── Diseased/

📉 Model Training

To retrain the model:

python train_model.py
