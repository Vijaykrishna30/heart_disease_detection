from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
import cv2
import json
from PIL import Image
import io

# -----------------------
# Load model and metadata
# -----------------------
MODEL_PATH = "heart_xray_cardiomegaly_81acc.h5"
METADATA_PATH = "model_metadata.json"
IMG_SIZE = 224

model = tf.keras.models.load_model(MODEL_PATH, compile=False)


with open(METADATA_PATH, "r") as f:
    metadata = json.load(f)

THRESHOLD = metadata["best_threshold"]
MODEL_ACCURACY = metadata["validation_accuracy"]

# -----------------------
# FastAPI app
# -----------------------
app = FastAPI(title="Cardiomegaly Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Utility: preprocess image
# -----------------------
def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# -----------------------
# Root endpoint
# -----------------------
@app.get("/")
def root():
    return {"message": "Cardiomegaly Detection API is running"}

# -----------------------
# Prediction endpoint
# -----------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()

    # Preprocess image
    image = preprocess_image(image_bytes)

    # Clinical features (dummy values since frontend not providing them yet)
    # Age normalized to 0–1, gender = 0 (female) as placeholder
    clinical_data = np.array([[0.5, 0]])

    # Prediction
    prob = model.predict([image, clinical_data])[0][0]

    if prob > THRESHOLD:
        prediction = "Cardiomegaly Detected"
        causes = [
            "High blood pressure (Hypertension)",
            "Heart valve disease",
            "Coronary artery disease",
            "Heart failure",
            "Congenital heart defects",
            "Cardiomyopathy"
        ]
    else:
        prediction = "Normal (No Cardiomegaly)"
        causes = []

    return {
        "prediction": prediction,
        "probability": round(float(prob), 3),
        "threshold": THRESHOLD,
        "model_accuracy": f"{MODEL_ACCURACY * 100:.2f}%",
        "possible_causes": causes,
        "note": "This is a screening result. Clinical confirmation is required."
    }
