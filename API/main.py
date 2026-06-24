from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import tensorflow as tf
import numpy as np
import io

app = FastAPI()

# Load trained model
model = tf.keras.models.load_model(
    "../models/potato_model.keras"
)

# Class names (must match training order)
CLASS_NAMES = [
    "Early Blight",
    "Late Blight",
    "Healthy"
]

# Health check endpoint
@app.get("/ping")
def ping():
    return {
        "message": "hello I am alive"
    }


# Prediction endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:

        # Read uploaded image
        image_bytes = await file.read()

        image = Image.open(
            io.BytesIO(image_bytes)
        )

        image = image.convert("RGB")

        # Resize to match training size
        image = image.resize((256, 256))

        image_array = np.array(image)

        image_batch = np.expand_dims(
            image_array,
            axis=0
        )

        # Run prediction
        predictions = model.predict(
            image_batch,
            verbose=0
        )

        print(predictions[0])

        probabilities = predictions[0]

        print(probabilities)

        predicted_class = CLASS_NAMES[
            np.argmax(probabilities)
        ]

        confidence = float(
            np.max(probabilities) * 100
        )

        return {
            "class": predicted_class,
            "confidence": round(confidence, 2)
        }

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid image file: {str(e)}"
        )