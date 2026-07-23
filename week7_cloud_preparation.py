import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load the trained model
MODEL_PATH = "models/potato_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

CLASS_NAMES = [
    "Early Blight",
    "Late Blight",
    "Healthy"
]

def predict(img_path):
    img = image.load_img(img_path, target_size=(256, 256))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)

    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = float(np.max(predictions) * 100)

    return predicted_class, confidence


if __name__ == "__main__":
    print("✅ Model loaded successfully.")