# 🌿 Kloris - Potato Leaf Disease Detection

Kloris is a deep learning web application that detects diseases in potato leaves from an uploaded image.

## Features

- Upload a potato leaf image
- Predicts the disease using a trained CNN model
- Displays prediction confidence
- FastAPI backend
- React frontend

## Technologies Used

- Python
- TensorFlow / Keras
- FastAPI
- React
- NumPy
- Pillow

## Model

- Convolutional Neural Network (CNN)
- Trained on potato leaf disease dataset
- Supports:
  - Early Blight
  - Late Blight
  - Healthy

## Project Structure

```
API/
frontend/
models/
```

## Running Locally

### Backend

```bash
cd API
uvicorn main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm start
```

## Live Backend

https://kloris-9j96.onrender.com

## Author

Prasoon Singh
