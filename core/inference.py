import tensorflow as tf
import numpy as np
import json

MODEL_PATH = "models/alzheimer_fixed.h5"

def load_model():
    print("🔄 Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded")
    return model

def load_classes():
    with open("metadata/classes.json") as f:
        classes = json.load(f)
    print("✅ Classes:", classes)
    return classes

def predict_volume(model, slices):
    preds = []

    for img_array in slices:
        p = model.predict(img_array, verbose=0)[0]
        preds.append(p)

    preds = np.array(preds)

    avg_probs = np.mean(preds, axis=0)

    idx = np.argmax(avg_probs)
    confidence = avg_probs[idx]

    print("\n========== DEBUG ==========")
    print("Probabilities:", avg_probs)
    print("Predicted Index:", idx)
    print("===========================\n")

    return avg_probs, idx, confidence