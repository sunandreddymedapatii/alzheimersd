import tensorflow as tf
import numpy as np
import cv2
import os

# -----------------------------
# LOAD MODEL (BEST VERSION)
# -----------------------------

MODEL_PATH = "models/best_model.h5"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ Model not found. Train the model first.")

model = tf.keras.models.load_model(MODEL_PATH)


# -----------------------------
# CLASS LABELS (MUST MATCH TRAINING ORDER)
# -----------------------------

classes = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented"
]


# -----------------------------
# PREPROCESS FUNCTION
# -----------------------------

def preprocess_image(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"❌ File not found: {image_path}")

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"❌ Invalid image: {image_path}")

    img = cv2.resize(img, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    return img


# -----------------------------
# EVALUATION FUNCTION
# -----------------------------

correct = 0
total = 0


def evaluate_folder(folder_path, label_index, num_samples=10):
    global correct, total

    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"❌ Folder not found: {folder_path}")

    files = os.listdir(folder_path)[:num_samples]

    print(f"\n📂 Testing: {folder_path}")

    for file in files:
        image_path = os.path.join(folder_path, file)

        try:
            img_array = preprocess_image(image_path)
            predictions = model.predict(img_array, verbose=0)[0]

            pred_index = np.argmax(predictions)
            confidence = predictions[pred_index] * 100

            total += 1

            if pred_index == label_index:
                correct += 1
                status = "✅"
            else:
                status = "❌"

            print(f"{status} {file} → {classes[pred_index]} ({round(confidence,2)}%)")

        except Exception as e:
            print(f"⚠️ Skipped {file}: {str(e)}")


# -----------------------------
# RUN EVALUATION
# -----------------------------

if __name__ == "__main__":

    print("\n🔍 Evaluating Model Performance\n")

    evaluate_folder("dataset/Mild Demented", 0)
    evaluate_folder("dataset/Moderate Demented", 1)
    evaluate_folder("dataset/Non Demented", 2)
    evaluate_folder("dataset/Very Mild Demented", 3)

    print("\n" + "="*50)
    print("📊 FINAL ACCURACY:", round((correct / total) * 100, 2), "%")
    print("="*50)