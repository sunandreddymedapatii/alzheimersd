import os
import shutil
import random

SOURCE = "dataset"
TRAIN = "dataset/train"
VAL = "dataset/val"

classes = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented"
]

print("\n🚀 Starting dataset split...\n")

for c in classes:
    class_path = os.path.join(SOURCE, c)

    if not os.path.exists(class_path):
        print(f"❌ Missing folder: {c}")
        continue

    files = os.listdir(class_path)
    print(f"{c}: {len(files)} images found")

    if len(files) == 0:
        print("⚠️ Empty folder. Skipping.")
        continue

    os.makedirs(os.path.join(TRAIN, c), exist_ok=True)
    os.makedirs(os.path.join(VAL, c), exist_ok=True)

    random.shuffle(files)
    split = int(0.8 * len(files))

    train_files = files[:split]
    val_files = files[split:]

    for f in train_files:
        shutil.copy(os.path.join(class_path, f),
                    os.path.join(TRAIN, c, f))

    for f in val_files:
        shutil.copy(os.path.join(class_path, f),
                    os.path.join(VAL, c, f))

    print(f"✅ {c}: {len(train_files)} train | {len(val_files)} val")

print("\n🎯 DONE")