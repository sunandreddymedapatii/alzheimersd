import os

DATASET = "dataset"

print("\n📂 Inside dataset:\n")

if not os.path.exists(DATASET):
    print("❌ dataset folder NOT FOUND")
else:
    for item in os.listdir(DATASET):
        path = os.path.join(DATASET, item)
        print("➡️", item, "| files:", len(os.listdir(path)))