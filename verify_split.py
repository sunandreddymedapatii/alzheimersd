import os

print("\n📂 TRAIN DATA:\n")
for root, dirs, files in os.walk("dataset/train"):
    print(root, "→", len(files), "files")

print("\n📂 VAL DATA:\n")
for root, dirs, files in os.walk("dataset/val"):
    print(root, "→", len(files), "files")
    