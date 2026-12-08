import numpy as np
from PIL import Image

IMG_SIZE = 128

def validate_image(uploaded_file):
    try:
        img = Image.open(uploaded_file)
        img.verify()
        return True
    except:
        return False

def preprocess_image(pil_img):
    img = pil_img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img