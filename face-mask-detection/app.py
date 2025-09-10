# app.py
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

# Load trained model
MODEL_PATH = "mask_model.h5"
model = load_model(MODEL_PATH)

st.title("😷 Real-Time Face Mask Detection")
st.write("Turn on your webcam and check if you are wearing a mask.")

# Helper: preprocess image
def preprocess_image(image):
    img = image.resize((128, 128))  # same size as training
    img = ImageOps.fit(img, (128, 128))
    img_array = np.array(img) / 255.0  # normalize
    img_array = np.expand_dims(img_array, axis=0)  # add batch dim
    return img_array

# Webcam input
camera_image = st.camera_input("Take a picture")

if camera_image is not None:
    # Convert to PIL image
    image = Image.open(camera_image).convert("RGB")
    st.image(image, caption="Captured Image", use_column_width=True)

    # Preprocess and predict
    img_array = preprocess_image(image)
    prediction = model.predict(img_array)[0][0]

    if prediction < 0.5:
        st.success("✅ With Mask")
    else:
        st.error("❌ Without Mask")
st.write("Model Confidence: {:.2f}%".format((1 - prediction) * 100 if prediction < 0.5 else prediction * 100))
st.write("Developed by Vasudev Verma with Streamlit and TensorFlow")
# Early stopping