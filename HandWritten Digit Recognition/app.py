# app.py
import streamlit as st
from PIL import Image
import numpy as np
from keras.models import load_model

# ---------------- Load Model -----------------
MODEL_PATH = "digit_model.keras"
model = load_model(MODEL_PATH, compile=False)  # compile=False for prediction only

# ---------------- App Title -----------------
st.title("✍️ Handwritten Digit Recognition")
st.write("Upload an image of a digit (0–9) and the model will predict it.")

# ---------------- Helper Functions -----------------
def preprocess_digit(img_pil):
    """
    Convert PIL image to 28x28 grayscale array suitable for MNIST model.
    """
    gray = img_pil.convert("L")  # grayscale
    img_resized = gray.resize((28, 28))
    img_array = np.array(img_resized).astype("float32") / 255.0  # normalize
    img_array = img_array.reshape(1, 28, 28, 1)  # add batch and channel dimension
    return img_array

def predict_digit(img_array):
    """
    Predict digit from preprocessed image array.
    """
    pred = np.argmax(model.predict(img_array), axis=1)[0]
    return pred

# ---------------- Upload Image -----------------
uploaded = st.file_uploader("Upload an image (digit)", type=["png","jpg","jpeg"])
if uploaded:
    pil_img = Image.open(uploaded).convert("RGB")
    st.image(pil_img, caption="Uploaded image", width=150)
    
    # Preprocess and predict
    img_array = preprocess_digit(pil_img)
    pred = predict_digit(img_array)
    st.success(f"**Prediction:** {pred}")

# ---------------- Footer -----------------
st.write("---")
st.write("This app uses a CNN trained on the MNIST dataset.")
st.write("Developed with ❤️ using Streamlit by Vasudev Verma.")
