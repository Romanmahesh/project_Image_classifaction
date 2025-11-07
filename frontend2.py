import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd
import joblib

# Load model
model = joblib.load(r"D:\Evolve IT\Project_Image_classifaction\dtc_model_trained.pkl")

# Function to predict class
def class_predict(image):
    ary = np.array(image).flatten()
    ary_df = pd.DataFrame([ary])
    pred = model.predict(ary_df)
    return pred[0]

# Streamlit UI
st.title("🧠 Image Classification App")
st.write("Upload an image and let the model predict its class!")

# File upload
file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if file:
    image = Image.open(file)
    st.image(image, caption='Uploaded Image', use_column_width=True)

    # Sidebar controls
    st.sidebar.header("🧩 Processing Options")
    grayscale = st.sidebar.checkbox("Convert to Grayscale")
    resize = st.sidebar.checkbox("Resize to 100x100")
    rotate_angle = st.sidebar.slider("Rotate Angle", 0, 360, 0)
    predict = st.sidebar.button("Process & Predict")

    # Image processing
    if grayscale:
        image = image.convert("L")

    if rotate_angle != 0:
        image = image.rotate(rotate_angle)

    if resize:
        image = image.resize((100, 100))

    # Display processed image
    st.image(image, caption='Processed Image', use_column_width=True)

    # Prediction
    if predict:
        if not resize:
            image = image.resize((100, 100))  # ensure model input size
        result = class_predict(image)
        st.success(f"### 🏷️ Predicted Class: **{result}**")
