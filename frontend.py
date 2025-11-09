import streamlit as st  #streamlit

from PIL import Image   #pillow
import numpy as np
import joblib


model=joblib.load(r"D:\Evolve IT\Project_Image_classifaction\dtc_model_trained.pkl")




# create function class predict
# create function class predict
def class_predict(image):
    ary = np.array(image).flatten()
    ary_df = pd.DataFrame([ary]).T
    pred = model.predict(ary_df)
    return pred
# Get Image from user 
file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
if file:
    image = Image.open(file)
    st.image(image, caption='Uploaded Image', use_column_width=True)

    # Get user input for processing options
    st.sidebar.header("Processing Options")
    grayscale = st.sidebar.checkbox("Convert to Grayscale")
    resize=st.sidebar.checkbox("resize 100*100")
    rotate_angle = st.sidebar.slider("Rotate Angle", 0, 360, 0)

    # Process the image based on user input
    if grayscale:
        image = image.convert("L")
    
    if rotate_angle != 0:
        image = image.rotate(rotate_angle)
    if resize :
        image=image.resize((100,100))

    # Display processed image
    st.image(image, caption='Processed Image', use_column_width=True)
