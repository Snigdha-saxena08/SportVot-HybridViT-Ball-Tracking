
# demo/streamlit_app.py
import streamlit as st
from demo.gradio_app import detect_image
import numpy as np
from PIL import Image

st.title('HybridViT Ball Detection Demo')
uploaded = st.file_uploader('Upload an image', type=['png','jpg','jpeg'])
if uploaded is not None:
    img = Image.open(uploaded).convert('RGB')
    arr = np.array(img)
    res = detect_image(arr)
    st.image(res, channels='RGB')
