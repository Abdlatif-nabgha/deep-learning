import os
import tensorflow as tf
import streamlit as st
import numpy as np
from PIL import Image

def get_model_path():
    for p in ["model/model_fruits.h5", "model_fruits.h5", os.path.join(os.path.dirname(__file__), "model", "model_fruits.h5")]:
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return "model/model_fruits.h5"

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(get_model_path())
    return model

model = load_model()
classes = ['Apple', 'Banana', 'Orange']

st.title('Fruit Classifier')
st.write("Upload an image of a fruit to identify if it's a Banana, an Apple, or an Orange")
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_container_width=True)

    img = image.resize((32, 32))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class = classes[np.argmax(predictions[0])]
    confidence = float(np.max(predictions[0])) * 100

    st.subheader("Predictions Results")
    st.success(f"Predicted fruit: **{predicted_class}**")
    st.write(f"Confidence Score: **{confidence:.2f}%**")

    st.write("### Class predictions")
    for i, label in enumerate(classes):
        st.success(f"{label} : {predictions[0][i]*100:.2f}%")
else:
    st.info("Please upload an image of a fruit to identify it")

