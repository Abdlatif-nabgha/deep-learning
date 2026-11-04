import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==============================================================================
# 1. Page Configuration & Custom Theme
# ==============================================================================
st.set_page_config(
    page_title="FruitVision - Classification CNN",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Glassmorphism UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Hero Gradient Title */
    .hero-title {
        background: linear-gradient(135deg, #FF6B6B 0%, #FFA502 50%, #2ED573 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        color: #888888;
        font-size: 1.15rem;
        font-weight: 400;
        margin-bottom: 1.8rem;
    }

    /* Prediction Card */
    .prediction-card {
        background: linear-gradient(135deg, rgba(255, 107, 107, 0.12) 0%, rgba(255, 165, 2, 0.12) 100%);
        border: 1px solid rgba(255, 107, 107, 0.35);
        border-radius: 20px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(255, 107, 107, 0.15);
    }

    .prediction-title {
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #FFA502;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .prediction-value {
        font-size: 2.5rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 6px;
    }

    .confidence-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 50px;
        background: linear-gradient(90deg, #FF6B6B, #FFA502);
        color: white;
        font-weight: 700;
        font-size: 1rem;
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.4);
    }

    /* Probability Bars */
    .prob-container {
        margin-bottom: 14px;
    }

    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.95rem;
        font-weight: 600;
        margin-bottom: 6px;
    }

    .prob-bar-bg {
        background: rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        height: 12px;
        overflow: hidden;
    }

    .prob-bar-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 0.6s ease;
    }

    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(46, 213, 115, 0.15);
        color: #2ED573;
        border: 1px solid rgba(46, 213, 115, 0.3);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. Model & Dataset Configuration
# ==============================================================================
IMG_SIZE = 32

FRUIT_DATA = {
    "Apple": {"emoji": "🍎", "fr": "Pomme", "color": "#FF4757"},
    "Banana": {"emoji": "🍌", "fr": "Banane", "color": "#ECCC68"},
    "Orange": {"emoji": "🍊", "fr": "Orange", "color": "#FFA502"}
}

CLASSES = list(FRUIT_DATA.keys())

def get_model_path():
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "model_fruits.h5"),
        "model/model_fruits.h5",
        "CNN_streamlit/model/model_fruits.h5",
        "model_fruits.h5",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_fruits.h5")
    ]
    for c in candidates:
        if os.path.exists(c) and os.path.getsize(c) > 0:
            return c
    return "model/model_fruits.h5"

@st.cache_resource(show_spinner="Chargement du modèle CNN de classification des fruits...")
def load_model():
    return tf.keras.models.load_model(get_model_path())

model = load_model()

# ==============================================================================
# 3. Sidebar
# ==============================================================================
with st.sidebar:
    st.image("https://images.unsplash.com/photo-1619566636858-adf3ef46400b?w=400&auto=format&fit=crop&q=80", use_container_width=True)
    st.title("🍎 FruitVision AI")
    st.markdown('<div class="status-badge">● Modèle CNN Actif</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.subheader("📋 Fruits Pris en Charge")
    for key, val in FRUIT_DATA.items():
        st.write(f"{val['emoji']} **{key}** *({val['fr']})*")

    st.markdown("---")
    st.subheader("ℹ️ Spécifications du Modèle")
    st.markdown(f"""
    - **Architecture** : CNN (Réseau Convolutif)
    - **Résolution d'entrée** : `{IMG_SIZE} x {IMG_SIZE} x 3`
    - **Classes de sortie** : `3 fruits`
    """)

# ==============================================================================
# 4. Main Page Header
# ==============================================================================
st.markdown('<div class="hero-title">🍎 FruitVision Classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Identification automatique des fruits (Pomme, Banane, Orange) par intelligence artificielle (CNN).</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Déposez ou sélectionnez une photo d'un fruit (JPG, PNG, JPEG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
    help="Importez une photo claire d'un fruit pour une identification optimale."
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col_img, col_pred = st.columns([1, 1.2], gap="large")

    with col_img:
        st.markdown("### 📷 Image Importée")
        st.image(image, use_container_width=True, caption=f"Dimensions : {image.size[0]}x{image.size[1]} px")

    with col_pred:
        st.markdown("### 🔬 Résultat de l'analyse")

        with st.spinner("Analyse de l'image en cours..."):
            img_resized = image.resize((IMG_SIZE, IMG_SIZE))
            img_array = np.array(img_resized, dtype=np.float32)
            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(img_array, verbose=0)[0]
            predicted_index = int(np.argmax(predictions))
            predicted_class = CLASSES[predicted_index]
            confidence = float(predictions[predicted_index]) * 100
            info = FRUIT_DATA[predicted_class]

        # Top Prediction Card
        st.markdown(f"""
        <div class="prediction-card">
            <div class="prediction-title">Fruit Détecté</div>
            <div class="prediction-value">{info['emoji']} {predicted_class}</div>
            <div style="color: #bbb; margin-bottom: 12px; font-size: 1rem;"><i>{info['fr']}</i></div>
            <div class="confidence-badge">Score : {confidence:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 📊 Distribution des probabilités")

        for idx, label in enumerate(CLASSES):
            prob = float(predictions[idx]) * 100
            bar_color = FRUIT_DATA[label]["color"]
            emoji = FRUIT_DATA[label]["emoji"]
            fr_name = FRUIT_DATA[label]["fr"]

            st.markdown(f"""
            <div class="prob-container">
                <div class="prob-header">
                    <span>{emoji} <b>{label}</b> <span style="color:#888; font-size:0.85rem;">({fr_name})</span></span>
                    <span style="color: {bar_color}; font-weight:700;">{prob:.2f}%</span>
                </div>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width: {prob:.1f}%; background: {bar_color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="background: rgba(255,255,255,0.03); border: 2px dashed rgba(255,255,255,0.15); border-radius: 16px; padding: 48px; text-align: center; margin-top: 1rem;">
        <span style="font-size: 3rem;">🍎 🍌 🍊</span>
        <h3 style="margin-top: 12px; font-weight: 700;">Aucune image sélectionnée</h3>
        <p style="color: #888; max-width: 500px; margin: 0 auto;">
            Glissez-déposez une photo de pomme, banane ou orange ci-dessus pour lancer la classification instantanée.
        </p>
    </div>
    """, unsafe_allow_html=True)
