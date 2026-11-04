import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==============================================================================
# 1. Page Configuration & Custom Theme
# ==============================================================================
st.set_page_config(
    page_title="FloraVision - Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern, Elegant UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Gradient Header */
    .hero-title {
        background: linear-gradient(135deg, #FF4B4B 0%, #FF85A2 50%, #7928CA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        color: #6c757d;
        font-size: 1.15rem;
        font-weight: 400;
        margin-bottom: 1.8rem;
    }

    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.08);
        backdrop-filter: blur(8px);
        margin-bottom: 1.5rem;
    }

    /* Prediction Highlight Card */
    .prediction-card {
        background: linear-gradient(135deg, rgba(255, 75, 75, 0.1) 0%, rgba(121, 40, 202, 0.12) 100%);
        border: 1px solid rgba(255, 75, 75, 0.3);
        border-radius: 20px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(255, 75, 75, 0.15);
    }

    .prediction-title {
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #FF85A2;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .prediction-value {
        font-size: 2.4rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 6px;
        text-transform: capitalize;
    }

    .confidence-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 50px;
        background: linear-gradient(90deg, #FF4B4B, #FF85A2);
        color: white;
        font-weight: 700;
        font-size: 1rem;
        box-shadow: 0 4px 15px rgba(255, 75, 75, 0.4);
    }

    /* Clean Probabilities Bars */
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
        height: 10px;
        overflow: hidden;
    }

    .prob-bar-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 0.6s ease;
    }

    /* Sidebar Badge */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(46, 204, 113, 0.15);
        color: #2ECC71;
        border: 1px solid rgba(46, 204, 113, 0.3);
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
IMG_SIZE = 150

CLASS_DATA = {
    "daisy": {"emoji": "🌼", "fr": "Pâquerette", "color": "#F1C40F"},
    "dandelion": {"emoji": "🌾", "fr": "Pissenlit", "color": "#E67E22"},
    "roses": {"emoji": "🌹", "fr": "Rose", "color": "#E74C3C"},
    "sunflowers": {"emoji": "🌻", "fr": "Tournesol", "color": "#F39C12"},
    "tulips": {"emoji": "🌷", "fr": "Tulipe", "color": "#9B59B6"},
}

CLASS_NAMES = list(CLASS_DATA.keys())

def get_model_path():
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "model_cnn.h5"),
        "model/model_cnn.h5",
        "model_cnn.h5",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cnn.h5")
    ]
    for c in candidates:
        if os.path.exists(c) and os.path.getsize(c) > 0:
            return c
    return "model/model_cnn.h5"

@st.cache_resource(show_spinner="Chargement du réseau de neurones CNN...")
def load_model():
    return tf.keras.models.load_model(get_model_path())

model = load_model()

# ==============================================================================
# 3. Sidebar
# ==============================================================================
with st.sidebar:
    st.image("https://images.unsplash.com/photo-1508610048659-a06b669e3321?w=400&auto=format&fit=crop&q=80", use_container_width=True)
    st.title("🌸 FloraVision AI")
    st.markdown('<div class="status-badge">● Modèle CNN Actif</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    st.subheader("📋 Espèces prises en charge")
    for key, val in CLASS_DATA.items():
        st.write(f"{val['emoji']} **{key.capitalize()}** *({val['fr']})*")
    
    st.markdown("---")
    st.subheader("ℹ️ Détails Techniques")
    st.markdown(f"""
    - **Architecture** : Convolutional Neural Network
    - **Résolution d'entrée** : `{IMG_SIZE} x {IMG_SIZE} x 3`
    - **Couches** : Conv2D, MaxPool, GlobalAvgPool, Dense
    - **Classes de sortie** : `5 espèces`
    """)

# ==============================================================================
# 4. Main Page Header
# ==============================================================================
st.markdown('<div class="hero-title">🌸 FloraVision Classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Reconnaissance et identification automatique des fleurs grâce à un réseau de neurones convolutif (CNN).</div>',
    unsafe_allow_html=True
)

# File Uploader
uploaded_file = st.file_uploader(
    "Déposez ou sélectionnez une photo de fleur (JPG, PNG, JPEG)",
    type=["jpg", "jpeg", "png", "webp"],
    help="Importez une photo claire d'une fleur pour maximiser la précision."
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    col_img, col_pred = st.columns([1, 1.2], gap="large")

    with col_img:
        st.markdown("### 📷 Image Importée")
        st.image(image, use_container_width=True, caption=f"Format : {image.format or 'RGB'} | Dimensions : {image.size[0]}x{image.size[1]} px")

    with col_pred:
        st.markdown("### 🔬 Résultat de l'analyse")
        
        with st.spinner("Analyse des caractéristiques visuelles par le CNN..."):
            # Prétraitement
            image_resized = image.resize((IMG_SIZE, IMG_SIZE))
            image_array = np.array(image_resized, dtype=np.float32)
            image_array = np.expand_dims(image_array, axis=0)

            # Inférence
            predictions = model.predict(image_array, verbose=0)[0]
            predicted_index = int(np.argmax(predictions))
            predicted_class = CLASS_NAMES[predicted_index]
            confidence = float(predictions[predicted_index]) * 100
            info = CLASS_DATA[predicted_class]

        # Top Prediction Card
        st.markdown(f"""
        <div class="prediction-card">
            <div class="prediction-title">Espèce détectée</div>
            <div class="prediction-value">{info['emoji']} {predicted_class.capitalize()}</div>
            <div style="color: #bbb; margin-bottom: 12px; font-size: 1rem;"><i>{info['fr']}</i></div>
            <div class="confidence-badge">Score : {confidence:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 📊 Distribution des probabilités")

        # Visual Probability Bars
        for idx, name in enumerate(CLASS_NAMES):
            prob = float(predictions[idx]) * 100
            bar_color = CLASS_DATA[name]["color"]
            emoji = CLASS_DATA[name]["emoji"]
            fr_name = CLASS_DATA[name]["fr"]
            
            st.markdown(f"""
            <div class="prob-container">
                <div class="prob-header">
                    <span>{emoji} <b>{name.capitalize()}</b> <span style="color:#888; font-size:0.85rem;">({fr_name})</span></span>
                    <span style="color: {bar_color}; font-weight:700;">{prob:.2f}%</span>
                </div>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width: {prob:.1f}%; background: {bar_color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

else:
    # Helpful placeholder card when no image is uploaded
    st.markdown("""
    <div style="background: rgba(255,255,255,0.03); border: 2px dashed rgba(255,255,255,0.15); border-radius: 16px; padding: 48px; text-align: center; margin-top: 1rem;">
        <span style="font-size: 3rem;">📸</span>
        <h3 style="margin-top: 12px; font-weight: 700;">Aucune image sélectionnée</h3>
        <p style="color: #888; max-width: 500px; margin: 0 auto;">
            Glissez-déposez une photo de marguerite, pissenlit, rose, tournesol ou tulipe ci-dessus pour lancer la classification instantanée.
        </p>
    </div>
    """, unsafe_allow_html=True)
