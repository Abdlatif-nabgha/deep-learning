import streamlit as st
import ollama

# Configuration de la page (doit être la première commande Streamlit)
st.set_page_config(
    page_title="ENSET Chatbot",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 ENSET Chatbot")
st.caption("Chatbot interactif local alimenté par Ollama et Streamlit")

# --- Fonctions utilitaires ---
def fetch_installed_models():
    """Récupère la liste des modèles installés localement dans Ollama."""
    try:
        response = ollama.list()
        # response.models contient la liste des modèles disponibles
        models = [m.model for m in getattr(response, "models", []) if getattr(m, "model", None)]
        return models
    except Exception:
        return []

# --- Options de configuration dans la barre latérale ---
with st.sidebar:
    st.header("⚙️ Configuration")

    # Détection dynamique des modèles Ollama
    installed_models = fetch_installed_models()

    if installed_models:
        selected_model = st.selectbox(
            "Modèle Ollama",
            options=installed_models,
            index=0,
            help="Modèles détectés localement sur votre serveur Ollama."
        )
    else:
        st.warning("⚠️ Impossible de détecter les modèles Ollama automatiquement.")
        # Modèles de secours si Ollama ne répond pas encore
        default_options = ["qwen3:8b", "llama3.2", "qwen2.5:0.5b"]
        selected_model = st.selectbox(
            "Modèle (saisie de secours)",
            options=default_options,
            index=0,
            help="Assurez-vous qu'Ollama est démarré (`ollama serve`)."
        )
        custom_model = st.text_input("Ou spécifier un autre modèle manuellement :")
        if custom_model.strip():
            selected_model = custom_model.strip()

    if st.button("🔄 Rafraîchir les modèles", use_container_width=True):
        st.rerun()

    st.divider()

    # Prompt système
    system_prompt = st.text_area(
        "Rôle système (System prompt)",
        value="Tu es un assistant IA intelligent, précis et serviable.",
        help="Définit le comportement général du modèle.",
        height=90
    )

    st.subheader("Paramètres d'inférence")
    temperature = st.slider("Température", min_value=0.0, max_value=2.0, value=0.7, step=0.05,
                            help="Plus la valeur est haute, plus les réponses sont créatives.")
    top_p = st.slider("Top-p", min_value=0.0, max_value=1.0, value=0.9, step=0.05)
    top_k = st.slider("Top-k", min_value=1, max_value=100, value=40, step=1)
    max_tokens = st.slider("Nombre maximal de tokens", min_value=64, max_value=4096, value=512, step=64)

    st.divider()

    # Bouton pour vider l'historique
    if st.button("🗑️ Effacer la conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Gestion de l'historique de conversation ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Affichage des messages existants
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Interaction utilisateur ---
prompt = st.chat_input("Que voulez-vous me demander ?")

if prompt:
    # 1. Afficher et stocker le message utilisateur
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Préparation du contexte complet pour Ollama (avec le prompt système)
    ollama_messages = []
    if system_prompt.strip():
        ollama_messages.append({"role": "system", "content": system_prompt.strip()})

    for m in st.session_state.messages:
        ollama_messages.append({"role": m["role"], "content": m["content"]})

    # 3. Génération de la réponse en streaming
    with st.chat_message("assistant"):
        try:
            def generate_stream():
                stream = ollama.chat(
                    model=selected_model,
                    messages=ollama_messages,
                    options={
                        "temperature": temperature,
                        "top_p": top_p,
                        "top_k": top_k,
                        "num_predict": max_tokens,
                    },
                    stream=True
                )
                for chunk in stream:
                    yield chunk["message"]["content"]

            full_response = st.write_stream(generate_stream())
            st.session_state.messages.append({"role": "assistant", "content": full_response})

        except ollama.ResponseError as e:
            error_msg = f"❌ **Erreur Ollama :** {e.error}\n\nAssurez-vous que le modèle est bien téléchargé avec `ollama pull {selected_model}`."
            st.error(error_msg)
        except Exception as e:
            error_msg = f"❌ **Erreur de connexion :** Impossible de joindre Ollama ({e}).\nVérifiez qu'Ollama est bien lancé."
            st.error(error_msg)
