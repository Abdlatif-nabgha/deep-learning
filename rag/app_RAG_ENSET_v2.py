# *****************************************************************************
# Projet: RAG ENSET-ChatBot Avancé (Version Améliorée)
# Prof. OUHMIDA Asmae — S5 Deep Learning / NLP
#
# Améliorations majeures apportées par rapport à la version initiale :
# 1. 📂 Chargement automatique de "Presentation_ENSET_Mohammedia_2026.pdf" par défaut
# 2. ⚡ Persistance et mise en cache du VectorStore Chroma (évite le ré-embedding)
# 3. 🧠 Prompt Engineering avec persona officiel ENSET Mohammedia (zéro hallucination)
# 4. 💬 Interface conversationnelle moderne avec historique multi-tours (st.chat_message)
# 5. 🔍 Affichage enrichi des sources avec numéros de pages et extraits de contexte
# 6. 💡 Suggestions interactives de questions rapides (FAQ institutionnelle en 1 clic)
# 7. 🎛️ Paramétrage dynamique du modèle Ollama (qwen3:8b, llama3.2, température, top-k)
# 8. 🛡️ Support multilingue (Français / Anglais / Arabe) avec redirection vers le contact officiel
# *****************************************************************************

import os
import hashlib
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ==============================================================================
# 1. Configuration de la page Streamlit
# ==============================================================================
st.set_page_config(
    page_title="ENSET Mohammedia — Assistant Virtuel RAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS personnalisé (UI moderne & institutionnelle)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .main-title {
        background: linear-gradient(135deg, #0A3D62 0%, #3C6382 50%, #00B894 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.3rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #636e72;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .badge-doc {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(0, 184, 148, 0.12);
        color: #00B894;
        border: 1px solid rgba(0, 184, 148, 0.3);
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 12px;
    }
    .source-box {
        background: rgba(255, 255, 255, 0.05);
        border-left: 3px solid #0984E3;
        border-radius: 6px;
        padding: 10px 14px;
        margin-top: 8px;
        font-size: 0.88rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. Chemins & Détection du PDF par défaut
# ==============================================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PDF_NAME = "Presentation_ENSET_Mohammedia_2026.pdf"
DEFAULT_PDF_PATH = os.path.join(CURRENT_DIR, DEFAULT_PDF_NAME)
CHROMA_PERSIST_DIR = os.path.join(CURRENT_DIR, ".chroma_cache")

# ==============================================================================
# 3. Sidebar : Configuration du RAG et du Modèle
# ==============================================================================
with st.sidebar:
    st.markdown("### 🏛️ **ENSET Mohammedia**")
    st.markdown("*Université Hassan II de Casablanca*")
    st.markdown("---")

    st.subheader("⚙️ Paramètres du Modèle")
    model_choice = st.selectbox(
        "Modèle Ollama :",
        options=["qwen3:8b", "llama3.2", "mistral", "gemma2"],
        index=0,
        help="qwen3:8b est pré-installé sur votre machine. Si vous utilisez llama3.2, assurez-vous d'avoir exécuté 'ollama pull llama3.2'."
    )

    temperature = st.slider(
        "Température (Créativité) :",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.05,
        help="Une température basse garantit des réponses factuelles et fidèles au document."
    )

    top_k = st.slider(
        "Passages récupérés (Top-K) :",
        min_value=1,
        max_value=6,
        value=3,
        help="Nombre de morceaux (chunks) de contexte passés au modèle."
    )

    st.markdown("---")
    st.subheader("📄 Base Documentaire")
    uploaded_file = st.file_uploader(
        "Remplacer par un autre PDF (Optionnel) :",
        type=["pdf"],
        help="Laissez vide pour utiliser le document institutionnel officiel de l'ENSET Mohammedia (2026)."
    )

    if st.button("🔄 Réinitialiser la conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("Projet RAG — Encadré par **Prof. OUHMIDA Asmae**")

# ==============================================================================
# 4. Pipeline RAG : Indexation, Embeddings & VectorStore Caching
# ==============================================================================
@st.cache_resource(show_spinner=False)
def get_embeddings():
    """Initialise le modèle d'embeddings (HuggingFace léger et rapide)."""
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

def compute_file_hash(filepath: str) -> str:
    """Calcule le hash MD5 du fichier pour gérer le cache du vectorstore."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        hasher.update(f.read())
    return hasher.hexdigest()

@st.cache_resource(show_spinner="Indexation vectorielle du document...")
def build_vectorstore(pdf_path: str, file_hash: str):
    """Charge, découpe et indexe le document PDF dans Chroma."""
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # Découpage sémantique adapté aux sections institutionnelles
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    texts = text_splitter.split_documents(documents)

    embeddings = get_embeddings()
    doc_persist_dir = os.path.join(CHROMA_PERSIST_DIR, file_hash[:10])

    vectorstore = Chroma.from_documents(
        documents=texts,
        embedding=embeddings,
        persist_directory=doc_persist_dir
    )
    return vectorstore, len(documents), len(texts)

# Détermination du fichier PDF actif
active_pdf_path = None
active_doc_name = None

if uploaded_file is not None:
    temp_path = os.path.join(CURRENT_DIR, f"temp_{uploaded_file.name}")
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    active_pdf_path = temp_path
    active_doc_name = uploaded_file.name
elif os.path.exists(DEFAULT_PDF_PATH):
    active_pdf_path = DEFAULT_PDF_PATH
    active_doc_name = DEFAULT_PDF_NAME
else:
    st.error("⚠️ Aucun document PDF trouvé. Veuillez en importer un depuis le panneau latéral.")
    st.stop()

# Construction du Vectorstore
file_hash = compute_file_hash(active_pdf_path)
try:
    vectorstore, num_pages, num_chunks = build_vectorstore(active_pdf_path, file_hash)
except Exception as e:
    st.error(f"Erreur lors de l'indexation du document : {e}")
    st.stop()

# ==============================================================================
# 5. Prompt Engineering (Persona Officiel ENSET Mohammedia)
# ==============================================================================
PROMPT_TEMPLATE = """Tu es l'assistant virtuel intelligent officiel de l'ENSET Mohammedia (École Normale Supérieure de l'Enseignement Technique, Université Hassan II de Casablanca).
Ton objectif est de répondre avec courtoisie, clarté et une grande précision aux questions posées, en te basant STRICTEMENT sur le document institutionnel fourni en contexte.

Directives strictes :
1. Réponds toujours dans la langue de la question posée (principalement en Français).
2. Base-toi exclusivement sur les informations présentes dans le contexte. N'invente jamais d'informations non mentionnées (zéro hallucination).
3. Si l'information n'est pas précisée dans le document, indique-le poliment et invite l'utilisateur à consulter le site officiel (https://www.enset-media.ac.ma) ou à contacter l'administration au +212 5 23 32 22 20.
4. Structure ta réponse avec des puces ou des sections concises lorsque pertinent pour rendre la lecture agréable.

Contexte documentaire officiel :
--------------------------------
{context}
--------------------------------

Question de l'utilisateur : {question}
Réponse :"""

QA_PROMPT = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

# Construction de la chaîne RAG
llm = Ollama(
    model=model_choice,
    temperature=temperature
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": top_k}
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": QA_PROMPT}
)

# ==============================================================================
# 6. Interface Utilisateur & Chatbot Interactif
# ==============================================================================
st.markdown('<div class="main-title">🎓 Assistant Virtuel — ENSET Mohammedia</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Système RAG (Retrieval-Augmented Generation) connecté à la présentation institutionnelle officielle.</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="badge-doc">● Base active : <b>{active_doc_name}</b> ({num_pages} pages | {num_chunks} segments vectorisés)</div>',
    unsafe_allow_html=True
)

# FAQ Suggestions en un clic
st.markdown("##### 💡 Suggestions de questions rapides :")
faq_cols = st.columns(4)

suggested_query = None
with faq_cols[0]:
    if st.button("🏛️ Date de création & ville ?", use_container_width=True):
        suggested_query = "Quand l'ENSET Mohammedia a-t-elle été fondée et dans quelle ville se trouve-t-elle ?"
with faq_cols[1]:
    if st.button("📊 Chiffres clés (étudiants, filières)", use_container_width=True):
        suggested_query = "Quels sont les repères institutionnels : nombre d'étudiants, départements, laboratoires et filières ?"
with faq_cols[2]:
    if st.button("🔬 Laboratoires & Infrastructures", use_container_width=True):
        suggested_query = "Quelles sont les infrastructures et environnements pédagogiques disponibles à l'ENSET ?"
with faq_cols[3]:
    if st.button("📞 Adresse, contact & site web", use_container_width=True):
        suggested_query = "Quelles sont les coordonnées complètes de l'ENSET (adresse, téléphone, site web) ?"

# Initialisation de l'historique de discussion
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Bonjour ! 👋 Je suis l'assistant virtuel de l'ENSET Mohammedia. Posez-moi vos questions sur l'établissement, ses filières, son histoire ou ses coordonnées !",
            "sources": []
        }
    ]

# Affichage des messages passés
for msg in st.session_state.messages:
    avatar = "🎓" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("🔍 Sources documentaires consultées"):
                for idx, src in enumerate(msg["sources"], 1):
                    page = src.metadata.get("page", 0) + 1
                    preview = src.page_content.strip()
                    st.markdown(f"**Source {idx} (Page {page}) :**")
                    st.markdown(f'<div class="source-box">{preview}</div>', unsafe_allow_html=True)

# Gestion de la saisie utilisateur (barre de chat ou bouton de suggestion)
user_input = st.chat_input("Posez votre question sur l'ENSET Mohammedia...")
active_query = suggested_query if suggested_query else user_input

if active_query:
    # 1. Ajout de la question utilisateur à l'historique
    st.session_state.messages.append({"role": "user", "content": active_query, "sources": []})
    with st.chat_message("user", avatar="👤"):
        st.markdown(active_query)

    # 2. Inférence RAG
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Recherche dans le document officiel et génération de la réponse..."):
            try:
                response = qa_chain.invoke({"query": active_query})
                answer_text = response.get("result", "")
                source_docs = response.get("source_documents", [])

                st.markdown(answer_text)

                # Affichage des sources
                if source_docs:
                    with st.expander("🔍 Sources documentaires consultées"):
                        for idx, src in enumerate(source_docs, 1):
                            page = src.metadata.get("page", 0) + 1
                            preview = src.page_content.strip()
                            st.markdown(f"**Source {idx} (Page {page}) :**")
                            st.markdown(f'<div class="source-box">{preview}</div>', unsafe_allow_html=True)

                # Sauvegarde dans l'historique
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_text,
                    "sources": source_docs
                })
            except Exception as ex:
                err_msg = f"Une erreur est survenue lors de la communication avec Ollama ({model_choice}) : {ex}\n\nVérifiez qu'Ollama est bien lancé (`ollama serve`)."
                st.error(err_msg)
