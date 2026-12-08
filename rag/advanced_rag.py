# T.A.F :
# 1) Comprendre le RAG classique
# 2) Implémenter une amélioration (Query Expansion + Reranking)
# 3) Comparer RAG classique vs RAG amélioré

import streamlit as st
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama

# ---------------------- CONFIG STREAMLIT ----------------------
st.set_page_config(page_title="PDF-RAG (Student Version)", page_icon="📘")
st.sidebar.title("Upload PDF")
uploaded_file = st.sidebar.file_uploader("Choose a PDF file", type="pdf")
st.title("Local PDF-RAG - Student Version")
# ---------------------- SESSION STATE ----------------------
if "db" not in st.session_state:
    st.session_state.db = None
if "llm" not in st.session_state:
    st.session_state.llm = Ollama(model="llama3.2")
# ---------------------- TODO 1 : QUERY EXPANSION ----------------------
def expand_query(query, llm):
    """Génère 3 reformulations alternatives de la requête utilisateur."""
    prompt = f"""Tu es un assistant de recherche. Donne exactement 3 reformulations différentes de la question suivante, une par ligne, sans numérotation ni texte superflu :
    Question : {query}"""
    
    response = llm.invoke(prompt) if hasattr(llm, "invoke") else llm(prompt)
    lines = [line.strip("- *0123456789. ") for line in response.strip().split("\n") if line.strip()]
    
    # On retourne la question d'origine + les 3 reformulations (max 4 au total)
    queries = [query] + lines[:3]
    return queries    