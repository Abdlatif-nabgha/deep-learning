# ENSET Chatbot (Ollama + Streamlit)

Application de chatbot local construite avec **Streamlit** et propulsée par **Ollama**.

## Prérequis

- [Ollama](https://ollama.com/) installé et en cours d'exécution.
- Python 3.9+

## Modèles Ollama

Pour télécharger un modèle :
```bash
# Modèle Llama 3.2
ollama pull llama3.2

# Ou un modèle plus compact (rapide à télécharger)
ollama pull llama3.2:1b
ollama pull qwen2.5:0.5b
```

## Installation & Lancement

1. Activer l'environnement virtuel :
   ```bash
   source venv/bin/activate
   ```

2. Installer les dépendances (si besoin) :
   ```bash
   pip install -r requirements.txt
   ```

3. Lancer l'application Streamlit :
   ```bash
   streamlit run src/app.py
   ```
