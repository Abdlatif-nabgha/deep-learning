# 🌸 FloraVision & 🍎 FruitVision — Classification d'Images par CNN

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Projet Deep Learning (Semestre S5)** — Application interactive de vision par ordinateur pour la reconnaissance et la classification automatique d'images à l'aide de réseaux de neurones convolutifs (**CNN**) et d'une interface web moderne sous **Streamlit**.

---

## 📸 Aperçu de l'Application

<!-- PLACEHOLDER IMAGE 1 : Capture d'écran principale de l'interface FloraVision -->
![Interface FloraVision - Classification de Fleurs](assets/demo_flowers.png)
*Figure 1 : Interface utilisateur moderne (Glassmorphism) pour la détection florale.*

<br>

<!-- PLACEHOLDER IMAGE 2 : Exemple d'inférence avec résultat et barres de probabilités -->
![Résultat d'Inférence et Probabilités](assets/demo_prediction.png)
*Figure 2 : Visualisation en temps réel de la classe prédite et de la distribution des probabilités.*

---

## 🎯 Objectifs du Projet

- **Extraction de caractéristiques visuelles** : Apprentissage hiérarchique de motifs (bords, textures, formes, couleurs) via des couches convolutives.
- **Classification multi-classes** :
  - **Fleurs (5 classes)** : Marguerite (*Daisy*), Pissenlit (*Dandelion*), Rose (*Roses*), Tournesol (*Sunflowers*), Tulipe (*Tulips*).
  - **Fruits (3 classes)** : Pomme (*Apple*), Banane (*Banana*), Orange (*Orange*).
- **Déploiement réactif & UX soignée** : Mise en production d'une application web interactive (*Glassmorphism*, animations CSS et temps d'inférence < 100 ms).

---

## 🧠 Architecture des Modèles

Les deux modèles reposent sur des architectures CNN séquentielles optimisées :

| Paramètre | Modèle Fleurs (`model_cnn.h5`) | Modèle Fruits (`model_fruits.h5`) |
| :--- | :--- | :--- |
| **Résolution d'Entrée** | `150 x 150 x 3` (RGB) | `32 x 32 x 3` (RGB) |
| **Nombre de Classes** | **5 classes** | **3 classes** |
| **Couches Principales** | `Conv2D`, `MaxPooling2D`, `Dense` | `Conv2D`, `MaxPooling2D`, `Dense` |
| **Fonction d'Activation Finale** | Softmax | Softmax |
| **Format du Tenseur** | `(1, 150, 150, 3)` | `(1, 32, 32, 3)` |

```mermaid
flowchart LR
    A["📷 Image d'Entrée<br/>(150x150x3)"] --> B["🔲 Conv2D + ReLU<br/>Extraction de Features"]
    B --> C["📉 MaxPooling2D<br/>Réduction Spatiale"]
    C --> D["🔲 Conv2D + ReLU<br/>Features Complexes"]
    D --> E["📉 MaxPooling2D<br/>Réduction Spatiale"]
    E --> F["Flatten / GlobalPool<br/>Vectorisation"]
    F --> G["🧠 Dense + Dropout<br/>Couches Entièrement Connectées"]
    G --> H["🎯 Softmax<br/>5 Classes / Probabilités"]

    style A fill:#2d3436,stroke:#dfe6e9,stroke-width:2px,color:#fff
    style B fill:#0984e3,stroke:#74b9ff,stroke-width:1px,color:#fff
    style C fill:#6c5ce7,stroke:#a29bfe,stroke-width:1px,color:#fff
    style D fill:#0984e3,stroke:#74b9ff,stroke-width:1px,color:#fff
    style E fill:#6c5ce7,stroke:#a29bfe,stroke-width:1px,color:#fff
    style F fill:#e17055,stroke:#fab1a0,stroke-width:1px,color:#fff
    style G fill:#d63031,stroke:#ff7675,stroke-width:1px,color:#fff
    style H fill:#00b894,stroke:#55efc4,stroke-width:2px,color:#fff
```
*Figure 3 : Schéma conceptuel du pipeline convolutif et des couches de pooling.*

---

## 📁 Structure du Projet

```text
deep learning/
├── .gitignore
├── requirements.txt
├── README.md                          <-- Ce document
└── CNN_streamlit/
    ├── TP_CNN_Classification_Images.py <-- Application principale (Fleurs)
    ├── streamlit_cnn_fruits.py        <-- Application secondaire (Fruits)
    ├── run_flowers.sh                 <-- Script de lancement automatique (Fleurs)
    ├── run_fruits.sh                  <-- Script de lancement automatique (Fruits)
    ├── requirements.txt               <-- Dépendances du projet
    ├── assets/                        <-- Captures d'écran et illustrations
    │   ├── demo_flowers.png           <-- (Placez vos captures ici)
    │   ├── demo_prediction.png
    │   └── cnn_architecture.png
    └── model/
        ├── model_cnn.h5               <-- Poids entraînés (Fleurs)
        └── model_fruits.h5            <-- Poids entraînés (Fruits)
```

---

## 🚀 Installation et Utilisation

### 1. Cloner le Dépôt

```bash
git clone https://github.com/votre-utilisateur/votre-repo.git
cd "deep learning"
```

### 2. Créer et Activer l'Environnement Virtuel

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Installer les Dépendances

```bash
pip install -r CNN_streamlit/requirements.txt
```

> **Note macOS (Apple Silicon M1/M2/M3)** : Pour éviter les conflits de mémoire C++ natifs (`mutex lock failed`), ne pas installer `pyarrow`. Les graphiques de cette application ont été spécialement conçus en CSS vectoriel natif pour garantir une compatibilité et une fluidité optimales.

---

## 💻 Lancer l'Application

### Option A — En un clic via les scripts exécutables (Recommandé)

```bash
cd CNN_streamlit

# Pour le classifieur de Fleurs :
./run_flowers.sh

# Pour le classifieur de Fruits :
./run_fruits.sh
```

### Option B — Lancement standard via Streamlit

Assurez-vous que votre environnement virtuel est activé :

```bash
cd CNN_streamlit

# Lancer la classification de Fleurs :
streamlit run TP_CNN_Classification_Images.py

# Lancer la classification de Fruits :
streamlit run streamlit_cnn_fruits.py
```

L'application s'ouvrira automatiquement sur votre navigateur à l'adresse locale :  
👉 **`http://localhost:8501`**

---

## ✨ Fonctionnalités Clés

- **Téléversement intuitif** : Glisser-déposer d'images avec validation des formats (`.jpg`, `.jpeg`, `.png`, `.webp`).
- **Prévisualisation interactive** : Affichage de l'image source avec résolution dynamique.
- **Inférence instantanée** : Prétraitement et inférence en continu via Keras & NumPy.
- **Rendu Glassmorphism** : Palette visuelle translucide avec ombrages doux et typographie *Plus Jakarta Sans*.
- **Distribution des probabilités** : Jauges de confiance horizontales stylisées selon le code couleur spécifique de chaque classe.

---

## 🛠️ Technologies Utilisées

- **Deep Learning / Frameworks** : [TensorFlow](https://www.tensorflow.org/), [Keras](https://keras.io/)
- **Traitement d'Images & Données** : [NumPy](https://numpy.org/), [Pillow (PIL)](https://python-pillow.org/)
- **Interface & Déploiement** : [Streamlit](https://streamlit.io/)
- **Design & Intégration** : HTML5, CSS3 Moderne, Google Fonts

---

## 👥 Auteur

- **Abdlatif Nabgha** — *Projet académique Deep Learning S5*

