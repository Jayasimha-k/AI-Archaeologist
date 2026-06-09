# 🏛️ AI Archaeologist - Digital Research Environment

AI Archaeologist is a production-ready digital research environment and interactive workspace designed for archaeological analysis, epigraphic reconstruction, and comparative historical studies. The platform integrates deep learning classification nets, semantic vector search indexes, reinforcement learning memory engines, and interactive visual consoles into a single cohesive research portal.

---

## 🚀 Immersive Flagship Features

### 1. Historical Persona Mode
Engage in direct dialogues with historically-grounded figures. This is not generic roleplay; responses are strictly compiled from primary evidence and surviving texts:
* **8 Historical Figures:** *Emperor Ashoka, Chanakya (Kautilya), Roman Senator, Egyptian Scribe, Greek Philosopher, Indus Valley Merchant, Medieval Scholar,* and *Silk Road Sogdian Trader*.
* **Dialogue Modes:** Toggle between three academic perspectives:
  * **Speak Like Persona:** Roleplay directly in first-person voice using authentic historical idioms.
  * **Modern Explanation:** Receive objective academic breakdowns of their worldviews.
  * **Compare with Present:** Contrast ancient socio-political systems directly with 21st-century equivalents.
* **Academic Dossiers:** Displays estimated eras, active civilizations, reliability indexes, surviving texts/sources, and curator notes dynamically.

### 2. Knowledge Graph Explorer
An interactive force-directed graph visualization that maps complex relationships between historical characters, civilizations, sites, artifacts, events, and languages.
* **Force-Directed Physics Engine:** Built from scratch using native HTML5 Canvas. Supports drag-and-drop node physics, scroll-wheel zooming centered on coordinates, and canvas panning.
* **Dynamic Relational Compilation:** Queries presets (e.g. *Ashoka, Mohenjo-daro, Roman Empire, Sanskrit*) or utilizes Groq LLaMA models to compile custom relational graphs on any user-queried historical entity.
* **Scholarly Dossier Inspector:** Click nodes to dynamically retrieve significance reviews, active chronological ranges, long-term legacy summaries, and related archaeological sites from the `/api/graph-node-inspect` endpoint.

### 3. Discovery Analyzer & Vision net
A unified visual and textual diagnostic log:
* **Convolutional Net Classifier:** Upload site artifact photos to run local TensorFlow/Keras convolutional nets. Automatically returns predictions (Artifact vs Non-Artifact) and confidence scores.
* **Excavation Log Synthesizer:** Merges vision classifier outputs with trench coordinates, depth, description parameters, and contextual clues to generate a professional, structured archaeological report.

### 4. Epigraphy decipherment & Translation
* **Epigraphy Decipherment Matrix:** Reconstruct damaged stone fragments using sequence models. Enter incomplete text using dots (e.g., `h...a..a s..l`) or blanks (`The king ____ the temple`) to infill lemmas via HuggingFace transformers (`bert-base-multilingual-cased`) with Groq LLaMA fail-safes.
* **Ancient Language Assistant:** Translates, parses, and provides historical context for classic documents in Sanskrit, Latin, Ancient Greek, Prakrit, and Pali.

### 5. Reinforcement Learning Memory Engine
Monitors the platform's custom Q-learning policy dashboard. Extracted concepts are added to a Working Memory buffer. A Q-learning agent evaluates parameters (frequency, recency, and importance metrics) to choose policy actions:
* **REMOVE:** Clean outdated concepts from cache.
* **REINFORCE:** Retain concepts in working memory.
* **STORE:** Promote high-relevance items to the FAISS persistent vector store.
* **Policy Curves:** Displays live Q-value frequencies, epsilon exploration decays, and training reward progression charts.

---

## 🛠️ Tech Stack & Dependencies

* **Frontend:** HTML5, CSS3, JavaScript (Vanilla ES6), Tailwind CSS (for layout parameters), Three.js (rotating 3D trade globe), Chart.js (radar scoring and RL policy curves).
* **Backend:** Flask, Flask-CORS.
* **Machine Learning & AI:**
  * **TensorFlow/Keras:** Custom CNN classifier (`backend/models/artifact_detector.keras`).
  * **SentenceTransformers:** Dense semantic embeddings (`all-MiniLM-L6-v2`).
  * **FAISS (Facebook AI Similarity Search):** Vector database core for RAG document retrieval.
  * **Groq Inference Core:** High-speed LLaMA 3.1 8B inference API.
  * **HuggingFace Hub API:** Sequence infill and neural translations.

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Jayasimha-k/AI-Archaeologist.git
cd AI-Archaeologist
```

### 2. Configure Environment Secrets
Create a `.env` file in the root directory and add your Groq API Key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Install Dependencies
Ensure you have Python 3.9+ installed. Install python packages:
```bash
pip install -r requirements.txt
```

### 4. Run the Platform Locally
Launch the Flask development server:
```bash
python run.py
```
Open `http://localhost:5001/` in your browser.

---

## 🌍 Deployment

To package and deploy the environment:
1. **Production Server:** Serve the Flask application using a WSGI server such as Gunicorn (Linux/macOS) or Waitress (Windows):
   ```bash
   pip install waitress
   python -c "from waitress import serve; from backend.app import app; serve(app, host='0.0.0.0', port=5001)"
   ```
2. **Dockerization:** Containerize using a standard python image, copying directories, exposing port `5001`, and defining `python run.py` as the entrypoint.
