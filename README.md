# PodMind-AI (Python AI/ML Backend & RAG Studio)

Companion AI/ML backend for **PodMind**, adding real Machine Learning and Retrieval-Augmented Generation (RAG) for your B.Tech CSM / AI Hackathon:

1. **ML Tough-Word Classifier (`difficulty_model.py`)** — TF-IDF character n-gram + Logistic Regression model that predicts how difficult a spoken word is (`0.0` to `1.0`).
2. **RAG Podcast Q&A & Summarizer (`rag_engine.py`)** — Indexes YouTube podcast transcripts with `SentenceTransformers` (`all-MiniLM-L6-v2`) + `FAISS` vector search, with optional `GEMINI_API_KEY` synthesis.
3. **FastAPI Server (`api.py`)** & **Streamlit Demo UI (`streamlit_app.py`)**.

## How to Run

### 1. Install Dependencies
```bash
cd "PodMind-AI"
pip install -r requirements.txt
```

### 2. Run the Interactive Hackathon Demo (Streamlit)
```bash
streamlit run streamlit_app.py
```

### 3. (Optional) Enable Generative AI Answers in Telugu / Hindi / Tamil
Set your free Gemini API key before running:
```powershell
$env:GEMINI_API_KEY="your-gemini-api-key"
streamlit run streamlit_app.py
```

### 4. Run the FastAPI Backend (for API / Extension integration)
```bash
uvicorn api:app --reload --port 8000
```
Open `http://localhost:8000/docs` to test all AI endpoints interactively.
