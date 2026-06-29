# 🔍 Semantic Code Search Engine

> Search your codebase using **natural language** — powered by `sentence-transformers` + `FAISS`

Instead of keyword search (Ctrl+F), type *"function that sorts items by frequency"* and the engine finds the right code semantically — even if the function name or comments don't contain those exact words.

---

## 🏗️ Architecture

```
Your codebase (.py files)
        │
        ▼
  AST Parser              ← extracts individual functions with metadata
        │
        ▼
  sentence-transformers   ← embeds each function into a 768-dim vector
  (st-codesearch-distilroberta-base)
        │
        ▼
  FAISS Index             ← stores vectors, enables sub-millisecond cosine search
        │
        ▼
  FastAPI Backend         ← REST API: /search, /index, /stats
        │
        ▼
  Web UI (Vanilla JS)     ← clean dark-mode interface with syntax highlighting
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the server
```bash
uvicorn app:app --reload --port 8000
```

### 3. Open in browser
```
http://localhost:8000
```

That's it! The engine auto-indexes the `sample_code/` directory on startup.

## 📁 Project Structure

```
semantic-code-search/
├── core/
│   └── engine.py        # Core search engine (AST parsing + embeddings + FAISS)
├── sample_code/
│   ├── utils.py         # Sample Python functions to index
│   └── auth.py          # More sample functions
├── static/
│   └── index.html       # Frontend UI
├── app.py               # FastAPI backend
├── requirements.txt
└── README.md
```

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Embedding model | `flax-sentence-embeddings/st-codesearch-distilroberta-base` |
| Vector search | `FAISS` (Facebook AI Similarity Search) |
| Backend | `FastAPI` + `uvicorn` |
| Code parsing | Python `ast` module |
| Frontend | Vanilla JS + CSS |
| Deployment | Hugging Face Spaces (Docker) |
