"""
FastAPI backend for the Semantic Code Search Engine.

Endpoints:
  GET  /             → serve the frontend UI
  POST /index        → index a codebase directory
  POST /search       → search with a natural language query
  GET  /stats        → return index stats
"""

import os
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from core.engine import SearchEngine


# ── App lifecycle ─────────────────────────────────────────────────────────────

engine = SearchEngine()
INDEX_SAVE_PATH = "index.pkl"
SAMPLE_CODEBASE = "./sample_code"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """On startup: load existing index or build from sample codebase."""
    if Path(INDEX_SAVE_PATH).exists():
        print("[Startup] Loading existing index...")
        engine.load(INDEX_SAVE_PATH)
    else:
        print("[Startup] Building index from sample codebase...")
        engine.index_codebase(SAMPLE_CODEBASE)
        engine.save(INDEX_SAVE_PATH)
    yield


app = FastAPI(
    title="Semantic Code Search Engine",
    description="Search your codebase using natural language queries powered by sentence-transformers + FAISS.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response Models ─────────────────────────────────────────────────

class IndexRequest(BaseModel):
    directory: str = "./sample_code"


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResult(BaseModel):
    name: str
    code: str
    docstring: str
    file: str
    lineno: int
    score: float
    score_pct: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def serve_ui():
    """Serve the frontend HTML."""
    return FileResponse("static/index.html")


@app.post("/index")
async def index_codebase(req: IndexRequest):
    """Index a codebase directory. Rebuilds the FAISS index."""
    if not Path(req.directory).exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {req.directory}")
    try:
        count = engine.index_codebase(req.directory)
        engine.save(INDEX_SAVE_PATH)
        return {"status": "ok", "functions_indexed": count, "directory": req.directory}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=list[SearchResult])
async def search(req: SearchRequest):
    """Search the indexed codebase with a natural language query."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    if engine.index is None:
        raise HTTPException(status_code=503, detail="Index not ready. POST /index first.")
    try:
        results = engine.search(req.query, top_k=min(req.top_k, 10))
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def stats():
    """Return current index statistics."""
    if engine.index is None:
        return {"indexed": False, "total_functions": 0}
    return {
        "indexed": True,
        "total_functions": engine.index.ntotal,
        "embedding_dim": engine.dim,
        "model": engine.model.get_sentence_embedding_dimension(),
    }
