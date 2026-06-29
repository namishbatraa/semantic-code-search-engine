"""
Pipeline:
  1. Parse code files → extract individual functions with metadata
  2. Embed each function using sentence-transformers (code-optimized model)
  3. Store vectors in a FAISS index for fast similarity search
  4. At query time: embed query → search FAISS → return top-k results
"""

import os
import ast
import pickle
import numpy as np
from pathlib import Path
from dataclasses import dataclass

import faiss
from sentence_transformers import SentenceTransformer


# ── Data model 

@dataclass
class CodeSnippet:
    """Represents a single extracted function from the codebase."""
    name: str          # function name
    code: str          # full source code
    docstring: str     # extracted docstring (empty string if none)
    file: str          # source file path
    lineno: int        # line number where function starts


# ── Code Parser 

def extract_functions(filepath: str) -> list[CodeSnippet]:
    """
    Parse a Python file and extract all top-level functions
    along with their source code and docstrings.
    """
    source = Path(filepath).read_text(encoding="utf-8")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    lines = source.splitlines()
    snippets = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue

        # Extract source lines for this function
        start = node.lineno - 1
        end = node.end_lineno
        func_source = "\n".join(lines[start:end])

        # Extract docstring if present
        docstring = ast.get_docstring(node) or ""

        snippets.append(CodeSnippet(
            name=node.name,
            code=func_source,
            docstring=docstring,
            file=filepath,
            lineno=node.lineno,
        ))

    return snippets


def scan_codebase(root_dir: str, extensions: list[str] = None) -> list[CodeSnippet]:
    """
    Recursively scan a directory and extract all functions
    from files matching the given extensions.
    """
    if extensions is None:
        extensions = [".py"]

    all_snippets = []
    for path in Path(root_dir).rglob("*"):
        if path.suffix in extensions and path.is_file():
            all_snippets.extend(extract_functions(str(path)))

    return all_snippets


# ── Embedding + Indexing

MODEL_NAME = "flax-sentence-embeddings/st-codesearch-distilroberta-base"
# This model is specifically trained on code + natural language pairs
# so it understands queries like "sort by frequency" → matches code that does it


class SearchEngine:
    """
    Semantic Code Search Engine.

    Usage:
        engine = SearchEngine()
        engine.index_codebase("./my_project")
        results = engine.search("find duplicate elements in list", top_k=5)
    """

    def __init__(self, model_name: str = MODEL_NAME):
        print(f"[Engine] Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.snippets: list[CodeSnippet] = []
        self.index: faiss.IndexFlatIP | None = None   # Inner Product = cosine sim on normalized vecs
        self.dim: int = 0

    # ── Indexing ──────────────────────────────────────────────────────────────

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of strings → normalized float32 matrix."""
        vecs = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        # L2-normalize so inner product == cosine similarity
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return (vecs / norms).astype(np.float32)

    def _snippet_text(self, s: CodeSnippet) -> str:
        """
        Text representation used for embedding a snippet.
        Combining docstring + code gives the model rich signal.
        """
        parts = []
        if s.docstring:
            parts.append(s.docstring)
        parts.append(s.code)
        return "\n".join(parts)

    def index_codebase(self, root_dir: str) -> int:
        """
        Scan root_dir, embed all functions, build FAISS index.
        Returns number of snippets indexed.
        """
        print(f"[Engine] Scanning codebase at: {root_dir}")
        self.snippets = scan_codebase(root_dir)

        if not self.snippets:
            raise ValueError("No Python functions found in the given directory.")

        print(f"[Engine] Found {len(self.snippets)} functions. Embedding...")
        texts = [self._snippet_text(s) for s in self.snippets]
        vecs = self._embed(texts)

        self.dim = vecs.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)   # exact search, cosine similarity
        self.index.add(vecs)

        print(f"[Engine] Index built. {self.index.ntotal} vectors stored.")
        return len(self.snippets)

    # ── Searching ─────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Search the indexed codebase with a natural language query.
        Returns top_k results sorted by similarity score.
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call index_codebase() first.")

        q_vec = self._embed([query])                       # shape: (1, dim)
        scores, indices = self.index.search(q_vec, top_k) # scores shape: (1, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            s = self.snippets[idx]
            results.append({
                "name": s.name,
                "code": s.code,
                "docstring": s.docstring,
                "file": s.file,
                "lineno": s.lineno,
                "score": float(score),          # cosine similarity ∈ [-1, 1]
                "score_pct": f"{float(score)*100:.1f}%"
            })

        return results

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = "index.pkl"):
        """Save the index + snippets to disk for reuse without re-embedding."""
        with open(path, "wb") as f:
            pickle.dump({
                "snippets": self.snippets,
                "dim": self.dim,
                "vectors": faiss.serialize_index(self.index)
            }, f)
        print(f"[Engine] Saved to {path}")

    def load(self, path: str = "index.pkl"):
        """Load a previously saved index from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.snippets = data["snippets"]
        self.dim = data["dim"]
        self.index = faiss.deserialize_index(data["vectors"])
        print(f"[Engine] Loaded {self.index.ntotal} vectors from {path}")
