"""
RAG Module — Retrieval-Augmented Generation using the actual datasets.
Builds a FAISS index over URL+text content for semantic retrieval.
Falls back to TF-IDF when sentence-transformers unavailable.
"""
import os, json, pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

ROOT    = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# ── Try imports ───────────────────────────────────────────────────────────────
try:
    import faiss
    FAISS_OK = True
except ImportError:
    FAISS_OK = False

try:
    from sentence_transformers import SentenceTransformer
    ST_OK = True
except ImportError:
    ST_OK = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    TFIDF_OK = True
except ImportError:
    TFIDF_OK = False


@dataclass
class RAGResult:
    idx: int
    text: str
    url:  str
    label: int
    source: str
    similarity: float


class PhishingRAG:
    """
    Builds a retrieval index from the combined dataset.
    Supports: FAISS + SentenceTransformers (best) or TF-IDF (fallback).
    """

    INDEX_PATH   = OUT_DIR / "rag_faiss.index"
    META_PATH    = OUT_DIR / "rag_meta.pkl"
    TFIDF_PATH   = OUT_DIR / "rag_tfidf.pkl"

    def __init__(self, top_k: int = 5):
        self.top_k   = top_k
        self.meta: List[Dict] = []
        self.model   = None
        self.index   = None
        self.tfidf   = None
        self.tfidf_X = None
        self._mode   = "none"

    def build(self, df: pd.DataFrame) -> bool:
        """Build retrieval index from dataset DataFrame."""
        texts = []
        self.meta = []
        for _, row in df.iterrows():
            url  = str(row.get("url", "")) or ""
            text = str(row.get("text","")) or ""
            combined = (url + " " + text[:300]).strip()
            if not combined:
                combined = f"label={row.get('label',0)} source={row.get('source','')}"
            texts.append(combined)
            self.meta.append({
                "idx":    len(self.meta),
                "url":    url[:120],
                "text":   text[:200],
                "label":  int(row.get("label", 0)),
                "source": str(row.get("source", "")),
            })

        print(f"  [RAG] Building index on {len(texts)} entries...")

        # ── Mode 1: FAISS + SentenceTransformers ──────────────────────────
        if FAISS_OK and ST_OK:
            try:
                self.model = SentenceTransformer("all-MiniLM-L6-v2")
                embs = self.model.encode(texts, batch_size=64,
                                         show_progress_bar=True,
                                         convert_to_numpy=True)
                norms = np.linalg.norm(embs, axis=1, keepdims=True)
                embs  = embs / (norms + 1e-8)
                self.index = faiss.IndexFlatIP(embs.shape[1])
                self.index.add(embs.astype("float32"))
                faiss.write_index(self.index, str(self.INDEX_PATH))
                with open(self.META_PATH, "wb") as f:
                    pickle.dump(self.meta, f)
                self._mode = "faiss"
                print(f"  [RAG] FAISS index built: {self.index.ntotal} vectors")
                return True
            except Exception as e:
                print(f"  [RAG] FAISS build failed: {e}")

        # ── Mode 2: TF-IDF fallback ────────────────────────────────────────
        if TFIDF_OK:
            try:
                self.tfidf   = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
                self.tfidf_X = self.tfidf.fit_transform(texts)
                with open(self.TFIDF_PATH, "wb") as f:
                    pickle.dump((self.tfidf, self.tfidf_X, self.meta), f)
                self._mode = "tfidf"
                print(f"  [RAG] TF-IDF index built: {self.tfidf_X.shape}")
                return True
            except Exception as e:
                print(f"  [RAG] TF-IDF build failed: {e}")

        print("  [RAG] No index backend available")
        return False

    def load(self) -> bool:
        """Load pre-built index from disk."""
        if self.INDEX_PATH.exists() and self.META_PATH.exists() and FAISS_OK:
            try:
                self.index = faiss.read_index(str(self.INDEX_PATH))
                with open(self.META_PATH, "rb") as f:
                    self.meta = pickle.load(f)
                if ST_OK:
                    self.model = SentenceTransformer("all-MiniLM-L6-v2")
                self._mode = "faiss"
                print(f"  [RAG] Loaded FAISS index: {self.index.ntotal} vectors")
                return True
            except Exception as e:
                print(f"  [RAG] FAISS load error: {e}")

        if self.TFIDF_PATH.exists() and TFIDF_OK:
            try:
                with open(self.TFIDF_PATH, "rb") as f:
                    self.tfidf, self.tfidf_X, self.meta = pickle.load(f)
                self._mode = "tfidf"
                print(f"  [RAG] Loaded TF-IDF index: {self.tfidf_X.shape}")
                return True
            except Exception as e:
                print(f"  [RAG] TF-IDF load error: {e}")
        return False

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RAGResult]:
        k = top_k or self.top_k
        if self._mode == "faiss":
            return self._faiss_search(query, k)
        elif self._mode == "tfidf":
            return self._tfidf_search(query, k)
        return []

    def _faiss_search(self, query: str, k: int) -> List[RAGResult]:
        q = self.model.encode([query], convert_to_numpy=True)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        scores, idxs = self.index.search(q.astype("float32"), k)
        results = []
        for idx, score in zip(idxs[0], scores[0]):
            if 0 <= idx < len(self.meta):
                m = self.meta[idx]
                results.append(RAGResult(
                    idx=m["idx"], text=m["text"], url=m["url"],
                    label=m["label"], source=m["source"],
                    similarity=float(score)
                ))
        return results

    def _tfidf_search(self, query: str, k: int) -> List[RAGResult]:
        q_vec = self.tfidf.transform([query])
        sims  = cosine_similarity(q_vec, self.tfidf_X)[0]
        top   = np.argsort(sims)[::-1][:k]
        results = []
        for idx in top:
            m = self.meta[idx]
            results.append(RAGResult(
                idx=m["idx"], text=m["text"], url=m["url"],
                label=m["label"], source=m["source"],
                similarity=float(sims[idx])
            ))
        return results

    def rag_score(self, url: str = "", text: str = "") -> Tuple[float, List[RAGResult]]:
        """
        Compute RAG-based phishing risk score.
        Returns (score 0-1, top matches).
        """
        query = f"{url} {text[:200]}".strip()
        if not query:
            return 0.0, []
        results = self.retrieve(query)
        if not results:
            return 0.0, []
        # Weighted score: phishing matches contribute more
        phish_matches = [r for r in results if r.label == 1]
        if not phish_matches:
            return 0.1, results
        top_sim = phish_matches[0].similarity
        ratio   = len(phish_matches) / len(results)
        score   = min(1.0, top_sim * ratio * 2)
        return float(score), results

    def format_results(self, results: List[RAGResult]) -> str:
        if not results:
            return "No similar patterns found."
        lines = []
        for r in results:
            label_str = "PHISHING" if r.label == 1 else "LEGITIMATE"
            lines.append(
                f"  [{label_str}] sim={r.similarity:.3f} | "
                f"src={r.source} | {(r.url or r.text)[:80]}"
            )
        return "\n".join(lines)
