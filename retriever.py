import re
import time
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from rank_bm25 import BM25Okapi

try:
    from sentence_transformers import CrossEncoder
    _CE_AVAILABLE = True
except Exception:
    _CE_AVAILABLE = False

PAGE_RE = re.compile(r"\[Page\s+(\d+)\]")

def extract_page(chunk: str) -> Optional[int]:
    m = PAGE_RE.search(chunk)
    return int(m.group(1)) if m else None


def normalize_scores(xs: List[float]) -> List[float]:
    if not xs:
        return []
    lo, hi = min(xs), max(xs)
    if hi - lo < 1e-9:
        return [0.0 for _ in xs]
    return [(x - lo) / (hi - lo + 1e-9) for x in xs]


class HybridRetriever:
    """Hybrid retrieval (dense + BM25) with optional Cross‑Encoder re‑rank."""
    def __init__(
        self,
        dense_search_fn,
        chunks: List[str],
        k_faiss: int = 30,
        k_bm25: int = 50,
        k_merged: int = 20,
        alpha_dense: float = 0.6,
        cross_encoder_model: Optional[str] = None,
    ):
        self.dense_search = dense_search_fn
        self.chunks = chunks
        self.k_faiss = k_faiss
        self.k_bm25 = k_bm25
        self.k_merged = k_merged
        self.alpha = alpha_dense

        # Prepare BM25
        self._bm25_tokens = [c.lower().split() for c in chunks]
        self._bm25 = BM25Okapi(self._bm25_tokens)

        # Optional Cross‑Encoder
        self._ce = None
        if cross_encoder_model and _CE_AVAILABLE:
            try:
                self._ce = CrossEncoder(cross_encoder_model)
            except Exception:
                self._ce = None

    def bm25_top(self, query: str, k: int) -> Tuple[List[str], List[float], List[int]]:
        q_tokens = query.lower().split()
        scores = self._bm25.get_scores(q_tokens)
        idx = np.argsort(scores)[::-1][:k]
        return [self.chunks[i] for i in idx], [float(scores[i]) for i in idx], idx.tolist()

    def search(self, query: str, k_prompt: int = 8) -> Tuple[List[str], Dict[str, Any]]:
        t0 = time.time()

        # Dense
        d_chunks, d_scores = self.dense_search(query, self.k_faiss)
        d_idx = [self.chunks.index(c) for c in d_chunks] if d_chunks else []

        # BM25
        b_chunks, b_scores, b_idx = self.bm25_top(query, self.k_bm25)

        # Fuse
        nd = normalize_scores(d_scores)
        nb = normalize_scores(b_scores)
        d_map = {d_idx[i]: nd[i] for i in range(len(d_idx))}
        b_map = {b_idx[i]: nb[i] for i in range(len(b_idx))}
        all_ids = set(d_map.keys()) | set(b_map.keys())

        fused = []
        for i in all_ids:
            s = self.alpha * d_map.get(i, 0.0) + (1 - self.alpha) * b_map.get(i, 0.0)
            fused.append((i, s))
        fused.sort(key=lambda x: x[1], reverse=True)
        fused_ids = [i for i, _ in fused[: self.k_merged]]

        # Optional re‑rank
        rerank_used = False
        if self._ce is not None and fused_ids:
            pairs = [(query, self.chunks[i]) for i in fused_ids]
            ce_scores = self._ce.predict(pairs).tolist()
            order = np.argsort(ce_scores)[::-1].tolist()
            fused_ids = [fused_ids[i] for i in order]
            rerank_used = True

        final = [self.chunks[i] for i in fused_ids[:k_prompt]]
        meta = {
            "latency_ms": round((time.time() - t0) * 1000, 2),
            "rerank_used": rerank_used,
            "top_pages": sorted({extract_page(c) for c in final if extract_page(c) is not None}),
            "fused_count": len(fused_ids),
        }
        return final, meta