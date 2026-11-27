"""Embedding generation module supporting Gemini text-embedding-004 with fallback."""

import os
import time
import math
import numpy as np
from typing import List, Optional


class GeminiEmbeddingService:
    """Manages text embeddings via Google Gemini embedding models."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-embedding-001"):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model = model
        self._client = None
        self._init_client()

    def set_api_key(self, api_key: str):
        """Update API key and reinitialize client."""
        self.api_key = api_key.strip()
        self._init_client()

    def _init_client(self):
        if not self.api_key:
            self._client = None
            return

        try:
            # Modern google-genai SDK
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
            self._sdk_type = "genai"
        except Exception:
            try:
                # Fallback to google-generativeai SDK
                import google.generativeai as genai_legacy
                genai_legacy.configure(api_key=self.api_key)
                self._client = genai_legacy
                self._sdk_type = "legacy"
            except Exception as e:
                print(f"[Warning] Failed to initialize Gemini embedding client: {e}")
                self._client = None

    def embed_texts(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        """Generate normalized embedding vectors for a list of texts."""
        if not texts:
            return []

        # If no client or API key is set, use local lightweight fallback
        if not self._client or not self.api_key:
            return [self._fallback_embed(t) for t in texts]

        results: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_embeddings = self._embed_batch_with_retry(batch)
            results.extend(batch_embeddings)

        return results

    def embed_query(self, query: str) -> List[float]:
        """Embed a single search query."""
        results = self.embed_texts([query])
        return results[0] if results else self._fallback_embed(query)

    def _embed_batch_with_retry(self, batch: List[str], max_retries: int = 3) -> List[List[float]]:
        """Embed batch with exponential backoff on transient errors."""
        for attempt in range(max_retries):
            try:
                if self._sdk_type == "genai":
                    # google.genai Client
                    # Handle text-embedding-004
                    response = self._client.models.embed_content(
                        model=self.model,
                        contents=batch
                    )
                    # response.embeddings is a list of ContentEmbedding objects
                    embeddings = [emb.values for emb in response.embeddings]
                    return [self._normalize(e) for e in embeddings]
                else:
                    # legacy google.generativeai
                    result = self._client.embed_content(
                        model=f"models/{self.model}",
                        content=batch,
                        task_type="retrieval_document"
                    )
                    raw_emb = result.get('embedding', [])
                    # Could be single vector or list of vectors
                    if raw_emb and isinstance(raw_emb[0], list):
                        return [self._normalize(e) for e in raw_emb]
                    elif raw_emb:
                        return [self._normalize(raw_emb)]
                    return [self._fallback_embed(t) for t in batch]

            except Exception as e:
                time.sleep(1.5 ** attempt)
                if attempt == max_retries - 1:
                    print(f"[Warning] Embedding error: {e}. Falling back to local vector representation.")
                    return [self._fallback_embed(t) for t in batch]

        return [self._fallback_embed(t) for t in batch]

    def _normalize(self, vec: List[float]) -> List[float]:
        """L2 normalize vector."""
        arr = np.array(vec, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm
        return arr.tolist()

    def _fallback_embed(self, text: str, dim: int = 256) -> List[float]:
        """
        Deterministic lightweight hash-based pseudo-embedding.
        Ensures the application functions smoothly without crashing when no API key is provided yet.
        """
        vec = np.zeros(dim, dtype=np.float32)
        words = text.lower().split()
        for idx, word in enumerate(words):
            h = hash(word) % dim
            weight = 1.0 / math.log2(idx + 2)
            vec[h] += weight

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()
