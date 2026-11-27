"""Lightweight, persistent Vector Store for AI Tutor RAG."""

import os
import json
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from .document_processor import DocumentChunk
from .embeddings import GeminiEmbeddingService


class VectorStore:
    """Stores text chunks and their embedding vectors with persistence and similarity search."""

    def __init__(self, storage_dir: str = ".vector_store", embedding_service: Optional[GeminiEmbeddingService] = None):
        self.storage_dir = storage_dir
        self.embedding_service = embedding_service or GeminiEmbeddingService()
        self.chunks: List[DocumentChunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self._load()

    def add_chunks(self, chunks: List[DocumentChunk]):
        """Embed and append new chunks to the vector store."""
        if not chunks:
            return

        texts = [c.text for c in chunks]
        new_vectors = self.embedding_service.embed_texts(texts)
        new_vectors_np = np.array(new_vectors, dtype=np.float32)

        if self.embeddings is None or len(self.embeddings) == 0:
            self.embeddings = new_vectors_np
            self.chunks = list(chunks)
        else:
            # Check dimension match
            if self.embeddings.shape[1] == new_vectors_np.shape[1]:
                self.embeddings = np.vstack([self.embeddings, new_vectors_np])
                self.chunks.extend(chunks)
            else:
                # Embedding dimension changed (e.g., switched from fallback to real model)
                # Re-embed all chunks with current service
                self.chunks.extend(chunks)
                all_texts = [c.text for c in self.chunks]
                re_vectors = self.embedding_service.embed_texts(all_texts)
                self.embeddings = np.array(re_vectors, dtype=np.float32)

        self.save()

    def search(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
        filter_doc_id: Optional[str] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Perform cosine similarity search for the query string.
        Returns a list of (DocumentChunk, similarity_score) sorted descending by score.
        """
        if not self.chunks or self.embeddings is None or len(self.embeddings) == 0:
            return []

        query_vec = np.array(self.embedding_service.embed_query(query), dtype=np.float32)

        # Dimension alignment check
        if query_vec.shape[0] != self.embeddings.shape[1]:
            # Re-embed all chunks if embedding dimensions mismatch
            all_texts = [c.text for c in self.chunks]
            self.embeddings = np.array(self.embedding_service.embed_texts(all_texts), dtype=np.float32)

        # Cosine similarity: (A . B) / (||A|| * ||B||)
        # Assuming normalized vectors, dot product = cosine similarity
        query_norm = np.linalg.norm(query_vec)
        if query_norm > 0:
            query_vec = query_vec / query_norm

        scores = np.dot(self.embeddings, query_vec)

        # Keyword boost: if exact words from query appear in chunk text, give a modest boost
        q_words = set(query.lower().split())
        boosted_scores = []
        for idx, base_score in enumerate(scores):
            chunk = self.chunks[idx]
            if filter_doc_id and chunk.doc_id != filter_doc_id:
                boosted_scores.append(-1.0)
                continue

            chunk_lower = chunk.text.lower()
            matched = sum(1 for w in q_words if len(w) > 3 and w in chunk_lower)
            boost = min(0.15, matched * 0.03)
            final_score = float(base_score) + boost
            boosted_scores.append(final_score)

        ranked_indices = np.argsort(boosted_scores)[::-1]

        results: List[Tuple[DocumentChunk, float]] = []
        for idx in ranked_indices:
            score = boosted_scores[idx]
            if score < min_score:
                break
            results.append((self.chunks[idx], float(score)))
            if len(results) >= top_k:
                break

        return results

    def get_document_stats(self) -> Dict[str, Any]:
        """Return summary of stored documents."""
        docs_map: Dict[str, Dict[str, Any]] = {}
        total_chunks = len(self.chunks)
        total_tokens = sum(c.token_count for c in self.chunks)

        for c in self.chunks:
            if c.doc_id not in docs_map:
                docs_map[c.doc_id] = {
                    "source_name": c.source_name,
                    "chunk_count": 0,
                    "pages": set()
                }
            docs_map[c.doc_id]["chunk_count"] += 1
            if c.page_number:
                docs_map[c.doc_id]["pages"].add(c.page_number)

        doc_list = []
        for doc_id, data in docs_map.items():
            doc_list.append({
                "doc_id": doc_id,
                "source_name": data["source_name"],
                "chunk_count": data["chunk_count"],
                "page_count": len(data["pages"]) if data["pages"] else 1
            })

        return {
            "total_documents": len(docs_map),
            "total_chunks": total_chunks,
            "total_approx_words": total_tokens,
            "documents": doc_list
        }

    def delete_document(self, doc_id: str):
        """Remove all chunks associated with doc_id."""
        keep_indices = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        self.chunks = [self.chunks[i] for i in keep_indices]
        if self.embeddings is not None and len(keep_indices) > 0:
            self.embeddings = self.embeddings[keep_indices]
        else:
            self.embeddings = None
        self.save()

    def clear(self):
        """Clear all stored documents and vectors."""
        self.chunks = []
        self.embeddings = None
        meta_path = os.path.join(self.storage_dir, "metadata.json")
        emb_path = os.path.join(self.storage_dir, "embeddings.npy")
        if os.path.exists(meta_path):
            os.remove(meta_path)
        if os.path.exists(emb_path):
            os.remove(emb_path)

    def save(self):
        """Persist vector store to disk."""
        os.makedirs(self.storage_dir, exist_ok=True)
        meta_path = os.path.join(self.storage_dir, "metadata.json")
        emb_path = os.path.join(self.storage_dir, "embeddings.npy")

        serialized_chunks = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "source_name": c.source_name,
                "text": c.text,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "token_count": c.token_count,
                "metadata": c.metadata or {}
            }
            for c in self.chunks
        ]

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(serialized_chunks, f, ensure_ascii=False, indent=2)

        if self.embeddings is not None:
            np.save(emb_path, self.embeddings)

    def _load(self):
        """Load persisted vector store if available."""
        meta_path = os.path.join(self.storage_dir, "metadata.json")
        emb_path = os.path.join(self.storage_dir, "embeddings.npy")

        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    raw_chunks = json.load(f)
                self.chunks = [
                    DocumentChunk(
                        chunk_id=item["chunk_id"],
                        doc_id=item["doc_id"],
                        source_name=item["source_name"],
                        text=item["text"],
                        page_number=item.get("page_number"),
                        chunk_index=item.get("chunk_index", 0),
                        token_count=item.get("token_count", 0),
                        metadata=item.get("metadata", {})
                    )
                    for item in raw_chunks
                ]
            except Exception as e:
                print(f"[Warning] Failed to load metadata: {e}")
                self.chunks = []

        if os.path.exists(emb_path):
            try:
                self.embeddings = np.load(emb_path)
            except Exception as e:
                print(f"[Warning] Failed to load embeddings: {e}")
                self.embeddings = None
