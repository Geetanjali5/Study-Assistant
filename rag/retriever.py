"""
RAGRetriever — cosine similarity retrieval with document filtering,
score threshold enforcement, and lightweight keyword overlap boosting.
"""

import re
from typing import Any, Dict, List, Optional

from rag.embeddings import EmbeddingManager
from rag.vector_store import VectorStore

_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to",
    "in", "on", "for", "with", "about", "what", "which", "who", "how", "why",
    "when", "where", "can", "you", "me", "my", "this", "that", "these", "those",
    "from", "by", "as", "at", "it", "its", "be", "been", "do", "does", "did",
    "explain", "tell", "give", "please", "summarize", "summary", "overview",
}


class RAGRetriever:
    """Handles query-based retrieval from the vector store."""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.15,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieves top_k relevant chunks for the given query, optionally filtered by doc_ids.
        Applies hybrid semantic + keyword scoring and enforces score_threshold.
        """
        total_chunks = self.vector_store.get_count()
        if total_chunks == 0:
            return []

        where_filter = None
        if doc_ids:
            clean_ids = [d for d in doc_ids if d]
            if len(clean_ids) == 1:
                where_filter = {"doc_id": clean_ids[0]}
            elif len(clean_ids) > 1:
                where_filter = {"doc_id": {"$in": clean_ids}}

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        fetch_k = min(max(top_k * 2, top_k), total_chunks)

        try:
            query_kwargs: Dict[str, Any] = {
                "query_embeddings": [query_embedding.tolist()],
                "n_results": fetch_k,
            }
            if where_filter:
                query_kwargs["where"] = where_filter

            results = self.vector_store.collection.query(**query_kwargs)
            if not results.get("documents") or not results["documents"][0]:
                return []

            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]
            ids = results["ids"][0]

            query_terms = {
                t for t in re.findall(r"[a-z0-9]+", query.lower())
                if len(t) > 2 and t not in _STOPWORDS
            }

            candidates: List[Dict[str, Any]] = []
            for doc_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
                # Cosine distance in Chroma is in [0, 2]; similarity in [0, 1]
                cosine_sim = max(0.0, min(1.0, 1.0 - float(distance)))

                if query_terms:
                    doc_tokens = set(re.findall(r"[a-z0-9]+", document.lower()))
                    overlap = len(query_terms & doc_tokens) / len(query_terms)
                    hybrid_score = min(1.0, 0.85 * cosine_sim + 0.15 * overlap)
                else:
                    hybrid_score = cosine_sim

                candidates.append(
                    {
                        "id": doc_id,
                        "document": document,
                        "metadata": metadata or {},
                        "similarity_score": round(hybrid_score, 4),
                        "cosine_score": round(cosine_sim, 4),
                        "distance": float(distance),
                    }
                )

            candidates.sort(key=lambda x: x["similarity_score"], reverse=True)

            filtered = [c for c in candidates if c["similarity_score"] >= score_threshold]
            if not filtered and candidates and candidates[0]["similarity_score"] >= 0.08:
                filtered = [candidates[0]]

            final_docs = filtered[:top_k]
            for idx, item in enumerate(final_docs, start=1):
                item["rank"] = idx

            return final_docs

        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []
