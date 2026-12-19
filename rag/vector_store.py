"""
VectorStore — ChromaDB PersistentClient with cosine similarity, multi-document
management, batch insertion, and representative chunk sampling for study workflows.
"""

import os
import uuid
from typing import Any, Dict, List, Optional

import chromadb
import numpy as np
from langchain_core.documents import Document


class VectorStore:
    """Manages multi-document embeddings in a ChromaDB vector store."""

    def __init__(
        self,
        collection_name: str = "study_documents",
        persist_directory: str = "data/vector_store",
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        """Initializes the ChromaDB client and cosine-space collection."""
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "description": "Document embeddings for Study AI Assistant",
            },
        )
        print(f"Vector store initialized. Collection: {self.collection_name}")
        print(f"Existing chunks in collection: {self.collection.count()}")

    def add_documents(self, documents: List[Document], embeddings: np.ndarray):
        """
        Adds chunked documents and embeddings in safe batches.
        """
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings.")
        if not documents:
            return

        ids: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        documents_texts: List[str] = []
        embeddings_list: List[List[float]] = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"chunk_{uuid.uuid4().hex[:10]}_{i}"
            ids.append(doc_id)

            metadata = dict(doc.metadata or {})
            sanitized: Dict[str, Any] = {}
            for k, v in metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    sanitized[k] = v
                else:
                    sanitized[k] = str(v)
            sanitized.setdefault("chunk_index", i)
            sanitized["content_length"] = len(doc.page_content)
            metadatas.append(sanitized)

            documents_texts.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        batch_size = 100
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.add(
                ids=ids[start:end],
                metadatas=metadatas[start:end],
                documents=documents_texts[start:end],
                embeddings=embeddings_list[start:end],
            )

        print(f"Added {len(documents)} chunk(s). Total in store: {self.collection.count()}")

    def list_documents(self) -> List[Dict[str, Any]]:
        """
        Aggregates unique documents stored in the collection with chunk counts.
        """
        if not self.collection or self.collection.count() == 0:
            return []

        result = self.collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []

        docs_map: Dict[str, Dict[str, Any]] = {}
        for meta in metadatas:
            if not meta:
                continue
            filename = meta.get("source_file") or meta.get("source") or "Untitled Document"
            doc_id = meta.get("doc_id") or filename
            if doc_id not in docs_map:
                docs_map[doc_id] = {
                    "doc_id": doc_id,
                    "filename": filename,
                    "file_type": meta.get("file_type", ""),
                    "chunk_count": 0,
                    "uploaded_at": meta.get("uploaded_at", ""),
                    "pages": set(),
                }
            docs_map[doc_id]["chunk_count"] += 1
            page = meta.get("page")
            if page not in (None, "", "N/A"):
                docs_map[doc_id]["pages"].add(str(page))

        docs_list = []
        for item in docs_map.values():
            pages = item.pop("pages")
            item["page_count"] = len(pages)
            docs_list.append(item)

        docs_list.sort(key=lambda d: d.get("uploaded_at", ""), reverse=True)
        return docs_list

    def delete_document(self, doc_id: str) -> int:
        """
        Removes all chunks belonging to a specific doc_id. Returns count deleted.
        """
        if not self.collection or self.collection.count() == 0:
            return 0

        existing = self.collection.get(where={"doc_id": doc_id}, include=[])
        matched_ids = existing.get("ids") or []
        if not matched_ids:
            return 0

        self.collection.delete(ids=matched_ids)
        return len(matched_ids)

    def get_document_chunks(
        self,
        doc_ids: Optional[List[str]] = None,
        max_chunks: int = 24,
    ) -> List[Dict[str, Any]]:
        """
        Retrieves ordered chunks across selected documents (or all documents).
        If total chunks exceed max_chunks, evenly samples across the full span
        so summaries, quizzes, and flashcards cover the entire material.
        """
        if not self.collection or self.collection.count() == 0:
            return []

        where_filter = None
        if doc_ids:
            clean_ids = [d for d in doc_ids if d]
            if len(clean_ids) == 1:
                where_filter = {"doc_id": clean_ids[0]}
            elif len(clean_ids) > 1:
                where_filter = {"doc_id": {"$in": clean_ids}}

        result = self.collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )

        docs = result.get("documents") or []
        metas = result.get("metadatas") or []
        ids = result.get("ids") or []

        items = [
            {"id": cid, "document": text, "metadata": meta or {}}
            for cid, text, meta in zip(ids, docs, metas)
        ]

        items.sort(
            key=lambda x: (
                x["metadata"].get("doc_id", ""),
                int(x["metadata"].get("chunk_index", 0) or 0),
            )
        )

        if len(items) <= max_chunks:
            return items

        # Evenly sample across the ordered chunks from start to end
        step = len(items) / max_chunks
        sampled = [items[min(int(i * step), len(items) - 1)] for i in range(max_chunks)]
        return sampled

    def get_count(self) -> int:
        """Returns the total number of chunks in the collection."""
        return self.collection.count() if self.collection else 0

    def reset(self):
        """Deletes and recreates the collection (clears all documents)."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "description": "Document embeddings for Study AI Assistant",
            },
        )
        print("Vector store reset successfully.")
