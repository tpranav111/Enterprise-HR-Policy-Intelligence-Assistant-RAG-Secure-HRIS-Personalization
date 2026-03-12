from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Iterable, List, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS

from .utils import setup_logging

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings


class SimpleHashEmbeddings(Embeddings):
    """Offline-safe deterministic fallback embedding."""

    def __init__(self, size: int = 128):
        self.size = size

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.size
        words = text.lower().split()
        if not words:
            return vector
        for token in words:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.size
            vector[idx] += 1.0
        norm = sum(x * x for x in vector) ** 0.5
        if norm == 0:
            return vector
        return [x / norm for x in vector]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class PolicyVectorStore:
    def __init__(
        self,
        embedding_model_name: str,
        embedding: Optional[Embeddings] = None,
    ) -> None:
        self.logger = setup_logging(Path("logs/hr_assistant.log"))
        self.embedding_model_name = embedding_model_name
        self.embedding: Embeddings = embedding or self._build_embeddings(embedding_model_name)
        self.store: Optional[FAISS] = None

    def _embedding_dimension(self) -> int:
        probe = self.embedding.embed_query("dimension probe")
        if not probe:
            raise ValueError("Embedding model returned an empty vector")
        return len(probe)

    def _build_embeddings(self, model_name: str) -> Embeddings:
        try:
            self.logger.info("Loading embedding model: %s", model_name)
            return HuggingFaceEmbeddings(model_name=model_name)
        except Exception as exc:
            self.logger.warning(
                "Falling back to SimpleHashEmbeddings because embedding model failed: %s",
                exc,
            )
            return SimpleHashEmbeddings()

    def create_vector_store(self, documents: List[Document]) -> None:
        if not documents:
            raise ValueError("Cannot build vector store from empty document list")
        self.store = FAISS.from_documents(documents, self.embedding)
        self.logger.info("Created FAISS vector store with %s documents", len(documents))

    def _dedup_key(self, document: Document) -> str:
        metadata = document.metadata or {}
        if metadata.get("doc_type") == "policy" and metadata.get("title"):
            return f"policy::{metadata['title']}"
        if metadata.get("doc_type") == "hris" and metadata.get("employee_id"):
            return f"hris::{metadata['employee_id']}"
        return f"content::{hashlib.sha256(document.page_content.encode('utf-8')).hexdigest()}"

    def _deduplicate(self, documents: Iterable[Document], k: int) -> List[Document]:
        deduped: List[Document] = []
        seen = set()
        for document in documents:
            key = self._dedup_key(document)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(document)
            if len(deduped) >= k:
                break
        return deduped

    def similarity_search_sync(self, query: str, k: int = 5) -> List[Document]:
        if self.store is None:
            raise RuntimeError("Vector store is not initialized")
        fetch_k = max(k * 4, 10)
        try:
            docs = self.store.similarity_search(query, k=fetch_k)
        except AssertionError as exc:
            raise RuntimeError(
                "FAISS index dimension mismatch detected. Rebuild the vector store."
            ) from exc
        return self._deduplicate(docs, k)

    async def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        return await asyncio.to_thread(self.similarity_search_sync, query, k)

    def save_local(self, path: str) -> None:
        if self.store is None:
            raise RuntimeError("Vector store is not initialized")
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        self.store.save_local(str(target))
        self.logger.info("Saved vector store to %s", target)

    @classmethod
    def load_local(
        cls,
        path: str,
        embedding_model_name: str,
        embedding: Optional[Embeddings] = None,
    ) -> "PolicyVectorStore":
        instance = cls(embedding_model_name=embedding_model_name, embedding=embedding)
        source = Path(path)
        instance.store = FAISS.load_local(
            str(source),
            embeddings=instance.embedding,
            allow_dangerous_deserialization=True,
        )
        index_dimension = int(getattr(instance.store.index, "d", 0))
        embedding_dimension = instance._embedding_dimension()
        if index_dimension and index_dimension != embedding_dimension:
            raise ValueError(
                "Stored FAISS index embedding dimension does not match current "
                f"embedding model (index={index_dimension}, current={embedding_dimension})."
            )
        instance.logger.info("Loaded vector store from %s", source)
        return instance
