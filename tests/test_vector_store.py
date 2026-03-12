from pathlib import Path
from typing import List

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.vector_store import PolicyVectorStore


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        base = float(len(text))
        return [base, base / 2.0, base / 3.0]


class FakeEmbeddingsDim2(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        base = float(len(text))
        return [base, base / 2.0]


def test_vector_store_create_and_deduplicate() -> None:
    docs = [
        Document(
            page_content="Remote policy allows hybrid schedule",
            metadata={"doc_type": "policy", "title": "Remote Work Policy"},
        ),
        Document(
            page_content="Another copy of remote policy",
            metadata={"doc_type": "policy", "title": "Remote Work Policy"},
        ),
        Document(
            page_content="Employee E80907 PTO details",
            metadata={"doc_type": "hris", "employee_id": "E80907"},
        ),
        Document(
            page_content="Duplicate employee E80907 entry",
            metadata={"doc_type": "hris", "employee_id": "E80907"},
        ),
    ]
    store = PolicyVectorStore("fake-model", embedding=FakeEmbeddings())
    store.create_vector_store(docs)
    results = store.similarity_search_sync("remote policy", k=4)
    keys = [
        (doc.metadata.get("doc_type"), doc.metadata.get("title"), doc.metadata.get("employee_id"))
        for doc in results
    ]
    assert len(results) == 2
    assert ("policy", "Remote Work Policy", None) in keys
    assert ("hris", None, "E80907") in keys


def test_vector_store_save_and_load(tmp_path: Path) -> None:
    docs = [
        Document(
            page_content="Parental leave is ten weeks paid.",
            metadata={"doc_type": "policy", "title": "Parental Leave Policy"},
        )
    ]
    index_dir = tmp_path / "index"
    store = PolicyVectorStore("fake-model", embedding=FakeEmbeddings())
    store.create_vector_store(docs)
    store.save_local(str(index_dir))

    loaded = PolicyVectorStore.load_local(
        str(index_dir), embedding_model_name="fake-model", embedding=FakeEmbeddings()
    )
    results = loaded.similarity_search_sync("parental leave", k=1)
    assert len(results) == 1
    assert results[0].metadata.get("title") == "Parental Leave Policy"


def test_vector_store_load_local_dimension_mismatch_raises(tmp_path: Path) -> None:
    docs = [
        Document(
            page_content="Policy content",
            metadata={"doc_type": "policy", "title": "Policy A"},
        )
    ]
    index_dir = tmp_path / "index_mismatch"
    store = PolicyVectorStore("fake-model", embedding=FakeEmbeddings())
    store.create_vector_store(docs)
    store.save_local(str(index_dir))

    with pytest.raises(ValueError, match="embedding dimension does not match"):
        PolicyVectorStore.load_local(
            str(index_dir),
            embedding_model_name="fake-model",
            embedding=FakeEmbeddingsDim2(),
        )
