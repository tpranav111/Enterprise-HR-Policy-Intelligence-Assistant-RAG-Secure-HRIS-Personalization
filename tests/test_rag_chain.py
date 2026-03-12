import json
from pathlib import Path
from typing import List

import pytest
from langchain_core.documents import Document

from src.rag_chain import HRPolicyRAG


class FakeVectorStore:
    def __init__(self, docs: List[Document]) -> None:
        self.docs = docs

    async def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        return self.docs[:k]


class FakeLLMClient:
    async def agenerate(self, prompt: str) -> str:
        if "No sufficient context was found" in prompt:
            return "I could not find a matching policy in the provided context."
        return "Mocked answer from HF model."


def _write_hris(path: Path) -> None:
    payload = [
        {
            "employee_id": "E80907",
            "name": "Jennifer Mccall",
            "pto_balance": 17,
            "pto_details": [
                {"type": "Annual Leave", "days": 9},
                {"type": "Sick Leave", "days": 6},
            ],
            "employment_status": "Active",
            "location": "Port Danielberg",
            "department": "HR",
            "manager_name": "Ava Bennett",
            "job_title": "HR Generalist",
            "hire_date": "2022-01-12",
            "employment_type": "Full-time",
        }
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.asyncio
async def test_get_relevant_documents_formatting(tmp_path: Path) -> None:
    docs = [
        Document(
            page_content="Policy Title: Remote Work Policy",
            metadata={"doc_type": "policy", "title": "Remote Work Policy"},
        )
    ]
    rag = HRPolicyRAG(
        vector_store=FakeVectorStore(docs),
        llm_client=FakeLLMClient(),
        hris_data_path=None,
    )
    formatted = await rag.get_relevant_documents("remote work", k=1)
    assert "metadata" in formatted[0]
    assert "content" in formatted[0]


@pytest.mark.asyncio
async def test_invalid_employee_id_behavior(tmp_path: Path) -> None:
    hris_file = tmp_path / "hris_api.json"
    _write_hris(hris_file)
    docs = [
        Document(
            page_content="Policy Title: PTO Policy",
            metadata={"doc_type": "policy", "title": "PTO Policy"},
        )
    ]
    rag = HRPolicyRAG(
        vector_store=FakeVectorStore(docs),
        llm_client=FakeLLMClient(),
        hris_data_path=str(hris_file),
        demo_mode=True,
    )
    result = await rag.query("How many PTO days do I have left?", employee_id="E99999")
    assert result["error"] == "Employee ID E99999 not found"


@pytest.mark.asyncio
async def test_secure_mode_access_denied(tmp_path: Path) -> None:
    hris_file = tmp_path / "hris_api.json"
    _write_hris(hris_file)
    docs = [
        Document(
            page_content="Policy Title: PTO Policy",
            metadata={"doc_type": "policy", "title": "PTO Policy"},
        )
    ]
    rag = HRPolicyRAG(
        vector_store=FakeVectorStore(docs),
        llm_client=FakeLLMClient(),
        hris_data_path=str(hris_file),
        demo_mode=False,
        authenticated_employee_id="E10000",
    )
    result = await rag.query("How many PTO days do I have left?", employee_id="E80907")
    assert result["error"] == "Access denied for Employee ID E80907"
