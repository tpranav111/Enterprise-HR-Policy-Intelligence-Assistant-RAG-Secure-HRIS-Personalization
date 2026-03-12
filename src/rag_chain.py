from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .prompts import build_prompt
from .schemas import validate_employee_record
from .security import can_access_employee
from .utils import load_json_file, setup_logging
from .vector_store import PolicyVectorStore


class HRPolicyRAG:
    def __init__(
        self,
        vector_store: PolicyVectorStore,
        llm_client: Any,
        hris_data_path: Optional[str] = None,
        demo_mode: bool = True,
        authenticated_employee_id: Optional[str] = None,
    ) -> None:
        self.logger = setup_logging(Path("logs/hr_assistant.log"))
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.hris_data_path = Path(hris_data_path) if hris_data_path else None
        self.demo_mode = demo_mode
        self.authenticated_employee_id = authenticated_employee_id
        self.hris_index: Dict[str, Dict] = {}
        if self.hris_data_path is not None:
            self._load_hris_index()

    def _load_hris_index(self) -> None:
        if not self.hris_data_path or not self.hris_data_path.exists():
            self.logger.warning("HRIS path missing, skipping HRIS index build")
            return
        records = load_json_file(self.hris_data_path)
        if not isinstance(records, list):
            self.logger.warning("HRIS payload must be a list; skipping")
            return
        index: Dict[str, Dict] = {}
        for record in records:
            try:
                employee = validate_employee_record(record).model_dump()
                employee["hire_date"] = str(employee["hire_date"])
                index[employee["employee_id"]] = employee
            except Exception:
                self.logger.warning("Skipping malformed HRIS entry during index build")
        self.hris_index = index
        self.logger.info("Loaded HRIS index with %s entries", len(self.hris_index))

    @staticmethod
    def _is_personal_query(question: str) -> bool:
        lowered = question.lower()
        keywords = [
            "my pto",
            "pto",
            "my leave",
            "my balance",
            "my sick leave",
            "my vacation",
            "employee",
            "how many days do i have",
        ]
        return any(keyword in lowered for keyword in keywords)

    def _format_policy_context(self, docs: List[Dict[str, Any]]) -> str:
        return "\n\n".join(doc["content"] for doc in docs)

    @staticmethod
    def _format_employee_context(employee: Dict[str, Any]) -> str:
        details = ", ".join(
            f"{item['type']}: {item['days']} days" for item in employee.get("pto_details", [])
        )
        return "\n".join(
            [
                f"Employee Name: {employee.get('name', '')}",
                f"Employee ID: {employee.get('employee_id', '')}",
                f"Employment Status: {employee.get('employment_status', '')}",
                f"Location: {employee.get('location', '')}",
                f"PTO Balance: {employee.get('pto_balance', 0)} days",
                f"PTO Details: {details}",
            ]
        )

    async def call_hris_api(self, employee_id: str) -> Dict[str, Any]:
        return self.hris_index.get(employee_id, {})

    async def get_relevant_documents(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        documents = await self.vector_store.similarity_search(query, k=k)
        return [{"metadata": doc.metadata, "content": doc.page_content} for doc in documents]

    def _create_chain(
        self,
        question: str,
        policy_context: str,
        employee_context: str = "",
        is_personal: bool = False,
    ) -> str:
        return build_prompt(
            question=question,
            policy_context=policy_context,
            employee_context=employee_context,
            is_personal=is_personal,
        )

    async def query(
        self,
        question: str,
        employee_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        docs = await self.get_relevant_documents(question, k=5)
        is_personal = self._is_personal_query(question)
        employee_context = ""
        requested_id = employee_id

        if is_personal and requested_id:
            if not can_access_employee(
                requested_employee_id=requested_id,
                authenticated_employee_id=self.authenticated_employee_id,
                demo_mode=self.demo_mode,
            ):
                return {
                    "error": f"Access denied for Employee ID {requested_id}",
                    "sources": docs,
                }
            employee_payload = await self.call_hris_api(requested_id)
            if not employee_payload:
                return {"error": f"Employee ID {requested_id} not found", "sources": docs}
            employee_context = self._format_employee_context(employee_payload)
        elif is_personal and not requested_id:
            return {
                "answer": "Please provide an employee ID for personalized HRIS details.",
                "sources": docs,
            }

        policy_context = self._format_policy_context(docs)
        prompt = self._create_chain(
            question=question,
            policy_context=policy_context,
            employee_context=employee_context,
            is_personal=is_personal,
        )
        try:
            answer = await self.llm_client.agenerate(prompt)
        except Exception as exc:
            self.logger.exception("LLM query failed: %s", exc)
            return {"error": f"Model inference failure: {exc}", "sources": docs}

        return {
            "answer": answer.strip(),
            "sources": docs,
            "employee_id": requested_id if employee_context else None,
        }
