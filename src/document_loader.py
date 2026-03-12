from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Dict, List

from langchain_core.documents import Document
from pydantic import ValidationError

from .schemas import validate_employee_record, validate_policy_record
from .utils import load_json_file, setup_logging


class PolicyDocumentLoader:
    def __init__(self, policy_path: str, hris_path: str) -> None:
        self.policy_path = Path(policy_path)
        self.hris_path = Path(hris_path)
        self.logger = setup_logging(Path("logs/hr_assistant.log"))

    def _load_json_list(self, file_path: Path) -> List[Dict]:
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")
        payload = load_json_file(file_path)
        if not isinstance(payload, list):
            raise ValueError(f"File must contain a list of JSON records: {file_path}")
        return payload

    def load_policies(self) -> List[Dict]:
        records = self._load_json_list(self.policy_path)
        valid_records: List[Dict] = []
        for record in records:
            try:
                model = validate_policy_record(record)
                valid_records.append(model.model_dump())
            except ValidationError as exc:
                self.logger.warning("Skipping malformed policy record: %s", exc)
        self.logger.info("Loaded %s valid policy records", len(valid_records))
        return valid_records

    def load_hris_records(self) -> List[Dict]:
        records = self._load_json_list(self.hris_path)
        valid_records: List[Dict] = []
        for record in records:
            try:
                model = validate_employee_record(record)
                dumped = model.model_dump()
                dumped["hire_date"] = model.hire_date.isoformat()
                valid_records.append(dumped)
            except ValidationError as exc:
                self.logger.warning("Skipping malformed HRIS record: %s", exc)
        self.logger.info("Loaded %s valid HRIS records", len(valid_records))
        return valid_records

    @staticmethod
    def should_include_policy(policy: Dict) -> bool:
        current_year = date.today().year
        return bool(policy.get("active")) or int(policy.get("effective_year", 0)) >= (
            current_year - 2
        )

    def load_policy_documents(self) -> List[Document]:
        documents: List[Document] = []
        for policy in self.load_policies():
            if not self.should_include_policy(policy):
                continue
            content = "\n".join(
                [
                    f"Policy ID: {policy['id']}",
                    f"Policy Title: {policy['title']}",
                    f"Category: {policy['category']}",
                    f"Effective Year: {policy['effective_year']}",
                    f"Description: {policy['description']}",
                    f"Active: {policy['active']}",
                ]
            )
            metadata = {
                "doc_type": "policy",
                "policy_id": policy["id"],
                "title": policy["title"],
                "category": policy["category"],
                "effective_year": policy["effective_year"],
                "active": policy["active"],
            }
            documents.append(Document(page_content=content, metadata=metadata))
        self.logger.info("Prepared %s policy documents", len(documents))
        return documents

    def load_employee_documents(self) -> List[Document]:
        documents: List[Document] = []
        for employee in self.load_hris_records():
            details = ", ".join(
                f"{item['type']}: {item['days']} days" for item in employee["pto_details"]
            )
            content = "\n".join(
                [
                    f"Employee Name: {employee['name']}",
                    f"Employee ID: {employee['employee_id']}",
                    f"Employment Status: {employee['employment_status']}",
                    f"Location: {employee['location']}",
                    f"PTO Balance: {employee['pto_balance']} days",
                    f"PTO Details: {details}",
                    f"Department: {employee['department']}",
                    f"Manager: {employee['manager_name']}",
                    f"Job Title: {employee['job_title']}",
                    f"Hire Date: {employee['hire_date']}",
                    f"Employment Type: {employee['employment_type']}",
                ]
            )
            metadata = {
                "doc_type": "hris",
                "name": employee["name"],
                "employee_id": employee["employee_id"],
                "employment_status": employee["employment_status"],
                "location": employee["location"],
            }
            documents.append(Document(page_content=content, metadata=metadata))
        self.logger.info("Prepared %s employee documents", len(documents))
        return documents
