import json
from datetime import date
from pathlib import Path

from src.document_loader import PolicyDocumentLoader


def _write_json(path: Path, payload: list[dict]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_policy_pruning_and_formatting(tmp_path: Path) -> None:
    current_year = date.today().year
    policies = [
        {
            "id": 5000,
            "title": "Remote Work Policy",
            "category": "Remote Work",
            "description": "Employees can work remotely up to three days per week.",
            "effective_year": current_year,
            "active": True,
        },
        {
            "id": 5001,
            "title": "Legacy PTO Rule",
            "category": "PTO / Leave",
            "description": "Old PTO rule no longer in effect.",
            "effective_year": current_year - 5,
            "active": False,
        },
        {
            "id": 5002,
            "title": "Still Active Legacy Rule",
            "category": "Code of Conduct",
            "description": "Legacy but active rule remains in effect.",
            "effective_year": current_year - 6,
            "active": True,
        },
    ]
    employees = [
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
            "hire_date": "2022-05-06",
            "employment_type": "Full-time",
        }
    ]
    policy_path = tmp_path / "policies.json"
    hris_path = tmp_path / "hris_api.json"
    _write_json(policy_path, policies)
    _write_json(hris_path, employees)

    loader = PolicyDocumentLoader(str(policy_path), str(hris_path))
    policy_docs = loader.load_policy_documents()
    assert len(policy_docs) == 2
    assert "Policy ID: 5000" in policy_docs[0].page_content
    assert "Policy Title: Remote Work Policy" in policy_docs[0].page_content
    assert "Description: Employees can work remotely up to three days per week." in policy_docs[
        0
    ].page_content

    employee_docs = loader.load_employee_documents()
    assert len(employee_docs) == 1
    assert "Employee Name: Jennifer Mccall" in employee_docs[0].page_content
    assert "Employee ID: E80907" in employee_docs[0].page_content
    assert employee_docs[0].metadata["doc_type"] == "hris"
