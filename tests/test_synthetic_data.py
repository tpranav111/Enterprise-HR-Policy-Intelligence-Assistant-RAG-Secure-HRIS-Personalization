from pathlib import Path

from src.synthetic_data import (
    generate_synthetic_employees,
    generate_synthetic_policies,
    save_synthetic_data,
)


def test_generate_synthetic_policies_is_deterministic() -> None:
    left = generate_synthetic_policies(12, seed=9)
    right = generate_synthetic_policies(12, seed=9)
    assert left == right
    assert len(left) == 12
    assert {"id", "title", "category", "description", "effective_year", "active"} <= set(
        left[0].keys()
    )


def test_generate_synthetic_employees_has_required_fields() -> None:
    employees = generate_synthetic_employees(15, seed=3)
    assert len(employees) == 15
    expected_fields = {
        "employee_id",
        "name",
        "pto_balance",
        "pto_details",
        "employment_status",
        "location",
        "department",
        "manager_name",
        "job_title",
        "hire_date",
        "employment_type",
    }
    assert expected_fields <= set(employees[0].keys())


def test_save_synthetic_data_creates_files(tmp_path: Path) -> None:
    policy_path = tmp_path / "policies.json"
    hris_path = tmp_path / "hris_api.json"
    save_synthetic_data(
        str(policy_path),
        str(hris_path),
        force=True,
        policy_count=20,
        employee_count=30,
        seed=4,
    )
    assert policy_path.exists()
    assert hris_path.exists()
