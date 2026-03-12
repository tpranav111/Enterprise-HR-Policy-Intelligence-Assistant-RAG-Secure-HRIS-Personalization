from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

from pydantic import ValidationError

from .schemas import validate_employee_record, validate_policy_record
from .utils import save_json_file, setup_logging


POLICY_CATEGORIES = [
    "PTO / Leave",
    "Sick Leave",
    "Parental Leave",
    "Bereavement Leave",
    "Holidays",
    "Remote Work",
    "Travel Reimbursement",
    "Health Benefits",
    "Dental / Vision",
    "Performance Review",
    "Promotion",
    "Expense Policy",
    "Code of Conduct",
    "Data Security",
    "Equipment / Laptop Policy",
    "Attendance",
    "Overtime",
    "Flexible Work",
    "Learning & Development",
    "Relocation",
    "Immigration / Visa Support",
    "Wellness Benefits",
    "Sabbatical",
    "Harassment / Ethics",
]

POLICY_TITLE_STEMS = [
    "Guidelines",
    "Standard",
    "Program",
    "Policy",
    "Framework",
    "Protocol",
]

DESCRIPTION_FRAGMENTS = [
    "Eligible employees receive manager-reviewed approval before benefit activation.",
    "The company reimburses approved expenses within two payroll cycles.",
    "Requests must be submitted through the HR portal with supporting documentation.",
    "Part-time employees receive prorated eligibility based on contracted weekly hours.",
    "Appeals can be filed with HR Operations within ten business days.",
    "Regional labor regulations may supersede this policy when legally required.",
    "People managers must document exceptions and retain records for audit readiness.",
    "Employees should coordinate with their team lead to ensure coverage continuity.",
]

FIRST_NAMES = [
    "Jennifer",
    "Ava",
    "Noah",
    "Liam",
    "Maya",
    "Olivia",
    "Lucas",
    "Emma",
    "Sophia",
    "Daniel",
    "Priya",
    "Ethan",
    "Mason",
    "Amelia",
    "Riya",
    "Benjamin",
    "Charlotte",
    "Michael",
    "Aria",
    "Elijah",
]

LAST_NAMES = [
    "Mccall",
    "Bennett",
    "Sharma",
    "Lopez",
    "Johnson",
    "Nguyen",
    "Patel",
    "Clark",
    "Singh",
    "Miller",
    "Rivera",
    "Adams",
    "Cooper",
    "Harris",
    "Watson",
    "Parker",
    "Lewis",
    "Hall",
    "Young",
    "Allen",
]

LOCATIONS = [
    "Port Danielberg",
    "Seattle",
    "Austin",
    "Toronto",
    "Dublin",
    "London",
    "Bengaluru",
    "San Francisco",
    "Berlin",
    "Singapore",
]

DEPARTMENTS = [
    "Engineering",
    "HR",
    "Finance",
    "Legal",
    "Sales",
    "Marketing",
    "Operations",
    "IT",
    "Customer Support",
]

JOB_TITLES = [
    "Software Engineer",
    "Senior Analyst",
    "People Operations Partner",
    "HR Generalist",
    "Finance Specialist",
    "Engineering Manager",
    "Data Analyst",
    "Product Manager",
    "Support Lead",
    "Recruiter",
]

EMPLOYMENT_TYPES = ["Full-time", "Part-time", "Contractor"]
EMPLOYMENT_STATUSES = ["Active", "Resigned", "On Leave"]

LEAVE_TYPES = ["Annual Leave", "Sick Leave", "Personal Leave", "Parental Leave"]


def _build_policy_description(category: str, rng: random.Random) -> str:
    first = rng.choice(DESCRIPTION_FRAGMENTS)
    second = rng.choice(DESCRIPTION_FRAGMENTS)
    while second == first:
        second = rng.choice(DESCRIPTION_FRAGMENTS)
    return f"{category} coverage is available under documented eligibility criteria. {first} {second}"


def generate_synthetic_policies(num_records: int, seed: int = 42) -> List[Dict]:
    rng = random.Random(seed)
    policies: List[Dict] = []
    current_year = date.today().year

    for i in range(num_records):
        category = POLICY_CATEGORIES[i % len(POLICY_CATEGORIES)]
        effective_year = rng.randint(current_year - 7, current_year)
        active = effective_year >= current_year - 2 or rng.random() < 0.25
        title = f"{category} {rng.choice(POLICY_TITLE_STEMS)}"
        policy = {
            "id": 5000 + i,
            "title": title,
            "category": category,
            "description": _build_policy_description(category, rng),
            "effective_year": effective_year,
            "active": active,
        }
        try:
            validate_policy_record(policy)
            policies.append(policy)
        except ValidationError as exc:
            raise ValueError(f"Generated invalid policy record: {policy}") from exc
    return policies


def _generate_name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def _generate_pto_details(rng: random.Random) -> List[Dict]:
    details = []
    total = 0
    for leave_type in LEAVE_TYPES:
        days = rng.randint(0, 12)
        details.append({"type": leave_type, "days": days})
        total += days
    if total == 0:
        details[0]["days"] = 5
    return details


def generate_synthetic_employees(num_records: int, seed: int = 42) -> List[Dict]:
    rng = random.Random(seed)
    employees: List[Dict] = []
    start_date = date(2016, 1, 1)

    for i in range(num_records):
        pto_details = _generate_pto_details(rng)
        pto_balance = sum(item["days"] for item in pto_details)
        employee = {
            "employee_id": f"E{80000 + i:05d}",
            "name": _generate_name(rng),
            "pto_balance": pto_balance,
            "pto_details": pto_details,
            "employment_status": rng.choices(
                EMPLOYMENT_STATUSES, weights=[0.82, 0.13, 0.05], k=1
            )[0],
            "location": rng.choice(LOCATIONS),
            "department": rng.choice(DEPARTMENTS),
            "manager_name": _generate_name(rng),
            "job_title": rng.choice(JOB_TITLES),
            "hire_date": (
                start_date + timedelta(days=rng.randint(0, 365 * 10))
            ).isoformat(),
            "employment_type": rng.choices(
                EMPLOYMENT_TYPES, weights=[0.78, 0.14, 0.08], k=1
            )[0],
        }
        try:
            validate_employee_record(employee)
            employees.append(employee)
        except ValidationError as exc:
            raise ValueError(f"Generated invalid employee record: {employee}") from exc
    return employees


def save_synthetic_data(
    policy_path: str,
    hris_path: str,
    force: bool = False,
    policy_count: int = 120,
    employee_count: int = 220,
    seed: int = 42,
) -> None:
    logger = setup_logging(Path("logs/hr_assistant.log"))
    policy_file = Path(policy_path)
    hris_file = Path(hris_path)

    if not force and policy_file.exists() and hris_file.exists():
        logger.info("Synthetic files already exist. Skipping generation.")
        return

    logger.info(
        "Generating synthetic datasets (policies=%s, employees=%s, seed=%s)",
        policy_count,
        employee_count,
        seed,
    )
    policies = generate_synthetic_policies(policy_count, seed=seed)
    employees = generate_synthetic_employees(employee_count, seed=seed + 1)
    save_json_file(policy_file, policies)
    save_json_file(hris_file, employees)
    logger.info("Synthetic data files saved to %s and %s", policy_file, hris_file)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate synthetic HR datasets.")
    parser.add_argument("--policy-path", default="data/policies.json")
    parser.add_argument("--hris-path", default="data/hris_api.json")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--policy-count", type=int, default=120)
    parser.add_argument("--employee-count", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    save_synthetic_data(
        policy_path=args.policy_path,
        hris_path=args.hris_path,
        force=args.force,
        policy_count=args.policy_count,
        employee_count=args.employee_count,
        seed=args.seed,
    )
