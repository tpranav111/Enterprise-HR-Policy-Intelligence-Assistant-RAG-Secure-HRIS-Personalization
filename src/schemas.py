from __future__ import annotations

from datetime import date
from typing import List

from pydantic import BaseModel, Field, ValidationError, field_validator


class PolicyRecord(BaseModel):
    id: int = Field(gt=0)
    title: str = Field(min_length=3)
    category: str = Field(min_length=2)
    description: str = Field(min_length=12)
    effective_year: int
    active: bool

    @field_validator("effective_year")
    @classmethod
    def validate_year(cls, value: int) -> int:
        current_year = date.today().year
        if value < 1990 or value > current_year + 1:
            raise ValueError(f"effective_year={value} is out of expected range")
        return value


class PTODetail(BaseModel):
    type: str = Field(min_length=3)
    days: int = Field(ge=0, le=45)


class EmployeeRecord(BaseModel):
    employee_id: str = Field(min_length=4, max_length=12)
    name: str = Field(min_length=3)
    pto_balance: int = Field(ge=0, le=90)
    pto_details: List[PTODetail]
    employment_status: str = Field(min_length=3)
    location: str = Field(min_length=2)
    department: str = Field(min_length=2)
    manager_name: str = Field(min_length=3)
    job_title: str = Field(min_length=2)
    hire_date: date
    employment_type: str = Field(min_length=2)


def validate_policy_record(record: dict) -> PolicyRecord:
    return PolicyRecord.model_validate(record)


def validate_employee_record(record: dict) -> EmployeeRecord:
    return EmployeeRecord.model_validate(record)


def is_valid_policy_record(record: dict) -> bool:
    try:
        validate_policy_record(record)
        return True
    except ValidationError:
        return False


def is_valid_employee_record(record: dict) -> bool:
    try:
        validate_employee_record(record)
        return True
    except ValidationError:
        return False
