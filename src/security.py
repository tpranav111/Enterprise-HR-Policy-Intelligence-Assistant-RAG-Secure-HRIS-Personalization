from __future__ import annotations


def can_access_employee(
    requested_employee_id: str | None,
    authenticated_employee_id: str | None,
    demo_mode: bool,
) -> bool:
    if not requested_employee_id:
        return False
    if demo_mode:
        return True
    if not authenticated_employee_id:
        return False
    return requested_employee_id.strip() == authenticated_employee_id.strip()
