from __future__ import annotations

from functools import lru_cache

from fastapi import HTTPException

from ..services.case_store import CaseNotFound, CaseStore


@lru_cache(maxsize=1)
def get_store() -> CaseStore:
    return CaseStore()


def require_case(case_id: str) -> str:
    if not get_store().exists(case_id):
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
    return case_id


__all__ = ["get_store", "require_case", "CaseNotFound"]
