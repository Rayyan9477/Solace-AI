"""IF-11/IF-20: memory honours the therapy contracts with forwarded obo tokens (WS-17.18).

Synthetic data only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI

from services.memory_service.src.api import router
from services.memory_service.src.schemas import ContextAssemblyRequest
from solace_testing.contracts import verify_provider

pytestmark = pytest.mark.contract
CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "therapy__memory"


def test_if11_memory_satisfies_the_therapy_contracts(memory_service_inmem, obo_headers) -> None:
    files = sorted(CONTRACTS.glob("*.json"))
    assert files, f"no contract files in {CONTRACTS}"
    examples = [json.loads(p.read_text(encoding="utf-8"))["request"]["body_example"] for p in files]
    for example in examples:  # memory drops an unknown key, so a misspelled one would pass below
        assert set(example) <= set(ContextAssemblyRequest.model_fields), "not a field of memory's request"
    owners = {example["user_id"] for example in examples}
    assert len(owners) == 1, "one token serves the whole directory"
    headers = obo_headers(owners.pop())  # verify_provider passes the consumer's name, not the interaction
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/memory")
    app.state.memory_service = memory_service_inmem
    results = verify_provider(app, CONTRACTS, auth_headers=lambda _consumer: headers)
    assert len(results) == len(files)
