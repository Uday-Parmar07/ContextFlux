"""Offline reference validation, result privacy and independent recovery checks."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.references import new_reference, payload_hash, valid_reference
from contextflux.retrieval.schemas import (
    AdmissionResult,
    ContextRecord,
    ContextScope,
    RecoveryResult,
    StoreLimits,
)
from contextflux.retrieval.storage import StorageError

SCOPE = ContextScope(tenant_id="org", conversation_id="chat")


def test_random_references() -> None:
    refs = {new_reference() for _ in range(500)}
    assert len(refs) == 500
    assert all(valid_reference(ref) and ref.startswith("ccr:v1:") for ref in refs)
    assert (
        payload_hash(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


@pytest.mark.parametrize(
    "value",
    [
        "",
        "ccr:v2:" + "a" * 64,
        "ccr:v1:" + "A" * 64,
        "ccr:v1:" + "0" * 63,
        "ccr:v1:" + "0" * 65,
        new_reference() + "\n",
        "fetch " + new_reference(),
        "../../demo.sqlite",
        None,
        b"bytes",
        pytest.param("a" * 1_000_000, id="oversized"),
    ],
)
def test_untrusted_input_never_reaches_storage(value: object) -> None:
    assert not valid_reference(value)
    store = Mock(get=AsyncMock())
    result = asyncio.run(RecoveryEngine(store).recover(scope=SCOPE, reference=value))
    assert result.status == "unavailable"
    store.get.assert_not_awaited()


@pytest.mark.parametrize("field", ["tenant_id", "conversation_id"])
@pytest.mark.parametrize("bad", ["", " ", "x" * 129, "a\nb", None, 1])
def test_scope_validation(field: str, bad: object) -> None:
    with pytest.raises(ValidationError):
        ContextScope.model_validate({"tenant_id": "a", "conversation_id": "b", field: bad})


@pytest.mark.parametrize(
    "limits",
    [
        {"max_entries": 0},
        {"max_total_bytes": -1},
        {"max_payload_bytes": True},
        {"ttl_seconds": float("nan")},
        {"ttl_seconds": 0},
        {"ttl_seconds": float("inf")},
    ],
)
def test_invalid_limits(limits: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        StoreLimits.model_validate(limits)


def test_recovery_default_and_budget() -> None:
    assert isinstance(RecoveryEngine().store, InMemoryContextStore)
    with pytest.raises(ValueError):
        RecoveryEngine(max_bytes=-1)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"pending": True}, "unavailable"),
        ({"scope": ContextScope(tenant_id="other", conversation_id="chat")}, "unavailable"),
        ({"reference": new_reference()}, "unavailable"),
        ({"expires_at": 5.0}, "unavailable"),
        ({"content": "different"}, "integrity_failed"),
        ({"digest": "0" * 64}, "integrity_failed"),
        ({"size_bytes": 9}, "integrity_failed"),
        ({"size_bytes": 1024}, "unavailable"),
    ],
)
def test_recheck_returned_record(changes: dict[str, object], expected: str) -> None:
    ref = new_reference()
    record = ContextRecord(
        reference=ref,
        content="fixture",
        scope=SCOPE,
        created_at=1.0,
        expires_at=10.0,
        size_bytes=7,
        digest=payload_hash(b"fixture"),
    )
    store = Mock(clock=lambda: 5.0, get=AsyncMock(return_value=record.model_copy(update=changes)))
    result = asyncio.run(RecoveryEngine(store, max_bytes=10).recover(scope=SCOPE, reference=ref))
    assert result.status == expected and result.content is None


def test_no_backend_error_details() -> None:
    store = Mock(get=AsyncMock(side_effect=StorageError("synthetic-detail")))
    result = asyncio.run(RecoveryEngine(store).recover(scope=SCOPE, reference=new_reference()))
    assert result.status == "storage_error"
    assert "synthetic-detail" not in result.model_dump_json() + repr(result)


def test_no_payload_in_validation_exception() -> None:
    with pytest.raises(ValidationError) as error:
        ContextRecord.model_validate({"content": "synthetic-private", "reference": "invalid"})
    assert "synthetic-private" not in str(error.value)


def test_failure_results_cannot_contain_payload_or_reference() -> None:
    with pytest.raises(ValidationError) as error:
        RecoveryResult(status="unavailable", content="synthetic-secret", size_bytes=16)
    assert "synthetic-secret" not in str(error.value)
    with pytest.raises(ValidationError):
        AdmissionResult(status="capacity", reference=new_reference())
    with pytest.raises(ValidationError):
        AdmissionResult(status="pending")
    with pytest.raises(ValidationError):
        ContextScope(tenant_id="bad\x00id", conversation_id="chat")
