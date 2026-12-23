"""Short-lived, account-bound evidence from native Codex 0.168.0 model discovery."""

import hashlib
import re
import secrets
from time import monotonic
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from contextflux.core.config import MODEL_PATTERN
from contextflux.integrations.codex import SUBSCRIPTION_VERSION
from contextflux.providers.base import decode
from contextflux.routing.complexity import EFFORTS
from contextflux.routing.policies import CatalogStatus
from contextflux.routing.registry import Advertised, ModelMetadata, ModelProfile, ModelRegistry

_CLIENT = tuple(map(int, SUBSCRIPTION_VERSION.split(".")))
_ASSERTIONS = frozenset(
    {
        "structured_output",
        "tools",
        "custom_tools",
        "parallel_tools",
        "coding",
        "tool_choice",
        "codex_initialization",
        "tool_namespaces",
        "web_search",
    }
)
_BOOL_FIELDS = (
    "available",
    "disabled",
    "supported_in_api",
    "support_verbosity",
    "supports_reasoning_summary_parameter",
    "node_repl_disabled",
    "use_responses_lite",
    "supports_parallel_tool_calls",
    "supports_reasoning_effort_updates",
    "supports_search_tool",
)
Reject = Literal[
    "invalid_row",
    "invalid_version",
    "invalid_capabilities",
    "hidden",
    "unavailable",
    "newer_client",
    "access_program",  # Legacy persisted discovery reports.
    "invalid_access_program",
    "operator_filter",
    "unknown_effort",
    "duplicate",
]
ProgramShape = Literal[
    "absent",
    "null",
    "empty",
    "standard",
    "specialized",
    "standard_and_specialized",
    "unknown_only",
    "invalid_object",
    "missing_cyber",
    "invalid_list",
    "invalid_item",
    "oversized",
]
_SPECIALIZED = frozenset({"daybreak_blue", "daybreak_red"})
_INVALID_PROGRAMS = {"invalid_object", "missing_cyber", "invalid_list", "invalid_item", "oversized"}


class CatalogDiagnostics(BaseModel):
    """Finite labels and numbers only. No row fields enter diagnostics."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    response_received: bool = False
    schema_recognized: bool = False
    records_parsed: int = 0
    valid: int = 0
    invalid: int = 0
    availability_rejections: int = 0
    capability_rejections: int = 0
    accepted: int = 0
    inventory_only: int = 0
    access_program_shapes: dict[ProgramShape, int] = Field(default_factory=dict)
    with_unknown_programs: int = 0
    with_extra_program_fields: int = 0
    with_program_availability: int = 0
    with_unknown_program_fields: int = 0
    unrecognized_program_availability: int = 0
    dotted_versions: int = 0
    rejected: dict[Reject, int] = Field(default_factory=dict)
    publication: Literal[
        "not_observed",
        "pending",
        "published",
        "empty",
        "rejected",
        "superseded",
        "oversized",
        "invalid_schema",
        "failed",
        "expired",
    ] = "not_observed"
    binding: Literal["unbound", "bound", "mismatch"] = "unbound"
    snapshot_age_seconds: float | None = None

    def reject(self, reason: Reject) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1
        if reason in (
            "invalid_row",
            "invalid_capabilities",
            "invalid_version",
            "invalid_access_program",
            "duplicate",
        ):
            self.invalid += 1
            self.capability_rejections += int(reason == "invalid_capabilities")
        else:
            self.valid += 1
            if reason == "unknown_effort":
                self.capability_rejections += 1
            else:
                self.availability_rejections += 1


def _version(value: object) -> tuple[int, ...] | None:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}", value):
        return tuple(map(int, value.split(".")))
    if (
        isinstance(value, list)
        and len(value) == 3
        and all(type(n) is int and 0 <= n <= 999999 for n in value)
    ):
        return tuple(value)
    return None


def _program_shape(row: dict, report: CatalogDiagnostics) -> ProgramShape:
    """Project Codex 0.168.0 explicit choices without retaining or selecting a program."""
    if "available_access_programs" not in row:
        return "absent"
    access = row["available_access_programs"]
    if access is None:
        return "null"
    if not isinstance(access, dict):
        return "invalid_object"
    if "cyber" not in access:
        return "missing_cyber"
    report.with_extra_program_fields += int(len(access) > 1)
    # Newer Codex schema. Recognize only the field and value shape, never report
    # caller enrollment or treat this as a grant for the pinned client.
    if "daybreak_availability" in access:
        report.with_program_availability += 1
        if access["daybreak_availability"] not in (
            "available",
            "enrollment_required",
            "unavailable_for_model",
            "default",
        ):
            report.unrecognized_program_availability += 1
    known_fields = 2 if "daybreak_availability" in access else 1
    report.with_unknown_program_fields += int(len(access) > known_fields)
    choices = access["cyber"]
    if not isinstance(choices, list):
        return "invalid_list"
    if len(choices) > 16:
        return "oversized"
    if not all(isinstance(choice, str) for choice in choices):
        return "invalid_item"
    if not choices:
        return "empty"
    # The native decoder ignores future string variants and retains known ones.
    standard = "standard" in choices
    specialized = any(choice in _SPECIALIZED for choice in choices)
    report.with_unknown_programs += int(
        any(choice != "standard" and choice not in _SPECIALIZED for choice in choices)
    )
    if standard:
        return "standard_and_specialized" if specialized else "standard"
    return "specialized" if specialized else "unknown_only"


def _validate(row: dict, shape: ProgramShape) -> Reject | None:
    if row.get("visibility") not in ("list", "hide", "none") or any(
        k in row and type(row[k]) is not bool for k in _BOOL_FIELDS
    ):
        return "invalid_row"
    version = _version(row.get("minimal_client_version", [0, 0, 0]))
    if version is None:
        return "invalid_version"
    if row["visibility"] != "list":
        return "hidden"
    if not row.get("available", True) or row.get("disabled"):
        return "unavailable"
    if version > _CLIENT:
        return "newer_client"
    if shape in _INVALID_PROGRAMS:
        return "invalid_access_program"
    window = row.get("context_window")
    percent = row.get("effective_context_window_percent", 95)
    modalities = row.get("input_modalities", ["text"])
    levels = row.get("supported_reasoning_levels", [])
    if (
        (window is not None and (type(window) is not int or not 0 < window < 2**63))
        or type(percent) is not int
        or not 0 < percent <= 100
        or not isinstance(modalities, list)
        or not modalities
        or len(modalities) > 8
        or any(m not in ("text", "image", "audio") for m in modalities)
        or "supported_reasoning_levels" not in row
        or not isinstance(levels, list)
        or len(levels) > 16
        or row.get("shell_type")
        not in (None, "default", "local", "unified_exec", "shell_command", "disabled")
        or row.get("tool_mode") not in (None, "direct", "code_mode", "code_mode_only")
        or row.get("apply_patch_tool_type") not in (None, "freeform")
    ):
        return "invalid_capabilities"
    seen = set()
    for level in levels:
        if not isinstance(level, dict) or not isinstance(level.get("effort"), str):
            return "invalid_capabilities"
        if level["effort"] not in EFFORTS:
            return "unknown_effort"
        if level["effort"] in seen:
            return "invalid_capabilities"
        seen.add(level["effort"])
    default = row.get("default_reasoning_level")
    if default is not None and (not isinstance(default, str) or default not in seen):
        return "invalid_capabilities"
    return None


def _entry(row: dict, operator: ModelMetadata | None, shape: ProgramShape) -> ModelProfile:
    """Only positive evidence for capabilities. No pricing or quality inference."""
    efforts = {level["effort"] for level in row.get("supported_reasoning_levels", [])}
    tier = operator.tier if operator else None
    raw_window = row.get("context_window")
    window = None
    if raw_window:
        window = raw_window * row.get("effective_context_window_percent", 95) // 100 or None
        if window and operator and operator.context_window:
            window = min(window, operator.context_window)
    advertised = set(row.get("input_modalities", []))
    for source, cap in (
        ("support_verbosity", "verbosity"),
        ("supports_reasoning_summary_parameter", "reasoning_summary"),
        ("use_responses_lite", "responses_lite"),
        ("supports_search_tool", "tool_search"),
        ("supports_parallel_tool_calls", "parallel_tools"),
        ("supports_reasoning_effort_updates", "effort_updates"),
    ):
        if row.get(source) is True:
            advertised.add(cap)
    shell = row.get("shell_type")
    if shell in ("unified_exec", "shell_command"):
        advertised.add(shell)
    if row.get("apply_patch_tool_type") == "freeform":
        advertised.add("apply_patch")
    if row.get("tool_mode") in ("code_mode", "code_mode_only") and not row.get(
        "node_repl_disabled"
    ):
        advertised.add("code_mode")
    asserted = set(operator.capabilities & _ASSERTIONS) if operator else set()
    if row.get("supports_parallel_tool_calls") is False:
        asserted.discard("parallel_tools")
    caps = advertised | asserted | {"responses", "streaming"} | {"effort:" + e for e in efforts}
    if "input_modalities" not in row:
        caps.add("text")
    # Keep newly visible records out of shadow recommendations. This local
    # compatibility precaution makes no assertion about account entitlements.
    inventory_only = (
        shape in ("specialized", "unknown_only")
        or len(row.get("available_access_programs") or {}) > 1
        or (operator is not None and operator.inventory_only)
    )
    model = ModelMetadata(
        model_id=row["slug"],
        provider="openai",
        tier=tier,
        context_window=window,
        capabilities=caps,
        inventory_only=inventory_only,
    )
    return ModelProfile(
        model=model,
        advertised=Advertised(
            context_window=raw_window,
            default_effort=row.get("default_reasoning_level"),
            shell_type=row.get("shell_type"),
            tool_mode=row.get("tool_mode"),
            reasoning_efforts=tuple(e for e in EFFORTS if e in efforts),
            capabilities=tuple(sorted(advertised)),
        ),
        operator_assertions=tuple(sorted(asserted)),
    )


class CodexCatalog:
    """A wrapper owns one snapshot. A new discovery invalidates prior evidence."""

    def __init__(self, registered: ModelRegistry):
        self.registered = registered
        self._key = secrets.token_bytes(32)
        self._generation = 0
        self._snapshot: ModelRegistry | None = None
        self._account = b""
        self._published = 0.0
        self._display_bound = True
        self._report = CatalogDiagnostics()

    def _scope(self, account: str) -> bytes:
        return hashlib.blake2b(account.encode(), key=self._key, digest_size=24).digest()

    def invalidate(self) -> int:
        self._generation += 1
        self._snapshot = None
        self._account = b""
        self._report = CatalogDiagnostics(publication="pending")
        return self._generation

    def begin(self, account: str) -> tuple[int, CatalogDiagnostics]:
        generation = self.invalidate()
        self._account = self._scope(account)
        self._display_bound = True
        self._report.binding = "bound"
        return generation, self._report

    def observe(
        self, generation: int, account: str, payload: bytes | dict, *, session_secret: str = ""
    ) -> CatalogDiagnostics:
        if generation != self._generation:
            return CatalogDiagnostics(response_received=True, publication="superseded")
        if not account or self._account and self._scope(account) != self._account:
            return CatalogDiagnostics(binding="mismatch", publication="rejected")
        self._account = self._scope(account)
        report = self._report
        report.response_received = True
        report.binding = "bound"
        report.publication = "invalid_schema"
        try:
            obj = decode(payload) if isinstance(payload, bytes) else payload
        except (ValueError, RecursionError):
            return report
        if (
            not isinstance(obj, dict)
            or not isinstance(obj.get("models"), list)
            or obj.get("error") is not None
        ):
            return report
        rows = obj["models"]
        report.schema_recognized = True
        report.records_parsed = len(rows)
        if len(rows) > 256:
            report.publication = "oversized"
            return report
        seen = set()
        snapshot = ModelRegistry()
        for row in rows:
            slug = row.get("slug") if isinstance(row, dict) else None
            if (
                not isinstance(slug, str)
                or not re.fullmatch(MODEL_PATTERN, slug)
                or slug.lower().startswith(("sk-", "bearer."))
                or slug == account
                or (len(account) >= 8 and account in slug)
                or session_secret
                and session_secret in slug
            ):
                report.reject("invalid_row")
                continue
            if slug in seen:
                report.reject("duplicate")
                continue
            seen.add(slug)
            report.dotted_versions += int(isinstance(row.get("minimal_client_version"), str))
            shape = _program_shape(row, report)
            shapes = report.access_program_shapes
            shapes[shape] = shapes.get(shape, 0) + 1
            if reason := _validate(row, shape):
                report.reject(reason)
                continue
            registered = self.registered.get(slug)
            if self.registered and (not registered or registered.provider != "openai"):
                report.reject("operator_filter")
                continue
            snapshot.register_profile(_entry(row, registered, shape))
            report.valid += 1
        if "duplicate" in report.rejected or not snapshot:
            report.publication = "rejected" if rows else "empty"
            return report
        self._snapshot = snapshot
        self._published = monotonic()
        report.accepted = len(snapshot)
        report.inventory_only = sum(model.inventory_only for model in snapshot)
        report.publication = "published"
        report.snapshot_age_seconds = 0
        return report

    def diagnostics(self, account: str) -> CatalogDiagnostics:
        if not account or not self._account:
            return CatalogDiagnostics()
        if self._account != self._scope(account):
            return CatalogDiagnostics(binding="mismatch")
        return self._current()

    def _current(self) -> CatalogDiagnostics:
        report = self._report.model_copy()
        if self._snapshot:
            age = max(0, monotonic() - self._published)
            report.snapshot_age_seconds = round(age, 3)
            if age >= 300:
                report.publication = "expired"
        return report

    def inventory(self) -> dict:
        """Explicit local display only. Never attach this to telemetry or a public endpoint."""
        report = self._current()
        if not self._display_bound:
            report = CatalogDiagnostics(binding="mismatch")
        return {
            "catalog": report.model_dump(),
            "models": [
                self._snapshot.profile(k).inventory()
                for k in sorted(m.model_id for m in self._snapshot)
            ]
            if report.publication == "published" and self._snapshot
            else [],
        }

    def for_account(self, account: str) -> ModelRegistry | None:
        return self.lookup(account)[0]

    def lookup(self, account: str) -> tuple[ModelRegistry | None, CatalogStatus]:
        report = self.diagnostics(account)
        # Do not display a different account's snapshot on wrapper shutdown.
        self._display_bound = report.binding == "bound"
        if report.publication == "expired":
            return None, "expired"
        if report.publication != "published":
            return None, "unavailable"
        return self._snapshot, "available"
