"""Standardized execution status and anti-silent-fallback reporting utilities.

Every scientific analysis, model-fitting, auditing, and pipeline script MUST
report both normal execution (``STATUS_NORMAL``) and non-normal / degraded /
fallback execution (``STATUS_DEGRADED``, ``STATUS_SKIPPED``, ``STATUS_FAILED``)
loudly via logs/stdout and structured provenance dictionaries.
"""

from __future__ import annotations

import logging
from typing import Any

STATUS_NORMAL = "NORMAL"
STATUS_DEGRADED = "DEGRADED"
STATUS_SKIPPED = "SKIPPED"
STATUS_FAILED = "FAILED"

_DEFAULT_LOGGER = logging.getLogger("pipeline.status")


def report_status(
    component: str,
    status: str,
    detail: str,
    *,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
    logger_obj: logging.Logger | None = None,
    emit_stdout: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit an unmistakable status message and return a structured status record.

    Both normal paths (``status == STATUS_NORMAL`` and ``fallback_used=False``)
    and non-normal paths (``DEGRADED`` / ``SKIPPED`` / ``FAILED`` or
    ``fallback_used=True``) emit clearly tagged messages so callers, logs, and
    saved JSON manifests can always distinguish healthy execution from any
    fallback or partial degradation.
    """
    log = logger_obj if logger_obj is not None else _DEFAULT_LOGGER
    norm_status = str(status).upper()
    if fallback_used and norm_status == STATUS_NORMAL:
        norm_status = STATUS_DEGRADED

    if norm_status == STATUS_NORMAL and not fallback_used:
        tag = "[STATUS: NORMAL]"
        msg = f"{tag} {component}: {detail}"
        log.info(msg)
    elif norm_status == STATUS_FAILED:
        tag = "[STATUS: FAILED]"
        reason_part = f" | reason={fallback_reason}" if fallback_reason else ""
        msg = f"{tag} {component}: {detail}{reason_part}"
        log.error(msg)
    else:
        tag = (
            "[STATUS: DEGRADED | FALLBACK]"
            if fallback_used
            else f"[STATUS: {norm_status}]"
        )
        reason_part = f" | reason={fallback_reason}" if fallback_reason else ""
        msg = f"{tag} {component}: {detail}{reason_part}"
        log.warning(msg)

    if emit_stdout:
        print(msg, flush=True)

    record: dict[str, Any] = {
        "component": component,
        "status": norm_status,
        "fallback_used": bool(fallback_used),
        "fallback_reason": fallback_reason,
        "detail": detail,
    }
    if extra:
        record.update(extra)
    return record
