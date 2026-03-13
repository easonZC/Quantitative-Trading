from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PHASE3_ACTIVE_STATE_CANONICAL = "runtime/state/phase3/baseline_report_active.json"
PHASE3_ACTIVE_STATE_LEGACY = "conf/exec/baseline_report_phase3_active.json"
PHASE3_ACTIVE_STATE_POINTER = "runtime/state/phase3/baseline_report_active.pointer.json"
PHASE3_ACTIVE_STATE_INDEX = "runtime/state/phase3/CURRENT_POINTERS.json"

PROMOTED_ROOT = "artifacts/promoted"
PROMOTED_POINTERS_INDEX = "artifacts/promoted/CURRENT_POINTERS.json"
PROMOTED_CURRENT_INDEX = "artifacts/promoted/CURRENT_PROMOTED.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_project_path(project_root: Path, raw_path: str) -> Path:
    path = Path(str(raw_path))
    if not path.is_absolute():
        path = project_root / path
    return path


def _to_repo_relative(project_root: Path, raw_path: Any) -> str | None:
    if raw_path in (None, ""):
        return None
    path = Path(str(raw_path))
    if not path.is_absolute():
        return str(path)
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except Exception:
        return str(path)


def _sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=True, indent=2)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _read_json(path: Path) -> Any | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception:
        return None


def ensure_semantic_roots(project_root: Path) -> None:
    for relative in (
        "artifacts/promoted",
        "runtime/state/phase3",
        "experiments/phase2",
        "experiments/phase3",
        "experiments/phase4",
        "analysis/phase4/sensitivity",
        "analysis/validation",
        "runtime/logs/maintenance",
    ):
        _resolve_project_path(project_root, relative).mkdir(parents=True, exist_ok=True)


def write_phase3_active_baseline_state(
    project_root: Path,
    *,
    payload: dict[str, Any],
    compatibility_legacy_copy: bool = True,
) -> dict[str, Path]:
    ensure_semantic_roots(project_root)

    canonical_path = _resolve_project_path(project_root, PHASE3_ACTIVE_STATE_CANONICAL)
    legacy_path = _resolve_project_path(project_root, PHASE3_ACTIVE_STATE_LEGACY)
    pointer_path = _resolve_project_path(project_root, PHASE3_ACTIVE_STATE_POINTER)
    index_path = _resolve_project_path(project_root, PHASE3_ACTIVE_STATE_INDEX)

    _write_json_atomic(canonical_path, payload)
    if compatibility_legacy_copy:
        _write_json_atomic(legacy_path, payload)

    pointer_payload = {
        "schema_version": 2,
        "pointer_kind": "runtime_state",
        "canonical_role": "phase3_active_baseline_state",
        "canonical_layer": "runtime/state/phase3",
        "canonical_layer_status": "live_runtime_state_with_legacy_compatibility",
        "updated_at_utc": _utc_now(),
        "canonical_pointer_path": PHASE3_ACTIVE_STATE_POINTER,
        "canonical_state_path": PHASE3_ACTIVE_STATE_CANONICAL,
        "future_canonical_state_path": PHASE3_ACTIVE_STATE_CANONICAL,
        "legacy_compatibility_path": PHASE3_ACTIVE_STATE_LEGACY,
        "canonical_state_sha256": _sha256_file(canonical_path),
        "legacy_compatibility_sha256": _sha256_file(legacy_path) if compatibility_legacy_copy else None,
        "canonical_state_authoritative": True,
        "legacy_payload_authoritative": False,
        "payload_summary": {
            "generated_at_utc": payload.get("generated_at_utc"),
            "manifest_run_id": dict(payload.get("manifest", {})).get("run_id"),
            "manifest_model_signature": dict(payload.get("manifest", {})).get("model_signature"),
            "manifest_run_mode": dict(payload.get("manifest", {})).get("run_mode"),
            "selected_models_count": len(payload.get("selected_models", []) or []),
        },
        "source_lineage": {
            "source_baseline_report": _to_repo_relative(project_root, payload.get("source_baseline_report")),
        },
        "transition_notes": [
            "runtime/state/phase3/baseline_report_active.json is now the canonical live state file.",
            "conf/exec/baseline_report_phase3_active.json remains a legacy compatibility copy.",
        ],
    }
    _write_json_atomic(pointer_path, pointer_payload)
    _write_json_atomic(
        index_path,
        {
            "schema_version": 2,
            "layer": "runtime/state/phase3",
            "updated_at_utc": _utc_now(),
            "status": "live_runtime_state_with_legacy_compatibility",
            "entries": [
                {
                    "canonical_role": "phase3_active_baseline_state",
                    "canonical_state_path": PHASE3_ACTIVE_STATE_CANONICAL,
                    "pointer_manifest": PHASE3_ACTIVE_STATE_POINTER,
                    "legacy_compatibility_path": PHASE3_ACTIVE_STATE_LEGACY,
                }
            ],
        },
    )
    return {
        "canonical_state_path": canonical_path,
        "legacy_compatibility_path": legacy_path,
        "pointer_manifest_path": pointer_path,
    }


def sync_promoted_artifact_metadata(
    project_root: Path,
    *,
    category: str,
    canonical_role: str,
    canonical_report_path: str,
    legacy_payload_root: str,
    payload_summary: dict[str, Any],
    source_lineage: dict[str, Any],
    notes: list[str],
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Path]:
    ensure_semantic_roots(project_root)

    current_dir = _resolve_project_path(project_root, f"{PROMOTED_ROOT}/{category}/current")
    current_dir.mkdir(parents=True, exist_ok=True)
    canonical_report = _resolve_project_path(project_root, canonical_report_path)

    metadata_payload: dict[str, Any] = {
        "schema_version": 2,
        "metadata_kind": "promoted_artifact",
        "canonical_role": canonical_role,
        "canonical_layer": PROMOTED_ROOT,
        "metadata_status": "canonical_metadata_live_legacy_payloads_retained",
        "updated_at_utc": _utc_now(),
        "category": category,
        "canonical_report_path": _to_repo_relative(project_root, canonical_report_path),
        "canonical_report_sha256": _sha256_file(canonical_report),
        "legacy_payload_root": _to_repo_relative(project_root, legacy_payload_root),
        "legacy_payload_authoritative": True,
        "payload_summary": payload_summary,
        "source_lineage": {
            key: _to_repo_relative(project_root, value) if isinstance(value, (str, Path)) else value
            for key, value in source_lineage.items()
        },
        "notes": list(notes),
    }
    if extra_metadata:
        metadata_payload.update(extra_metadata)

    pointer_payload = {
        "schema_version": 2,
        "pointer_kind": "promoted_artifact",
        "canonical_role": canonical_role,
        "canonical_layer": PROMOTED_ROOT,
        "canonical_layer_status": "canonical_metadata_live_legacy_payloads_retained",
        "updated_at_utc": metadata_payload["updated_at_utc"],
        "canonical_pointer_path": f"{PROMOTED_ROOT}/{category}/current/pointer_manifest.json",
        "canonical_report_path": metadata_payload["canonical_report_path"],
        "canonical_report_sha256": metadata_payload["canonical_report_sha256"],
        "canonical_metadata_path": f"{PROMOTED_ROOT}/{category}/current/metadata.json",
        "legacy_payload_root": metadata_payload["legacy_payload_root"],
        "legacy_payload_authoritative": True,
        "payload_summary": metadata_payload["payload_summary"],
        "source_lineage": metadata_payload["source_lineage"],
        "notes": metadata_payload["notes"],
    }

    metadata_path = current_dir / "metadata.json"
    pointer_path = current_dir / "pointer_manifest.json"
    _write_json_atomic(metadata_path, metadata_payload)
    _write_json_atomic(pointer_path, pointer_payload)

    pointer_index_path = _resolve_project_path(project_root, PROMOTED_POINTERS_INDEX)
    current_index_path = _resolve_project_path(project_root, PROMOTED_CURRENT_INDEX)
    existing_index = _read_json(current_index_path)
    entries: list[dict[str, Any]] = []
    if isinstance(existing_index, dict):
        existing_entries = existing_index.get("entries", [])
        if isinstance(existing_entries, list):
            entries = [item for item in existing_entries if str(item.get("canonical_role", "")) != canonical_role]

    entry = {
        "canonical_role": canonical_role,
        "category": category,
        "metadata_path": f"{PROMOTED_ROOT}/{category}/current/metadata.json",
        "pointer_manifest": f"{PROMOTED_ROOT}/{category}/current/pointer_manifest.json",
        "canonical_report_path": metadata_payload["canonical_report_path"],
        "legacy_payload_root": metadata_payload["legacy_payload_root"],
    }
    entries.append(entry)
    entries = sorted(entries, key=lambda item: str(item.get("canonical_role", "")))

    index_payload = {
        "schema_version": 2,
        "layer": PROMOTED_ROOT,
        "updated_at_utc": _utc_now(),
        "status": "canonical_metadata_live_legacy_payloads_retained",
        "entries": entries,
    }
    _write_json_atomic(current_index_path, index_payload)
    _write_json_atomic(pointer_index_path, index_payload)
    return {
        "metadata_path": metadata_path,
        "pointer_manifest_path": pointer_path,
        "current_index_path": current_index_path,
    }


def write_experiment_phase_index(
    project_root: Path,
    *,
    phase: str,
    payload: dict[str, Any],
) -> Path:
    ensure_semantic_roots(project_root)
    index_path = _resolve_project_path(project_root, f"experiments/{phase}/CURRENT.json")
    wrapped_payload = {
        "schema_version": 1,
        "phase": phase,
        "updated_at_utc": _utc_now(),
        **payload,
    }
    _write_json_atomic(index_path, wrapped_payload)
    return index_path


def write_experiment_run_metadata(
    project_root: Path,
    *,
    phase: str,
    run_id: str,
    payload: dict[str, Any],
) -> Path:
    ensure_semantic_roots(project_root)
    metadata_path = _resolve_project_path(project_root, f"experiments/{phase}/runs/{run_id}/metadata.json")
    wrapped_payload = {
        "schema_version": 1,
        "phase": phase,
        "run_id": str(run_id),
        "updated_at_utc": _utc_now(),
        **payload,
    }
    _write_json_atomic(metadata_path, wrapped_payload)
    return metadata_path
