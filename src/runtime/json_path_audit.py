from __future__ import annotations

"""Audit JSON files for embedded absolute paths."""

import json
from pathlib import Path
from typing import Any


SKIP_DIR_NAMES = {".git", "__pycache__", ".phase3-py311", "obj", "bin", ".vscode"}


def _resolve_non_strict(path: Path) -> Path:
    return path.resolve(strict=False)


def _is_under(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _try_relocate_to_repo(project_root: Path, path: Path) -> Path | None:
    project_root_resolved = _resolve_non_strict(project_root)
    path_resolved = _resolve_non_strict(path)
    if _is_under(project_root_resolved, path_resolved):
        return path_resolved

    project_name = project_root_resolved.name
    parts = path_resolved.parts
    for idx, part in enumerate(parts):
        if part != project_name:
            continue
        candidate = project_root_resolved.joinpath(*parts[idx + 1 :])
        if candidate.exists():
            return candidate
    return None


def _classify_absolute_path(project_root: Path, text: str) -> tuple[str, str | None]:
    path = Path(text)
    relocated = _try_relocate_to_repo(project_root, path)
    if relocated is not None:
        try:
            rel = str(relocated.relative_to(_resolve_non_strict(project_root)))
        except ValueError:
            rel = str(relocated)
        return "repo_absolute", rel
    return "external_absolute", None


def _walk_json_values(payload: Any, path_parts: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], str]]:
    found: list[tuple[tuple[str, ...], str]] = []
    if isinstance(payload, str):
        if payload.startswith("/"):
            found.append((path_parts, payload))
        return found
    if isinstance(payload, dict):
        for key, value in payload.items():
            found.extend(_walk_json_values(value, (*path_parts, str(key))))
        return found
    if isinstance(payload, list):
        for idx, value in enumerate(payload):
            found.extend(_walk_json_values(value, (*path_parts, str(idx))))
        return found
    return found


def _json_pointer(path_parts: tuple[str, ...]) -> str:
    if not path_parts:
        return "$"
    return "$." + ".".join(path_parts)


def _iter_json_files(project_root: Path) -> list[Path]:
    paths: list[Path] = []
    for path in project_root.rglob("*.json"):
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        paths.append(path)
    return sorted(paths)


def audit_json_absolute_paths(project_root: Path, *, max_samples: int = 200) -> dict[str, Any]:
    project_root = _resolve_non_strict(project_root)
    files_scanned = 0
    repo_absolute_count = 0
    external_absolute_count = 0
    files_with_repo_absolute = 0
    files_with_external_absolute = 0
    scope_summary: dict[str, dict[str, int]] = {}
    samples: list[dict[str, str]] = []

    for path in _iter_json_files(project_root):
        files_scanned += 1
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rel_path = str(path.relative_to(project_root))
        scope = rel_path.split("/", 1)[0]
        file_repo_hits = 0
        file_external_hits = 0
        for json_path, value in _walk_json_values(payload):
            classification, normalized = _classify_absolute_path(project_root, value)
            if classification == "repo_absolute":
                repo_absolute_count += 1
                file_repo_hits += 1
            else:
                external_absolute_count += 1
                file_external_hits += 1
            scope_bucket = scope_summary.setdefault(scope, {"repo_absolute": 0, "external_absolute": 0})
            scope_bucket[classification] += 1
            if len(samples) < max_samples:
                sample = {
                    "file": rel_path,
                    "json_path": _json_pointer(json_path),
                    "classification": classification,
                    "value": value,
                }
                if normalized is not None:
                    sample["normalized_path"] = normalized
                samples.append(sample)
        if file_repo_hits:
            files_with_repo_absolute += 1
        if file_external_hits:
            files_with_external_absolute += 1

    return {
        "files_scanned": files_scanned,
        "repo_absolute_count": repo_absolute_count,
        "external_absolute_count": external_absolute_count,
        "files_with_repo_absolute": files_with_repo_absolute,
        "files_with_external_absolute": files_with_external_absolute,
        "scope_summary": scope_summary,
        "samples": samples,
    }


__all__ = ["audit_json_absolute_paths"]
