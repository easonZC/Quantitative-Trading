from __future__ import annotations

"""Controlled repair companion for the maintained preflight surfaces."""

from pathlib import Path
import subprocess
import sys
from typing import Any


DEFAULT_REPAIR_STEPS = (
    "normalize_promoted_reports",
    "materialize_model_sidecars",
    "refresh_tracked_live_state",
    "audit_preflight",
)


def _script_path(project_root: Path, relative_path: str) -> Path:
    return project_root / relative_path


def _build_step_commands(project_root: Path, *, sidecar_kind: str) -> dict[str, list[str]]:
    python = sys.executable
    return {
        "normalize_promoted_reports": [
            python,
            str(_script_path(project_root, "scripts/maintenance/normalize_promoted_model_reports.py")),
        ],
        "materialize_model_sidecars": [
            python,
            str(_script_path(project_root, "scripts/maintenance/materialize_model_spec_sidecars.py")),
            "--kind",
            sidecar_kind,
        ],
        "refresh_tracked_live_state": [
            python,
            str(_script_path(project_root, "scripts/maintenance/refresh_tracked_live_state.py")),
        ],
        "audit_preflight": [
            python,
            str(_script_path(project_root, "scripts/maintenance/audit_preflight.py")),
            "--fail-on-errors",
        ],
    }


def _run_step(project_root: Path, *, step_name: str, command: list[str]) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        cwd=str(project_root),
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "step": step_name,
        "command": command,
        "exit_code": int(completed.returncode),
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def repair_preflight_surfaces(
    project_root: Path,
    *,
    sidecar_kind: str = "all",
    run_audit: bool = True,
    selected_steps: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    steps = tuple(selected_steps) if selected_steps is not None else DEFAULT_REPAIR_STEPS
    if not run_audit:
        steps = tuple(step for step in steps if step != "audit_preflight")

    commands = _build_step_commands(project_root, sidecar_kind=sidecar_kind)
    results: list[dict[str, Any]] = []
    status = "ok"

    for step_name in steps:
        command = commands.get(step_name)
        if command is None:
            results.append(
                {
                    "step": step_name,
                    "command": [],
                    "exit_code": 1,
                    "stdout": "",
                    "stderr": f"Unknown repair step: {step_name}",
                },
            )
            status = "error"
            break

        result = _run_step(project_root, step_name=step_name, command=command)
        results.append(result)
        if result["exit_code"] != 0:
            status = "error"
            break

    return {
        "status": status,
        "project_root": str(project_root),
        "sidecar_kind": sidecar_kind,
        "run_audit": run_audit,
        "selected_steps": list(steps),
        "step_count": len(results),
        "steps": results,
    }


__all__ = [
    "DEFAULT_REPAIR_STEPS",
    "repair_preflight_surfaces",
]
