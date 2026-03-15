from __future__ import annotations

from pathlib import Path

import src.runtime.preflight_repair as repair


def test_repair_preflight_surfaces_runs_default_steps_in_order(
    monkeypatch,
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)
    calls: list[tuple[str, list[str]]] = []

    def _fake_run_step(_: Path, *, step_name: str, command: list[str]) -> dict[str, object]:
        calls.append((step_name, command))
        return {
            "step": step_name,
            "command": command,
            "exit_code": 0,
            "stdout": f"{step_name} ok",
            "stderr": "",
        }

    monkeypatch.setattr(repair, "_run_step", _fake_run_step)

    report = repair.repair_preflight_surfaces(project_root)

    assert report["status"] == "ok"
    assert report["selected_steps"] == list(repair.DEFAULT_REPAIR_STEPS)
    assert [item[0] for item in calls] == list(repair.DEFAULT_REPAIR_STEPS)
    assert report["step_count"] == 4


def test_repair_preflight_surfaces_stops_on_first_failure(monkeypatch, tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)
    calls: list[str] = []

    def _fake_run_step(_: Path, *, step_name: str, command: list[str]) -> dict[str, object]:
        calls.append(step_name)
        exit_code = 1 if step_name == "refresh_tracked_live_state" else 0
        return {
            "step": step_name,
            "command": command,
            "exit_code": exit_code,
            "stdout": "",
            "stderr": "boom" if exit_code else "",
        }

    monkeypatch.setattr(repair, "_run_step", _fake_run_step)

    report = repair.repair_preflight_surfaces(project_root)

    assert report["status"] == "error"
    assert calls == [
        "normalize_promoted_reports",
        "materialize_model_sidecars",
        "refresh_tracked_live_state",
    ]
    assert report["step_count"] == 3


def test_repair_preflight_surfaces_can_skip_audit_and_limit_steps(
    monkeypatch,
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)
    calls: list[str] = []

    def _fake_run_step(_: Path, *, step_name: str, command: list[str]) -> dict[str, object]:
        calls.append(step_name)
        return {
            "step": step_name,
            "command": command,
            "exit_code": 0,
            "stdout": "",
            "stderr": "",
        }

    monkeypatch.setattr(repair, "_run_step", _fake_run_step)

    report = repair.repair_preflight_surfaces(
        project_root,
        run_audit=False,
        selected_steps=("refresh_tracked_live_state", "audit_preflight"),
    )

    assert report["status"] == "ok"
    assert calls == ["refresh_tracked_live_state"]
    assert report["selected_steps"] == ["refresh_tracked_live_state"]
