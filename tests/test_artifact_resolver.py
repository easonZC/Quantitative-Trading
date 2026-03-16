from __future__ import annotations

import json
from pathlib import Path

from src.artifact_resolver import resolve_phase3_active_baseline_report_path


def test_resolve_phase3_active_baseline_report_path_from_pointer_json(tmp_path: Path) -> None:
    canonical_state = tmp_path / "runtime" / "state" / "phase3" / "baseline_report_active.json"
    canonical_state.parent.mkdir(parents=True, exist_ok=True)
    canonical_state.write_text("{}", encoding="utf-8")

    pointer_path = tmp_path / "runtime" / "state" / "phase3" / "baseline_report_active.pointer.json"
    pointer_path.write_text(
        json.dumps(
            {
                "pointer_kind": "runtime_state",
                "canonical_state_path": "runtime/state/phase3/baseline_report_active.json",
                "legacy_compatibility_path": "conf/exec/baseline_report_phase3_active.json",
            },
        ),
        encoding="utf-8",
    )

    resolved = resolve_phase3_active_baseline_report_path(
        tmp_path,
        "runtime/state/phase3/baseline_report_active.pointer.json",
    )

    assert resolved == canonical_state


def test_resolve_phase3_active_baseline_report_path_prefers_canonical_state_from_default_pointer(
    tmp_path: Path,
) -> None:
    canonical_state = tmp_path / "runtime" / "state" / "phase3" / "baseline_report_active.json"
    canonical_state.parent.mkdir(parents=True, exist_ok=True)
    canonical_state.write_text("{}", encoding="utf-8")

    pointer_path = tmp_path / "runtime" / "state" / "phase3" / "baseline_report_active.pointer.json"
    pointer_path.write_text(
        json.dumps(
            {
                "pointer_kind": "runtime_state",
                "canonical_state_path": "runtime/state/phase3/baseline_report_active.json",
                "future_canonical_state_path": "runtime/state/phase3/baseline_report_active.json",
                "legacy_compatibility_path": "conf/exec/baseline_report_phase3_active.json",
            },
        ),
        encoding="utf-8",
    )

    legacy_state = tmp_path / "conf" / "exec" / "baseline_report_phase3_active.json"
    legacy_state.parent.mkdir(parents=True, exist_ok=True)
    legacy_state.write_text('{"legacy": true}', encoding="utf-8")

    resolved = resolve_phase3_active_baseline_report_path(tmp_path, None)

    assert resolved == canonical_state
