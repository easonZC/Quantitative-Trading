from __future__ import annotations

"""Shared Phase 4 paper-trading helper logic."""

import json
from pathlib import Path
from typing import Any


def validate_phase_b_price_table(price_cfg: dict[str, Any]) -> dict[str, str]:
    price_mode_train = str(price_cfg.get("price_mode_train", "adjusted")).strip().lower()
    price_mode_bt = str(price_cfg.get("price_mode_bt", "raw")).strip().lower()
    price_mode_exec = str(price_cfg.get("price_mode_exec", "raw")).strip().lower()
    price_regime = str(price_cfg.get("price_regime", "phase_b")).strip().lower()
    lean_norm_mode = str(
        price_cfg.get("lean_data_normalization_mode", price_mode_exec),
    ).strip().lower()

    if price_mode_bt != "raw":
        raise ValueError(
            "Phase 4.4 requires price_mode_bt=raw; "
            f"got price_mode_bt={price_mode_bt!r}",
        )
    if price_mode_exec != "raw":
        raise ValueError(
            "Phase 4.4 requires price_mode_exec=raw; "
            f"got price_mode_exec={price_mode_exec!r}",
        )

    return {
        "price_regime": price_regime,
        "price_mode_train": price_mode_train,
        "price_mode_bt": price_mode_bt,
        "price_mode_exec": price_mode_exec,
        "lean_data_normalization_mode": lean_norm_mode,
    }


def resolve_phase_b_execution_mode(mode: Any) -> str:
    normalized = str(mode if mode is not None else "PSEUDO_MOC_FRACTIONAL").strip().upper()
    if normalized in {"INTRADAY", "INTRADAY_1545_MOC"}:
        return "INTRADAY"
    if normalized in {"PSEUDO_MOC_FRACTIONAL", "PSEUDO_MOC_LIMIT_FRACTIONAL"}:
        return "PSEUDO_MOC_FRACTIONAL"
    raise ValueError(
        "Phase 4.4 execution_mode must be INTRADAY or PSEUDO_MOC_FRACTIONAL; "
        f"got {mode!r}",
    )


def extract_phase_b_paper_profile(report_payload: dict[str, Any]) -> dict[str, Any]:
    tracks_raw = report_payload.get("tracks", [])
    if not isinstance(tracks_raw, list) or not tracks_raw:
        raise ValueError("Four-track report does not contain tracks.")

    best_track = report_payload.get("best_track")
    best_track_id = None
    if isinstance(best_track, dict):
        best_track_id = best_track.get("track_id")

    if not best_track_id:
        leaderboard = report_payload.get("leaderboard", [])
        if isinstance(leaderboard, list) and leaderboard and isinstance(leaderboard[0], dict):
            best_track_id = leaderboard[0].get("track_id")

    selected_track = None
    if best_track_id:
        for track in tracks_raw:
            if str(track.get("track_id", "")) == str(best_track_id):
                selected_track = track
                break
    if selected_track is None:
        selected_track = tracks_raw[0]

    required = ("model_id", "variant", "algorithm")
    missing = [field for field in required if field not in selected_track]
    if missing:
        raise ValueError(
            "Selected track is missing required profile fields: "
            f"{', '.join(missing)}",
        )

    return {
        "track_id": str(selected_track.get("track_id", "track_01")),
        "model_id": str(selected_track["model_id"]),
        "variant": str(selected_track["variant"]),
        "algorithm": str(selected_track["algorithm"]),
        "seed": int(selected_track.get("seed", 20260303)),
        "logit_scale": float(selected_track.get("logit_scale", 5.0)),
        "cash_scale": float(selected_track.get("cash_scale", 1.0)),
        "profile_topk": (
            None if selected_track.get("profile_topk") is None else int(selected_track["profile_topk"])
        ),
        "best_model_path": (
            None if selected_track.get("best_model_path") in (None, "") else str(selected_track["best_model_path"])
        ),
        "source_checkpoint_path": (
            None
            if selected_track.get("source_checkpoint_path") in (None, "")
            else str(selected_track["source_checkpoint_path"])
        ),
        "track_report_path": (
            None if selected_track.get("track_report_path") in (None, "") else str(selected_track["track_report_path"])
        ),
    }


def _hydrate_phase_b_profile_paths(
    profile: dict[str, Any],
    *,
    report_base_dir: Path,
) -> dict[str, Any]:
    hydrated = dict(profile)
    if hydrated.get("best_model_path") not in (None, ""):
        return hydrated

    track_report_raw = hydrated.get("track_report_path")
    if track_report_raw in (None, ""):
        raise ValueError(
            "Selected Phase-B track is missing best_model_path and track_report_path; "
            "cannot load model checkpoint.",
        )

    track_report_path = Path(str(track_report_raw))
    if not track_report_path.is_absolute():
        track_report_path = report_base_dir / track_report_path
    if not track_report_path.exists():
        raise FileNotFoundError(f"Phase-B track report does not exist: {track_report_path}")

    with track_report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}
    track_profile = track_payload.get("profile", {})
    if not isinstance(track_profile, dict):
        track_profile = {}

    for field in ("best_model_path", "source_checkpoint_path"):
        if hydrated.get(field) in (None, "") and track_profile.get(field) not in (None, ""):
            hydrated[field] = str(track_profile[field])

    return hydrated
