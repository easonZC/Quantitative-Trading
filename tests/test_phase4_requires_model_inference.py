from __future__ import annotations

from pathlib import Path

import pytest

from src.train import _load_phase4_track_policy


class _DummyPolicy:
    def predict(self, observation, deterministic: bool = True):
        _ = observation, deterministic
        return [0.0], None


def test_phase4_track_policy_loader_uses_best_model_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "model_final.pth"
    checkpoint_path.write_bytes(b"stub")

    called: dict[str, object] = {}

    def fake_load_policy(algorithm: str, checkpoint_path: Path | str | None, meta=None):  # type: ignore[no-untyped-def]
        called["algorithm"] = algorithm
        called["checkpoint_path"] = Path(str(checkpoint_path))
        called["meta"] = meta
        return _DummyPolicy()

    monkeypatch.setattr("src.policies.load_policy", fake_load_policy)

    profile = {
        "model_id": "non_diffusion_r1_Mamba-Attn-EntmaxHard_ppo",
        "variant": "Mamba-Attn-EntmaxHard",
        "algorithm": "ppo",
        "seed": 20260304,
        "best_model_path": str(checkpoint_path),
    }
    policy, resolved_path = _load_phase4_track_policy(profile, env=object())

    assert isinstance(policy, _DummyPolicy)
    assert resolved_path == checkpoint_path
    assert called["algorithm"] == "ppo"
    assert called["checkpoint_path"] == checkpoint_path


def test_phase4_track_policy_loader_requires_best_model_path() -> None:
    profile = {
        "model_id": "missing_path_model",
        "variant": "TCN-DeepSets-EntmaxHard",
        "algorithm": "sac",
        "seed": 20260304,
    }
    with pytest.raises(ValueError, match="best_model_path"):
        _load_phase4_track_policy(profile, env=object())
