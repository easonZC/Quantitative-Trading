from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd

OFFLINE_DATASET_OBSERVATION_KEYS: tuple[str, ...] = (
    "x_adj",
    "tradeable_mask",
    "macro",
    "w_prev",
    "delta_exec",
)


class OfflineRLDataset(TypedDict):
    observations: dict[str, np.ndarray]
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: dict[str, np.ndarray]
    dones: np.ndarray
    infos: list[dict[str, Any]]


def _sanitize_info(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize_info(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_info(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_sanitize_info(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _to_float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _coerce_observation(observation: Mapping[str, Any], *, field: str) -> dict[str, np.ndarray]:
    missing = sorted(set(OFFLINE_DATASET_OBSERVATION_KEYS).difference(observation))
    if missing:
        raise ValueError(f"{field} is missing keys: {missing}")
    return {
        key: _to_float_array(observation[key])
        for key in OFFLINE_DATASET_OBSERVATION_KEYS
    }


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def _ensure_parquet_engine() -> None:
    if "pyarrow" in sys.modules or "fastparquet" in sys.modules:
        return
    root = Path(__file__).resolve().parents[2]
    site_packages = root / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if site_packages.exists():
        site_packages_str = str(site_packages)
        if site_packages_str not in sys.path:
            sys.path.insert(0, site_packages_str)


def _normalize_dataset(dataset: Mapping[str, Any]) -> OfflineRLDataset:
    observations = _coerce_observation(dict(dataset["observations"]), field="observations")
    next_observations = _coerce_observation(dict(dataset["next_observations"]), field="next_observations")
    actions = _to_float_array(dataset["actions"])
    rewards = _to_float_array(dataset["rewards"]).reshape(-1)
    dones = _to_float_array(dataset["dones"]).reshape(-1)
    infos_raw = dataset.get("infos", [])
    if isinstance(infos_raw, np.ndarray):
        infos_iterable: list[Any] = infos_raw.tolist()
    else:
        infos_iterable = list(infos_raw)
    infos: list[dict[str, Any]] = [
        _sanitize_info(item) if isinstance(item, Mapping) else {"raw": _sanitize_info(item)}
        for item in infos_iterable
    ]

    num_samples = int(actions.shape[0])
    if num_samples <= 0:
        raise ValueError("Offline dataset must contain at least one sample.")
    if rewards.shape[0] != num_samples or dones.shape[0] != num_samples:
        raise ValueError("actions/rewards/dones sample sizes are inconsistent.")
    for key in OFFLINE_DATASET_OBSERVATION_KEYS:
        if observations[key].shape[0] != num_samples:
            raise ValueError(f"observations[{key}] sample size mismatch.")
        if next_observations[key].shape[0] != num_samples:
            raise ValueError(f"next_observations[{key}] sample size mismatch.")

    if len(infos) < num_samples:
        infos.extend({} for _ in range(num_samples - len(infos)))
    elif len(infos) > num_samples:
        infos = infos[:num_samples]

    return {
        "observations": observations,
        "actions": actions.astype(np.float32),
        "rewards": rewards.astype(np.float32),
        "next_observations": next_observations,
        "dones": dones.astype(np.float32),
        "infos": infos,
    }


def transitions_to_offline_dataset(
    transitions: Sequence[
        tuple[
            Mapping[str, Any],
            Any,
            float,
            Mapping[str, Any],
            bool,
            Mapping[str, Any] | None,
        ]
    ],
) -> OfflineRLDataset:
    if not transitions:
        raise ValueError("Cannot build offline dataset from empty transitions.")

    obs_buffer: dict[str, list[np.ndarray]] = {key: [] for key in OFFLINE_DATASET_OBSERVATION_KEYS}
    next_obs_buffer: dict[str, list[np.ndarray]] = {key: [] for key in OFFLINE_DATASET_OBSERVATION_KEYS}
    action_buffer: list[np.ndarray] = []
    reward_buffer: list[float] = []
    done_buffer: list[float] = []
    info_buffer: list[dict[str, Any]] = []

    action_shape: tuple[int, ...] | None = None
    for transition in transitions:
        obs_raw, action_raw, reward_raw, next_obs_raw, done_raw, info_raw = transition
        obs = _coerce_observation(obs_raw, field="transition.observation")
        next_obs = _coerce_observation(next_obs_raw, field="transition.next_observation")
        action = _to_float_array(action_raw).reshape(-1)
        if action_shape is None:
            action_shape = tuple(action.shape)
        elif tuple(action.shape) != action_shape:
            raise ValueError("All transition actions must share the same shape.")

        for key in OFFLINE_DATASET_OBSERVATION_KEYS:
            obs_buffer[key].append(obs[key])
            next_obs_buffer[key].append(next_obs[key])
        action_buffer.append(action)
        reward_buffer.append(float(reward_raw))
        done_buffer.append(float(bool(done_raw)))
        info_buffer.append(
            _sanitize_info(info_raw) if isinstance(info_raw, Mapping) else {},
        )

    dataset: dict[str, Any] = {
        "observations": {
            key: np.stack(values, axis=0).astype(np.float32)
            for key, values in obs_buffer.items()
        },
        "actions": np.stack(action_buffer, axis=0).astype(np.float32),
        "rewards": np.asarray(reward_buffer, dtype=np.float32),
        "next_observations": {
            key: np.stack(values, axis=0).astype(np.float32)
            for key, values in next_obs_buffer.items()
        },
        "dones": np.asarray(done_buffer, dtype=np.float32),
        "infos": info_buffer,
    }
    return _normalize_dataset(dataset)


def _write_npz_dataset(dataset: OfflineRLDataset, path: Path) -> None:
    payload: dict[str, np.ndarray] = {
        "actions": dataset["actions"],
        "rewards": dataset["rewards"],
        "dones": dataset["dones"],
        "infos_json": np.asarray([_json_dumps(info) for info in dataset["infos"]], dtype=np.str_),
    }
    for key, value in dataset["observations"].items():
        payload[f"obs__{key}"] = np.asarray(value, dtype=np.float32)
    for key, value in dataset["next_observations"].items():
        payload[f"next_obs__{key}"] = np.asarray(value, dtype=np.float32)
    np.savez_compressed(path, **payload)


def _read_npz_dataset(path: Path) -> OfflineRLDataset:
    with np.load(path, allow_pickle=False) as archive:
        observations = {
            key.removeprefix("obs__"): archive[key].astype(np.float32)
            for key in archive.files
            if key.startswith("obs__")
        }
        next_observations = {
            key.removeprefix("next_obs__"): archive[key].astype(np.float32)
            for key in archive.files
            if key.startswith("next_obs__")
        }
        infos_payload = archive["infos_json"].astype(str).tolist() if "infos_json" in archive.files else []
        infos = [json.loads(item) for item in infos_payload]
        dataset = {
            "observations": observations,
            "actions": archive["actions"].astype(np.float32),
            "rewards": archive["rewards"].astype(np.float32),
            "next_observations": next_observations,
            "dones": archive["dones"].astype(np.float32),
            "infos": infos,
        }
    return _normalize_dataset(dataset)


def _write_parquet_dataset(dataset: OfflineRLDataset, path: Path) -> None:
    _ensure_parquet_engine()
    num_samples = int(dataset["actions"].shape[0])
    rows: list[dict[str, Any]] = []
    for index in range(num_samples):
        row: dict[str, Any] = {
            "reward": float(dataset["rewards"][index]),
            "done": float(dataset["dones"][index]),
            "action_json": _json_dumps(np.asarray(dataset["actions"][index], dtype=np.float32).tolist()),
            "info_json": _json_dumps(dataset["infos"][index]),
        }
        for key in OFFLINE_DATASET_OBSERVATION_KEYS:
            row[f"obs__{key}_json"] = _json_dumps(
                np.asarray(dataset["observations"][key][index], dtype=np.float32).tolist(),
            )
            row[f"next_obs__{key}_json"] = _json_dumps(
                np.asarray(dataset["next_observations"][key][index], dtype=np.float32).tolist(),
            )
        rows.append(row)

    frame = pd.DataFrame(rows)
    try:
        frame.to_parquet(path, index=False)
    except Exception:
        frame.to_csv(path, index=False)


def _read_parquet_dataset(path: Path) -> OfflineRLDataset:
    _ensure_parquet_engine()
    try:
        frame = pd.read_parquet(path)
    except Exception:
        frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Offline dataset parquet is empty: {path}")

    obs_buffer: dict[str, list[np.ndarray]] = {key: [] for key in OFFLINE_DATASET_OBSERVATION_KEYS}
    next_obs_buffer: dict[str, list[np.ndarray]] = {key: [] for key in OFFLINE_DATASET_OBSERVATION_KEYS}
    action_buffer: list[np.ndarray] = []
    reward_buffer: list[float] = []
    done_buffer: list[float] = []
    info_buffer: list[dict[str, Any]] = []

    records = frame.to_dict(orient="records")
    for row in records:
        action_buffer.append(_to_float_array(json.loads(str(row["action_json"]))).reshape(-1))
        reward_buffer.append(float(row["reward"]))
        done_buffer.append(float(row["done"]))
        info_payload = json.loads(str(row.get("info_json", "{}")))
        info_buffer.append(_sanitize_info(info_payload) if isinstance(info_payload, Mapping) else {})
        for key in OFFLINE_DATASET_OBSERVATION_KEYS:
            obs_buffer[key].append(_to_float_array(json.loads(str(row[f"obs__{key}_json"]))))
            next_obs_buffer[key].append(_to_float_array(json.loads(str(row[f"next_obs__{key}_json"]))))

    dataset = {
        "observations": {
            key: np.stack(values, axis=0).astype(np.float32)
            for key, values in obs_buffer.items()
        },
        "actions": np.stack(action_buffer, axis=0).astype(np.float32),
        "rewards": np.asarray(reward_buffer, dtype=np.float32),
        "next_observations": {
            key: np.stack(values, axis=0).astype(np.float32)
            for key, values in next_obs_buffer.items()
        },
        "dones": np.asarray(done_buffer, dtype=np.float32),
        "infos": info_buffer,
    }
    return _normalize_dataset(dataset)


def write_offline_dataset(dataset: Mapping[str, Any], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = _normalize_dataset(dataset)
    suffix = output_path.suffix.lower()
    if suffix == ".npz":
        _write_npz_dataset(normalized, output_path)
        return
    if suffix == ".parquet":
        _write_parquet_dataset(normalized, output_path)
        return
    raise ValueError(f"Unsupported offline dataset format: {output_path}")


def read_offline_dataset(path: str | Path) -> OfflineRLDataset:
    dataset_path = Path(path)
    suffix = dataset_path.suffix.lower()
    if suffix == ".npz":
        return _read_npz_dataset(dataset_path)
    if suffix == ".parquet":
        return _read_parquet_dataset(dataset_path)
    raise ValueError(f"Unsupported offline dataset format: {dataset_path}")
