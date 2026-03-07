from __future__ import annotations

import re
from pathlib import Path

import yaml

from src.train import PROJECT_ROOT, get_runtime_registry_ids


def _load_model_zoo_registry_ids(path: Path) -> dict[str, set[str]]:
    text = path.read_text(encoding="utf-8")
    yaml_blocks = re.findall(r"```yaml\s*\n(.*?)\n```", text, flags=re.DOTALL)
    for block in yaml_blocks:
        parsed = yaml.safe_load(block)
        if not isinstance(parsed, dict) or "registry_ids" not in parsed:
            continue
        registry_ids = parsed.get("registry_ids")
        if not isinstance(registry_ids, dict):
            raise AssertionError("MODEL_ZOO registry_ids must be a mapping.")
        normalized: dict[str, set[str]] = {}
        for category, keys in registry_ids.items():
            if not isinstance(keys, list):
                raise AssertionError(f"MODEL_ZOO registry_ids.{category} must be a list.")
            normalized[str(category)] = {
                str(key).strip()
                for key in keys
                if str(key).strip()
            }
        return normalized
    raise AssertionError("docs/MODEL_ZOO.md must define a `registry_ids` yaml block.")


def test_runtime_registry_keys_are_documented_in_model_zoo() -> None:
    documented = _load_model_zoo_registry_ids(PROJECT_ROOT / "docs" / "MODEL_ZOO.md")
    runtime = get_runtime_registry_ids()

    missing_categories = sorted(set(runtime) - set(documented))
    assert not missing_categories, (
        "MODEL_ZOO is missing registry categories: "
        + ", ".join(missing_categories)
    )

    for category, runtime_keys in runtime.items():
        missing_keys = sorted(runtime_keys - documented[category])
        assert not missing_keys, (
            f"Runtime registry keys missing in MODEL_ZOO for {category}: "
            + ", ".join(missing_keys)
        )
