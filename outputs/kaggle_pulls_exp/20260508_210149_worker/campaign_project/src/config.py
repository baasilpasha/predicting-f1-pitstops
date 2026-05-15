from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def _simple_yaml(text: str) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required for campaign_config.yaml") from exc


def load_config(path: str | Path = "campaign_config.yaml") -> Dict[str, Any]:
    path = Path(path)
    cfg = _simple_yaml(path.read_text(encoding="utf-8"))
    cfg["_config_path"] = str(path)
    return cfg


def write_json(path: str | Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def get_project_value(cfg: Dict[str, Any], key: str, default: Any = None) -> Any:
    return cfg.get("project", {}).get(key, default)


def output_root(cfg: Dict[str, Any]) -> Path:
    return Path(cfg.get("paths", {}).get("outputs_dir", "outputs"))
