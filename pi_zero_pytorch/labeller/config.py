from __future__ import annotations

from pathlib import Path
from typing import Any

from pi_zero_pytorch.recap.schema import DEFAULT_RECAP_CONFIG_PATH, RecapProjectConfig

def load_project_config(workspace: Path | None = None, config_path: Path | None = None) -> RecapProjectConfig:
    return RecapProjectConfig.load(workspace = workspace, config_path = config_path)

def load_recap_config(workspace: Path | None = None, config_path: Path | None = None) -> dict[str, Any]:
    return load_project_config(workspace = workspace, config_path = config_path).to_raw_dict()

__all__ = ['DEFAULT_RECAP_CONFIG_PATH', 'load_project_config', 'load_recap_config']
