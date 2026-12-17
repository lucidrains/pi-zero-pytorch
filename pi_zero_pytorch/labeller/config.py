import json
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_RECAP_CONFIG_PATH = Path(__file__).resolve().parent.parent / "recap_config.json"


def load_recap_config(workspace: Optional[Path] = None, config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load RECAP configuration with precedence: explicit path -> workspace config -> package default."""
    candidates = []
    if config_path is not None:
        candidates.append(Path(config_path))
    if workspace is not None:
        candidates.append(Path(workspace) / "recap_config.json")
    candidates.append(DEFAULT_RECAP_CONFIG_PATH)

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            with open(candidate, encoding="utf-8") as f:
                return json.load(f)
    return {}
