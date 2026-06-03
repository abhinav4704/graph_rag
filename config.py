"""
config.py
=========
Single source of truth for loading and saving settings.json.
"""
from __future__ import annotations

import json
from pathlib import Path

_SETTINGS_PATH = Path(__file__).parent / "settings.json"


def load_settings() -> dict:
    """Load settings.json from the project root."""
    if not _SETTINGS_PATH.exists():
        raise FileNotFoundError(
            f"settings.json not found at {_SETTINGS_PATH}. "
            "Create one based on the template in the repo."
        )
    with open(_SETTINGS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_settings(settings: dict) -> None:
    """Persist a settings dict back to settings.json."""
    with open(_SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)
