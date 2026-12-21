"""Locate the pi_plus MJCF and scene shipped with UniLab."""

from __future__ import annotations

from pathlib import Path

from unilab.assets import ASSETS_ROOT_PATH

PACKAGE_ROOT = Path(__file__).resolve().parent
PI_PLUS_DIR = Path(ASSETS_ROOT_PATH) / "robots" / "pi_plus"
DEFAULT_SCENE = PI_PLUS_DIR / "scene_flat.xml"
DEFAULT_MODEL = PI_PLUS_DIR / "pi_plus.xml"

_SCENE_SUFFIX = "robots/pi_plus/scene_flat.xml"
_MODEL_SUFFIX = "robots/pi_plus/pi_plus.xml"


def _resolve(value: str, packaged: Path, suffix: str) -> str:
    normalized = value.replace("\\", "/")
    if normalized == str(packaged) or normalized.endswith(suffix):
        return str(packaged)
    return value


def resolve_scene_path(value: str) -> str:
    """Resolve the default pi_plus scene from a checkout to its asset path."""
    return _resolve(value, DEFAULT_SCENE, _SCENE_SUFFIX)


def resolve_mjcf_path(value: str) -> str:
    """Resolve the default pi_plus robot MJCF to its asset path."""
    return _resolve(value, DEFAULT_MODEL, _MODEL_SUFFIX)


__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_SCENE",
    "PI_PLUS_DIR",
    "resolve_mjcf_path",
    "resolve_scene_path",
]
