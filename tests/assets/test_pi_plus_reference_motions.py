"""Schema checks for the local Mini Pi Plus reference motions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from unilab.assets import ASSETS_ROOT_PATH
from unilab.tasks.motion_tracking.common.motion_loader import MotionLoader

_MOTION_ROOT = ASSETS_ROOT_PATH / "motions" / "pi_plus"
_MANIFEST = _MOTION_ROOT / "manifest.json"


def _manifest() -> dict:
    if not _MANIFEST.is_file():
        pytest.skip("Mini Pi Plus reference motions are not staged locally")
    return json.loads(_MANIFEST.read_text(encoding="utf-8"))


def test_pi_plus_reference_manifest_declares_clips_and_joints() -> None:
    manifest = _manifest()
    assert manifest["robot"] == "pi_plus"
    assert len(manifest["joint_names"]) == 22
    assert manifest["csv_layout"]["columns"] == 29
    clips = manifest["clips"]
    assert clips
    names = [str(clip["name"]) for clip in clips]
    assert len(names) == len(set(names))
    assert {"walk", "stand"} <= set(names)


def test_pi_plus_reference_npz_and_csv_shapes() -> None:
    manifest = _manifest()
    joint_names = manifest["joint_names"]
    output_fps = int(manifest["npz_layout"]["fps"])
    for clip in manifest["clips"]:
        name = clip["name"]
        npz_path = _MOTION_ROOT / clip["npz"]
        csv_path = _MOTION_ROOT / clip["csv"]
        assert npz_path.is_file(), name
        assert csv_path.is_file(), name

        csv = np.loadtxt(csv_path, delimiter=",")
        assert csv.ndim == 2 and csv.shape[1] == 29, name
        assert csv.shape[0] == clip["source_frames"], name
        assert np.isfinite(csv).all(), name
        np.testing.assert_allclose(np.linalg.norm(csv[:, 3:7], axis=1), 1.0, atol=1e-4)

        loader = MotionLoader(str(npz_path))
        assert loader.fps == output_fps, name
        assert loader.num_joints == len(joint_names), name
        assert loader.num_bodies == 26, name  # world + 25 robot bodies
        assert loader.num_frames == clip["output_frames"], name
        for array in (
            loader.joint_pos,
            loader.joint_vel,
            loader.body_pos_w,
            loader.body_quat_w,
            loader.body_lin_vel_w,
            loader.body_ang_vel_w,
        ):
            assert np.isfinite(array).all(), name
        # MuJoCo world-inclusive body ids: body 0 is the implicit world.
        assert np.abs(loader.body_pos_w[:, 0]).max() == 0.0, name
        world_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (loader.num_frames, 1))
        np.testing.assert_array_equal(loader.body_quat_w[:, 0], world_quat)
