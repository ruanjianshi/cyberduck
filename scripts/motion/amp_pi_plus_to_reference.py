#!/usr/bin/env python3
"""Convert HighTorque Mini-Pi-Plus_AMP reference motions into UniLab assets.

The AMP project stores reference motions as JSON files where each frame has 65
values::

    0:3    root position (world, m)
    3:7    root quaternion (x, y, z, w)
    7:10   root linear velocity (world, m/s)
    10:13  root angular velocity (world, rad/s)
    13:33  joint positions (20 joints, pi_plus actuator order)
    33:53  joint velocities (20 joints)
    53:65  left hand / right hand / left foot / right foot positions in root frame

This script writes two derived formats:

* ``csv/<clip>.csv`` — 30 Hz, 27 numeric columns: root position (3), root
  quaternion xyzw (4), joint positions (20). This is the layout SuperMimic's
  ``MotionLib`` consumes (root + joints; the pi_plus task supplies 27 columns
  instead of G1's 36), and the input format of UniLab's CSV converter.
* ``npz/<clip>.npz`` — 50 Hz UniLab motion-tracking ``MotionLoader`` format:
  ``fps``, ``joint_pos``, ``joint_vel``, ``body_pos_w``, ``body_quat_w``,
  ``body_lin_vel_w``, ``body_ang_vel_w`` with MuJoCo world-inclusive body ids
  (body 0 is the implicit world).

Run from the repository root with an environment that has MuJoCo installed::

    uv run --extra mujoco scripts/motion/amp_pi_plus_to_reference.py \\
        --amp-root ../hightorque_workspace/Mini-Pi-Plus_AMP

The 65-column ``motion_visualization/*_play.txt`` files are the source of
truth because ``motion_amp_expert`` files only keep the rootless 52-column AMP
state (joint pos/vel + end-effector positions).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from unisim.backend.mujoco.motion_export import compute_tracking_fk

from unilab.tasks.motion_tracking.common.motion_loader import interpolate_motion
from unilab.utils.math import np_quat_ensure_continuity

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_FILE = (
    REPO_ROOT / "src" / "unilab" / "assets" / "robots" / "pi_plus" / "scene_flat.xml"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "src" / "unilab" / "assets" / "motions" / "pi_plus"

PI_PLUS_JOINT_NAMES = (
    "l_hip_pitch_joint",
    "l_hip_roll_joint",
    "l_thigh_joint",
    "l_calf_joint",
    "l_ankle_pitch_joint",
    "l_ankle_roll_joint",
    "l_shoulder_pitch_joint",
    "l_shoulder_roll_joint",
    "l_upper_arm_joint",
    "l_elbow_joint",
    "r_hip_pitch_joint",
    "r_hip_roll_joint",
    "r_thigh_joint",
    "r_calf_joint",
    "r_ankle_pitch_joint",
    "r_ankle_roll_joint",
    "r_shoulder_pitch_joint",
    "r_shoulder_roll_joint",
    "r_upper_arm_joint",
    "r_elbow_joint",
    "head_yaw_joint",
    "head_pitch_joint",
)

# (clip name, dataset directory, play file relative to that directory)
_AMP_CLIPS: tuple[tuple[str, str, str], ...] = (
    # datasets_scale: English long demonstrations (identical to datasets/ and
    # datasets_scale1/; datasets_scale is the canonical copy with stand.txt).
    *(
        (name, "datasets_scale", f"motion_visualization/{name}_play.txt")
        for name in (
            "walk",
            "walk_back",
            "walk_left",
            "walk_right",
            "run",
            "run_left",
            "run_right",
            "turn_left",
            "turn_right",
            "left_move",
            "right_move",
        )
    ),
    # datasets_0_100: Chinese 3.3 s loops; datasets_0_100onlywalk (the active
    # training set in pi_plus_amp_sym_cfg.py) is an identical 8-clip subset.
    *(
        (f"zh_{name}", "datasets_0_100", f"motion_visualization/{name}_play.txt")
        for name in (
            "zouxiangqian",
            "zouxianghou",
            "zouzuozhuan",
            "zouyouzhuan",
            "yuandizuozhuan",
            "yuandiyouzhuan",
            "zuoyi",
            "youyi",
            "paobu",
            "paozuozhuan",
            "paoyouzhuan",
        )
    ),
    # datasets_new: revised 10-clip Chinese set (identical play data in
    # datasets_new_scale).
    *(
        (f"zh_new_{name}", "datasets_new", f"motion_visualization/{name}_play.txt")
        for name in (
            "zouxiangqian",
            "zouxianghou",
            "zouzuozhuan",
            "zouyouzhuan",
            "yuandizuozhuan",
            "yuandiyouzhuan",
            "zuoyi",
            "youyi",
            "paozuozhuan",
            "paoyouzhuan",
        )
    ),
    (
        "runfast_60s",
        "datasets_runfast",
        "motion_amp_visualization/pi_plus_run_fast_shanghai60s_play.txt",
    ),
    ("test_walk", "datasets_test", "motion_visualization/pi_plus_walk_play.txt"),
)

_STAND_EXPERT = "datasets_scale/motion_amp_expert/stand.txt"
_SOURCE_FPS = 30.0
_AMP_FRAME_DURATION = 0.033333
_SOURCE_ROOT_COLUMNS = 7
_SOURCE_JOINT_START = 13
_SOURCE_JOINT_COUNT = 20
# AMP motions carry no head joints; the two head columns are appended as 0.
_OUTPUT_JOINT_COUNT = len(PI_PLUS_JOINT_NAMES)
_CSV_COLUMNS = _SOURCE_ROOT_COLUMNS + _OUTPUT_JOINT_COUNT


@dataclass(frozen=True)
class ClipSpec:
    name: str
    dataset: str
    play_file: str

    @property
    def source_key(self) -> str:
        return f"{self.dataset}/{self.play_file}"


def _load_play_frames(path: Path) -> tuple[np.ndarray, float]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    frames = np.asarray(payload["Frames"], dtype=np.float64)
    frame_duration = float(payload.get("FrameDuration", _AMP_FRAME_DURATION))
    if frames.ndim != 2 or frames.shape[1] != 65:
        raise ValueError(f"{path}: expected (N, 65) Frames, got {frames.shape}")
    if not np.isfinite(frames).all():
        raise ValueError(f"{path}: Frames contain NaN/Inf")
    return frames, frame_duration


def _extract_csv_array(frames: np.ndarray) -> np.ndarray:
    joints = frames[:, _SOURCE_JOINT_START : _SOURCE_JOINT_START + _SOURCE_JOINT_COUNT]
    head = np.zeros((frames.shape[0], _OUTPUT_JOINT_COUNT - _SOURCE_JOINT_COUNT))
    out = np.column_stack((frames[:, :_SOURCE_ROOT_COLUMNS], joints, head))
    if out.shape[1] != _CSV_COLUMNS:
        raise AssertionError(f"unexpected CSV width {out.shape[1]}")
    return out.astype(np.float64)


def _quat_rotate_inverse_wxyz(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate world-frame vectors by the inverse of wxyz quaternions, row-wise."""
    q = np.asarray(quat, dtype=np.float64)
    v = np.asarray(vector, dtype=np.float64)
    w = q[:, :1]
    u = q[:, 1:]
    # q_conj = (w, -u): v' = v + 2 w (u' x v) + 2 u' x (u' x v), u' = -u
    cross_uv = np.cross(-u, v)
    return v + 2.0 * w * cross_uv + 2.0 * np.cross(-u, cross_uv)


def _convert_clip(
    *,
    name: str,
    csv_array_30fps: np.ndarray,
    model_file: Path,
    output_fps: int,
    source_fps: float,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Write-nothing helper: CSV array -> UniLab NPZ arrays + clip statistics."""
    base_poss = csv_array_30fps[:, :3].astype(np.float32)
    # CSV stores xyzw; UniLab motion math uses wxyz with continuous signs.
    base_rots_wxyz = np_quat_ensure_continuity(
        csv_array_30fps[:, 3:7][:, [3, 0, 1, 2]].astype(np.float64)
    )
    dof_poss = csv_array_30fps[:, 7:].astype(np.float32)

    motion = interpolate_motion(
        base_poss,
        base_rots_wxyz,
        dof_poss,
        input_fps=round(source_fps),
        output_fps=output_fps,
    )
    # MuJoCo free-joint qvel[3:6] is in the body-local frame. ``interpolate_motion``
    # returns world-frame angular velocity, so rotate it into the root frame
    # before handing it to ``compute_tracking_fk``; the exported body_ang_vel_w
    # then equals the requested world-frame angular velocity.
    root_ang_vel_local = _quat_rotate_inverse_wxyz(motion.base_rots, motion.base_ang_vels).astype(
        np.float32
    )
    arrays = compute_tracking_fk(
        str(model_file),
        joint_names=PI_PLUS_JOINT_NAMES,
        base_poss=motion.base_poss,
        base_rots=motion.base_rots,
        base_lin_vels=motion.base_lin_vels,
        base_ang_vels=root_ang_vel_local,
        dof_poss=motion.dof_poss,
        dof_vels=motion.dof_vels,
    )
    npz = {
        "fps": np.array([output_fps], dtype=np.int32),
        **{key: value.astype(np.float32) for key, value in arrays.items()},
    }

    root_pos = npz["body_pos_w"][:, 1]
    root_quat = npz["body_quat_w"][:, 1]
    yaw = _yaw_from_wxyz(root_quat)
    stats = {
        "source_frames": int(csv_array_30fps.shape[0]),
        "source_fps": float(source_fps),
        "output_frames": int(npz["joint_pos"].shape[0]),
        "output_fps": float(output_fps),
        "duration_s": float((csv_array_30fps.shape[0] - 1) / source_fps),
        "root_displacement_m": float(np.linalg.norm(root_pos[-1, :2] - root_pos[0, :2])),
        "root_yaw_change_deg": float(np.rad2deg(np.unwrap(yaw)[-1] - yaw[0])),
        "root_z_min_m": float(root_pos[:, 2].min()),
        "root_z_max_m": float(root_pos[:, 2].max()),
        "joint_vel_abs_max": float(np.abs(npz["joint_vel"]).max()),
    }
    return npz, stats


def _yaw_from_wxyz(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat.T
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _make_stand_csv(amp_root: Path, model_file: Path) -> np.ndarray:
    """Build a static stand clip from AMP's stand expert and pi_plus home pose."""
    import mujoco

    expert_path = amp_root / "legged_lab" / "envs" / "pi_plus" / _STAND_EXPERT
    with expert_path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    frames = np.asarray(payload["Frames"], dtype=np.float64)
    if frames.shape[1] != 52:
        raise ValueError(f"{expert_path}: expected 52-column expert frames, got {frames.shape}")
    joint_pos_20 = frames[:, :20]
    # A constant pose in the expert file is a single reference pose.
    if np.abs(joint_pos_20 - joint_pos_20[0]).max() > 1e-6:
        raise ValueError(f"{expert_path}: stand expert is not a constant pose")
    joint_pos = np.column_stack((joint_pos_20, np.zeros((joint_pos_20.shape[0], 2))))

    # Root height that puts the foot soles exactly on the floor.
    model = mujoco.MjModel.from_xml_path(str(model_file))
    data = mujoco.MjData(model)
    data.qpos[:3] = 0.0
    data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    data.qpos[7:] = joint_pos[0]
    mujoco.mj_forward(model, data)
    lowest = np.inf
    for geom_name in ("l_ankle_roll_geom", "r_ankle_roll_geom"):
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        data_id = model.geom_dataid[geom_id]
        start = model.mesh_vertadr[data_id]
        verts = model.mesh_vert[start : start + model.mesh_vertnum[data_id]]
        world = (data.geom_xmat[geom_id].reshape(3, 3) @ verts.T).T + data.geom_xpos[geom_id]
        lowest = min(lowest, float(world[:, 2].min()))
    root_z = -lowest

    num_frames = frames.shape[0]
    root = np.zeros((num_frames, 7), dtype=np.float64)
    root[:, 2] = root_z
    root[:, 3] = 0.0
    root[:, 4] = 0.0
    root[:, 5] = 0.0
    root[:, 6] = 1.0  # xyzw identity
    joints = np.repeat(joint_pos[0][None, :], num_frames, axis=0)
    return np.column_stack((root, joints))


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--amp-root",
        type=Path,
        required=True,
        help="Checkout of HighTorque-Robotics/Mini-Pi-Plus_AMP.",
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        default=DEFAULT_MODEL_FILE,
        help="pi_plus MuJoCo scene used for forward kinematics.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination root (defaults to src/unilab/assets/motions/pi_plus).",
    )
    parser.add_argument("--output-fps", type=int, default=50)
    parser.add_argument(
        "--clips",
        nargs="*",
        default=None,
        help="Optional subset of clip names to convert (default: all).",
    )
    args = parser.parse_args(argv)

    amp_root = args.amp_root.expanduser().resolve()
    env_root = amp_root / "legged_lab" / "envs" / "pi_plus"
    model_file = args.model_file.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    csv_dir = output_dir / "csv"
    npz_dir = output_dir / "npz"
    csv_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)

    all_specs = [ClipSpec(name, ds, play) for name, ds, play in _AMP_CLIPS]
    if args.clips:
        wanted = set(args.clips)
        specs = [spec for spec in all_specs if spec.name in wanted]
        missing = wanted - {spec.name for spec in specs} - {"stand"}
        if missing:
            raise SystemExit(f"unknown clip name(s): {sorted(missing)}")
    else:
        specs = all_specs

    manifest_clips: list[dict[str, object]] = []
    for index, spec in enumerate(specs, start=1):
        source = env_root / spec.dataset / spec.play_file
        frames, frame_duration = _load_play_frames(source)
        source_fps = 1.0 / frame_duration
        if abs(source_fps - _SOURCE_FPS) > 1e-2:
            raise ValueError(f"{source}: unexpected frame duration {frame_duration}")
        # AMP writes 0.033333 for 30 fps; keep manifest durations exact.
        source_fps = _SOURCE_FPS
        csv_array = _extract_csv_array(frames)
        npz, stats = _convert_clip(
            name=spec.name,
            csv_array_30fps=csv_array,
            model_file=model_file,
            output_fps=args.output_fps,
            source_fps=source_fps,
        )
        csv_path = csv_dir / f"{spec.name}.csv"
        npz_path = npz_dir / f"{spec.name}.npz"
        np.savetxt(csv_path, csv_array, delimiter=",", fmt="%.9g")
        np.savez_compressed(npz_path, **npz)
        manifest_clips.append(
            {
                "name": spec.name,
                "source": spec.source_key,
                "csv": f"csv/{spec.name}.csv",
                "npz": f"npz/{spec.name}.npz",
                **stats,
            }
        )
        print(
            f"[{index}/{len(specs)}] {spec.name}: {stats['source_frames']} frames @ "
            f"{source_fps:.0f} Hz -> {stats['output_frames']} frames @ {args.output_fps} Hz "
            f"({stats['duration_s']:.2f} s)"
        )

    if not args.clips or "stand" in args.clips:
        csv_array = _make_stand_csv(amp_root, model_file)
        npz, stats = _convert_clip(
            name="stand",
            csv_array_30fps=csv_array,
            model_file=model_file,
            output_fps=args.output_fps,
            source_fps=_SOURCE_FPS,
        )
        np.savetxt(csv_dir / "stand.csv", csv_array, delimiter=",", fmt="%.9g")
        np.savez_compressed(npz_dir / "stand.npz", **npz)
        manifest_clips.append(
            {
                "name": "stand",
                "source": _STAND_EXPERT,
                "csv": "csv/stand.csv",
                "npz": "npz/stand.npz",
                "synthesized": True,
                **stats,
            }
        )
        print(f"[stand] root z = {csv_array[0, 2]:.6f} m")

    manifest_path = output_dir / "manifest.json"
    previous: dict[str, object] = {}
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Merge into an existing manifest so AMP re-conversion never drops clips
    # added by other libraries (e.g. BeyondMimic lafan1_*/bm_* entries).
    other_clips = [
        item
        for item in previous.get("clips", [])
        if str(item.get("name")) not in {str(entry["name"]) for entry in manifest_clips}
    ]
    manifest_clips = [*manifest_clips, *other_clips]

    manifest = {
        **previous,
        "robot": "pi_plus",
        "description": (
            "Mini Pi Plus reference motions resolved to the 22-joint UniLab pi_plus "
            "model: AMP clips (HighTorque-Robotics/Mini-Pi-Plus_AMP play files) plus "
            "BeyondMimic GMR LAFAN1 and source-NPZ clips (head joints appended as 0)."
        ),
        "source_repo": "https://github.com/HighTorque-Robotics/Mini-Pi-Plus_AMP",
        "source_commit": "6a71f08",
        "source_fps": _SOURCE_FPS,
        "joint_names": list(PI_PLUS_JOINT_NAMES),
        "csv_layout": {
            "columns": _CSV_COLUMNS,
            "fps": _SOURCE_FPS,
            "fields": "root_pos(3) + root_quat_xyzw(4) + joint_pos(22)",
        },
        "npz_layout": {
            "fps": args.output_fps,
            "fields": (
                "fps, joint_pos(N,22), joint_vel(N,22), "
                "body_pos_w/body_quat_w(wxyz)/body_lin_vel_w/body_ang_vel_w(N,26,...) "
                "in MuJoCo world-inclusive body-id order"
            ),
        },
        "clips": manifest_clips,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {manifest_path} ({len(manifest_clips)} clips)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
