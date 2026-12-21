#!/usr/bin/env python3
"""Convert BeyondMimic pi_plus reference motions into the UniLab pi_plus library.

Two BeyondMimic sources are converted:

* GMR LAFAN1 retargeted CSVs (``GMR/RetargetData/lafan1/csv/pi_plus/*.csv``,
  77 clips, 30 fps, 29 columns: root pos xyz + root rot xyzw + 22 joints with
  wrists). They are renamed ``lafan1_<name>``.
* Hand-retargeted / custom motions stored as 50 Hz NPZ
  (``source/motion/hightorque/pi_plus/npz/*.npz``: dance1, goal, kungfu,
  right_big_kick, kick1015). They are renamed ``bm_<name>``.

Both sources target a 22-joint pi_plus URDF (extra wrist joints) while the
UniLab pi_plus model has 20 actuated joints (wrists welded). The converter drops
the wrist columns and reorders joints to the UniLab natural order
(left leg 6, left arm 4, right leg 6, right arm 4).

The GMR CSV export left the root height below the kinematic ground contact
(the base pose is scaled from the human root and the IK base task has no
position weight). Its root z is corrected before conversion:

* ground-contact clips (fallAndGetUp*, ground*, pushAndFall*, pushAndStumble*):
  every frame is lifted so the lowest collision point touches z = 0;
* other clips: a +0.08 m vertical offset restores the standing height, and any
  frame whose lowest collision point is still below the floor is lifted to the
  floor (airborne phases keep their height).

Outputs match the existing AMP-derived files:

* ``csv/<clip>.csv`` — 30 Hz, 29 columns: root pos xyz + root quat xyzw +
  22 joint positions (20 body joints + head_yaw/head_pitch held at 0, the
  BeyondMimic sources carry no head motion; SuperMimic MotionLib input).
* ``npz/<clip>.npz`` — 50 Hz UniLab MotionLoader format: ``fps``,
  ``joint_pos``, ``joint_vel``, ``body_pos_w``, ``body_quat_w`` (wxyz),
  ``body_lin_vel_w``, ``body_ang_vel_w`` in MuJoCo world-inclusive body order
  (0 = world, 1..25 = pi_plus bodies).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MM_ROOT = REPO_ROOT.parent / "RL_projects" / "Mini-Pi-Plus_BeyondMimic"
DEFAULT_MODEL_FILE = REPO_ROOT / "src" / "unilab" / "assets" / "robots" / "pi_plus" / "pi_plus.xml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "src" / "unilab" / "assets" / "motions" / "pi_plus"

# Natural joint order of the UniLab pi_plus MJCF.
OUTPUT_JOINT_ORDER = (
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
BASE_JOINT_ORDER = OUTPUT_JOINT_ORDER[:20]
# Joint order of the BeyondMimic 22-DoF pi_plus CSVs / NPZs.
BEYOND_MIMIC_JOINT_ORDER = (
    "l_hip_pitch_joint",
    "l_hip_roll_joint",
    "l_thigh_joint",
    "l_calf_joint",
    "l_ankle_pitch_joint",
    "l_ankle_roll_joint",
    "r_hip_pitch_joint",
    "r_hip_roll_joint",
    "r_thigh_joint",
    "r_calf_joint",
    "r_ankle_pitch_joint",
    "r_ankle_roll_joint",
    "l_shoulder_pitch_joint",
    "l_shoulder_roll_joint",
    "l_upper_arm_joint",
    "l_elbow_joint",
    "l_wrist_joint",
    "r_shoulder_pitch_joint",
    "r_shoulder_roll_joint",
    "r_upper_arm_joint",
    "r_elbow_joint",
    "r_wrist_joint",
)
# Joint order stored in BeyondMimic's 50 Hz NPZs (Isaac Lab articulation order,
# deduced from the NPZ vs source CSV frame 0 values; includes the two wrists).
BEYOND_MIMIC_NPZ_JOINT_ORDER = (
    "l_hip_pitch_joint",
    "l_shoulder_pitch_joint",
    "r_hip_pitch_joint",
    "r_shoulder_pitch_joint",
    "l_hip_roll_joint",
    "l_shoulder_roll_joint",
    "r_hip_roll_joint",
    "r_shoulder_roll_joint",
    "l_thigh_joint",
    "l_upper_arm_joint",
    "r_thigh_joint",
    "r_upper_arm_joint",
    "l_calf_joint",
    "l_elbow_joint",
    "r_calf_joint",
    "r_elbow_joint",
    "l_ankle_pitch_joint",
    "l_wrist_joint",
    "r_ankle_pitch_joint",
    "r_wrist_joint",
    "l_ankle_roll_joint",
    "r_ankle_roll_joint",
)
_JOINT_MAP = [BEYOND_MIMIC_JOINT_ORDER.index(name) for name in BASE_JOINT_ORDER]
_NPZ_JOINT_MAP = [BEYOND_MIMIC_NPZ_JOINT_ORDER.index(name) for name in BASE_JOINT_ORDER]
COLLISION_GEOM_NAMES = (
    "base_geom_0",
    "base_geom_1",
    "base_geom_2",
    "base_geom_3",
    "base_geom_4",
    "l_hip_pitch_geom",
    "l_hip_roll_geom",
    "l_thigh_geom",
    "l_calf_geom_0",
    "l_calf_geom_1",
    "l_calf_geom_2",
    "l_calf_geom_3",
    "l_ankle_pitch_geom",
    "l_ankle_roll_geom",
    "l_shoulder_pitch_geom",
    "l_shoulder_roll_geom",
    "l_upper_arm_geom",
    "l_elbow_geom",
    "l_wrist_geom",
    "r_hip_pitch_geom",
    "r_hip_roll_geom",
    "r_thigh_geom",
    "r_calf_geom_0",
    "r_calf_geom_1",
    "r_calf_geom_2",
    "r_calf_geom_3",
    "r_ankle_pitch_geom",
    "r_ankle_roll_geom",
    "r_shoulder_pitch_geom",
    "r_shoulder_roll_geom",
    "r_upper_arm_geom",
    "r_elbow_geom",
    "r_wrist_geom",
    "head_yaw_geom",
    "head_pitch_geom",
)
GROUND_LOCKED_PATTERN = re.compile(r"(fallAndGetUp|ground|pushAndFall|pushAndStumble)")
DEFAULT_VERTICAL_OFFSET = 0.08
SOURCE_FPS = 30.0
OUTPUT_FPS = 50
CONTROL_DT = 1.0 / OUTPUT_FPS


# ---------------------------------------------------------------------------
# NumPy rotation helpers (wxyz quaternions, broadcast over leading dims)
# ---------------------------------------------------------------------------


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternions ``(..., 4)`` to rotation matrices ``(..., 3, 3)``."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """Convert rotation matrices ``(..., 3, 3)`` to unit wxyz quaternions."""
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = np.sqrt(np.clip(1 + m00 + m11 + m22, 1e-10, None)) / 2
    qx = np.sqrt(np.clip(1 + m00 - m11 - m22, 1e-10, None)) / 2
    qy = np.sqrt(np.clip(1 - m00 + m11 - m22, 1e-10, None)) / 2
    qz = np.sqrt(np.clip(1 - m00 - m11 + m22, 1e-10, None)) / 2
    candidates = np.stack(
        (
            np.stack(
                (qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)), -1
            ),
            np.stack(
                ((m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)), -1
            ),
            np.stack(
                ((m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)), -1
            ),
            np.stack(
                ((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz), -1
            ),
        ),
        axis=-2,
    )
    indices = np.argmax(np.stack((qw, qx, qy, qz), -1), axis=-1)
    gather = np.broadcast_to(
        indices[..., None, None], candidates.shape[:-2] + (1, candidates.shape[-1])
    )
    q = np.take_along_axis(candidates, gather, axis=-2).squeeze(-2)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., :1] < 0, -q, q)


def quat_slerp(first: np.ndarray, second: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Vectorized spherical interpolation between wxyz quaternions."""
    dot = np.sum(first * second, axis=-1, keepdims=True)
    second = np.where(dot < 0, -second, second)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin = np.sin(theta)
    t = t[..., None]
    w0 = np.where(sin < 1e-6, 1 - t, np.sin((1 - t) * theta) / (sin + 1e-12))
    w1 = np.where(sin < 1e-6, t, np.sin(t * theta) / (sin + 1e-12))
    out = w0 * first + w1 * second
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Rotation vectors ``(..., 3)`` of unit wxyz quaternions."""
    q = np.where(q[..., :1] < 0, -q, q)
    w = np.clip(q[..., :1], -1.0, 1.0)
    v = q[..., 1:]
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(norm, w)
    safe = np.where(norm < 1e-8, 1.0, norm)
    return np.where(norm < 1e-8, 2.0 * v, v / safe * angle)


def so3_log(rotation: np.ndarray) -> np.ndarray:
    """Rotation vectors of rotation matrices ``(..., 3, 3)``."""
    return quat_to_rotvec(mat_to_quat(rotation))


def axis_angle_mat(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotation matrices of a fixed unit axis and per-frame angles (N,)."""
    x, y, z = axis
    cos = np.cos(angle)
    sin = np.sin(angle)
    one = 1.0 - cos
    return np.stack(
        (
            cos + x * x * one,
            x * y * one - z * sin,
            x * z * one + y * sin,
            y * x * one + z * sin,
            cos + y * y * one,
            y * z * one - x * sin,
            z * x * one - y * sin,
            z * y * one + x * sin,
            cos + z * z * one,
        ),
        axis=-1,
    ).reshape(angle.shape + (3, 3))


def _ensure_continuity(quat: np.ndarray) -> np.ndarray:
    out = quat.copy()
    for index in range(1, len(out)):
        if np.dot(out[index], out[index - 1]) < 0.0:
            out[index] = -out[index]
    return out


# ---------------------------------------------------------------------------
# pi_plus forward kinematics (NumPy, vectorized over frames)
# ---------------------------------------------------------------------------


class PiPlusModel:
    """MuJoCo pi_plus model loaded once for FK and collision-surface queries."""

    def __init__(self, model_file: Path):
        self.model = mujoco.MjModel.from_xml_path(str(model_file))
        model = self.model
        if model.body(1).name != "base_link":
            raise ValueError("pi_plus root body must be body id 1")
        self.body_names = [model.body(i).name for i in range(1, model.nbody)]
        self.off_pos = [model.body_pos[i].copy() for i in range(model.nbody)]
        self.off_rot = [quat_to_mat(model.body_quat[i]) for i in range(model.nbody)]
        self.parent = [int(model.body_parentid[i]) for i in range(model.nbody)]
        self.joint_idx = np.full(model.nbody, -1, dtype=np.int64)
        self.joint_axis = np.zeros((model.nbody, 3))
        joint_lookup = {name: index for index, name in enumerate(OUTPUT_JOINT_ORDER)}
        ranges = {
            name: model.jnt_range[i] for i in range(1, model.njnt) for name in [model.joint(i).name]
        }
        self.q_lo = np.array([ranges[name][0] for name in OUTPUT_JOINT_ORDER])
        self.q_hi = np.array([ranges[name][1] for name in OUTPUT_JOINT_ORDER])
        for body_id in range(2, model.nbody):
            if int(model.body_jntnum[body_id]) == 0:
                continue
            if int(model.body_jntnum[body_id]) != 1:
                raise ValueError(f"body {model.body(body_id).name} has multiple joints")
            joint_id = int(model.body_jntadr[body_id])
            joint_name = model.joint(joint_id).name
            if joint_name not in joint_lookup:
                raise ValueError(f"unexpected joint {joint_name}")
            self.joint_idx[body_id] = joint_lookup[joint_name]
            self.joint_axis[body_id] = model.jnt_axis[joint_id]
        # Collision support points in body coordinates.
        directions = np.array(
            [
                [dx, dy, dz]
                for dx in (-1.0, 0.0, 1.0)
                for dy in (-1.0, 0.0, 1.0)
                for dz in (-1.0, 0.0, 1.0)
                if (dx, dy, dz) != (0.0, 0.0, 0.0)
            ],
            dtype=np.float64,
        )
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        per_body: dict[int, list[np.ndarray]] = {}
        for name in COLLISION_GEOM_NAMES:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id < 0:
                raise ValueError(f"collision geom missing from model: {name}")
            body_id = int(model.geom_bodyid[geom_id])
            body_index = body_id - 1
            geom_type = int(model.geom_type[geom_id])
            if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_id = int(model.geom_dataid[geom_id])
                start = int(model.mesh_vertadr[mesh_id])
                verts = model.mesh_vert[start : start + int(model.mesh_vertnum[mesh_id])]
                support = np.unique(np.argmax(verts @ directions.T, axis=0))
                points = verts[support].astype(np.float64)
            elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
                sx, sy, sz = model.geom_size[geom_id]
                points = np.array(
                    [
                        [sx * ix, sy * iy, sz * iz]
                        for ix in (-1.0, 1.0)
                        for iy in (-1.0, 1.0)
                        for iz in (-1.0, 1.0)
                    ],
                    dtype=np.float64,
                )
            else:
                continue
            geom_rot = quat_to_mat(model.geom_quat[geom_id])
            body_points = points @ geom_rot.T + np.asarray(model.geom_pos[geom_id])
            per_body.setdefault(body_index, []).append(body_points)
        self.collision_points = {
            index: np.concatenate(points, axis=0) for index, points in per_body.items()
        }

    def lowest_body_z(
        self, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, joints: np.ndarray
    ) -> np.ndarray:
        """Lowest collision point z of every frame (N,)."""
        pos, rot = self.forward(root_pos, root_quat_wxyz, joints)
        num_frames = pos.shape[0]
        lowest = np.full(num_frames, np.inf)
        for body_index, points in self.collision_points.items():
            world_z = pos[:, body_index, 2:3] + rot[:, body_index, 2, :] @ points.T
            lowest = np.minimum(lowest, world_z.min(axis=1))
        return lowest

    def forward(
        self, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, joints: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return robot body positions (N,23,3) and rotations (N,23,3,3)."""
        num_frames = root_pos.shape[0]
        pos = np.zeros((num_frames, self.model.nbody, 3))
        rot = np.zeros((num_frames, self.model.nbody, 3, 3))
        pos[:, 1] = root_pos
        rot[:, 1] = quat_to_mat(root_quat_wxyz)
        for body_id in range(2, self.model.nbody):
            parent = self.parent[body_id]
            pos[:, body_id] = pos[:, parent] + np.einsum(
                "nij,j->ni", rot[:, parent], self.off_pos[body_id]
            )
            base_rot = np.einsum("nij,jk->nik", rot[:, parent], self.off_rot[body_id])
            joint_index = self.joint_idx[body_id]
            if joint_index < 0:
                rot[:, body_id] = base_rot
            else:
                axis_rot = axis_angle_mat(self.joint_axis[body_id], joints[:, joint_index])
                rot[:, body_id] = np.einsum("nij,njk->nik", base_rot, axis_rot)
        return pos[:, 1:], rot[:, 1:]

    def body_arrays(
        self, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, joints: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """World-inclusive body arrays (24 bodies) for the UniLab NPZ schema."""
        num_frames = root_pos.shape[0]
        pos, rot = self.forward(root_pos, root_quat_wxyz, joints)
        body_pos = np.zeros((num_frames, self.model.nbody, 3))
        body_pos[:, 1:] = pos
        body_rot = np.zeros((num_frames, self.model.nbody, 3, 3))
        body_rot[:, 1:] = rot
        body_rot[:, 0] = np.eye(3)
        body_quat = mat_to_quat(body_rot)
        body_quat[:, 0] = np.array([1.0, 0.0, 0.0, 0.0])
        body_lin_vel = _gradient(body_pos, CONTROL_DT)
        body_ang_vel = np.zeros_like(body_pos)
        if num_frames > 2:
            body_ang_vel[1:-1] = so3_log(body_rot[2:] @ np.swapaxes(body_rot[:-2], -1, -2)) / (
                2 * CONTROL_DT
            )
        if num_frames > 1:
            body_ang_vel[0] = so3_log(body_rot[1] @ np.swapaxes(body_rot[0], -1, -2)) / CONTROL_DT
            body_ang_vel[-1] = (
                so3_log(body_rot[-1] @ np.swapaxes(body_rot[-2], -1, -2)) / CONTROL_DT
            )
        body_ang_vel[:, 0] = 0.0
        body_ang_vel = np.nan_to_num(body_ang_vel)
        return body_pos, body_quat, body_lin_vel, body_ang_vel


def _gradient(values: np.ndarray, dt: float) -> np.ndarray:
    out = np.zeros_like(values)
    if values.shape[0] == 1:
        return out
    out[1:-1] = (values[2:] - values[:-2]) / (2 * dt)
    out[0] = (values[1] - values[0]) / dt
    out[-1] = (values[-1] - values[-2]) / dt
    return out


# ---------------------------------------------------------------------------
# Input loaders and resampling
# ---------------------------------------------------------------------------


def _load_gmr_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = np.array([[float(value) for value in row] for row in reader], dtype=np.float64)
    joint_names = [name if name.endswith("_joint") else f"{name}_joint" for name in header[7:]]
    if tuple(joint_names) != BEYOND_MIMIC_JOINT_ORDER:
        raise ValueError(f"{path}: unexpected joint columns {joint_names}")
    if rows.ndim != 2 or rows.shape[1] != 7 + len(BEYOND_MIMIC_JOINT_ORDER):
        raise ValueError(f"{path}: unexpected CSV shape {rows.shape}")
    root_pos = rows[:, :3]
    quat_xyzw = rows[:, 3:7]
    quat_wxyz = _ensure_continuity(quat_xyzw[:, [3, 0, 1, 2]])
    joints = rows[:, 7:][:, _JOINT_MAP]
    joints = np.column_stack((joints, np.zeros((len(rows), 2))))
    return root_pos, quat_wxyz, joints


def _upright_score(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = quat_wxyz.T
    return float(np.mean(1 - 2 * (x * x + y * y)))


def _load_beyondmimic_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as data:
        fps = int(np.asarray(data["fps"]).reshape(-1)[0])
        if fps != 50:
            raise ValueError(f"{path}: expected 50 Hz NPZ, got {fps}")
        root_pos = data["body_pos_w"][:, 0].astype(np.float64)
        quat = data["body_quat_w"][:, 0].astype(np.float64)
        joints22 = data["joint_pos"].astype(np.float64)
    if joints22.shape[1] != len(BEYOND_MIMIC_NPZ_JOINT_ORDER):
        raise ValueError(f"{path}: unexpected joint width {joints22.shape}")
    if _upright_score(quat) < _upright_score(quat[:, [3, 0, 1, 2]]):
        quat = quat[:, [3, 0, 1, 2]]
    quat = _ensure_continuity(quat / np.linalg.norm(quat, axis=1, keepdims=True))
    joints = joints22[:, _NPZ_JOINT_MAP]
    joints = np.column_stack((joints, np.zeros((len(joints), 2))))
    return root_pos, quat, joints


def _resample_trajectory(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joints: np.ndarray,
    *,
    src_fps: float,
    dst_fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_frames = root_pos.shape[0]
    duration = (source_frames - 1) / src_fps
    num_frames = math.floor(duration * dst_fps + 1e-9) + 1
    sample = np.arange(num_frames, dtype=np.float64) * (dst_fps / src_fps)
    lower = np.clip(np.floor(sample).astype(np.int64), 0, source_frames - 2)
    alpha = np.clip(sample - lower, 0.0, 1.0)
    pos = root_pos[lower] * (1 - alpha[:, None]) + root_pos[lower + 1] * alpha[:, None]
    joint_out = joints[lower] * (1 - alpha[:, None]) + joints[lower + 1] * alpha[:, None]
    quat_out = quat_slerp(root_quat_wxyz[lower], root_quat_wxyz[lower + 1], alpha)
    return pos, quat_out, joint_out


def _yaw(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz.T
    return np.unwrap(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _write_clip_outputs(
    name: str,
    root_pos_30: np.ndarray,
    root_quat_30: np.ndarray,
    joints_30: np.ndarray,
    root_pos_50: np.ndarray,
    root_quat_50: np.ndarray,
    joints_50: np.ndarray,
    model: PiPlusModel,
    csv_dir: Path,
    npz_dir: Path,
    extra_manifest: dict[str, object],
) -> dict[str, object]:
    quat_xyzw_30 = root_quat_30[:, [1, 2, 3, 0]]
    csv_array = np.column_stack((root_pos_30, quat_xyzw_30, joints_30))
    np.savetxt(csv_dir / f"{name}.csv", csv_array, delimiter=",", fmt="%.9g")

    joint_vel_50 = _gradient(joints_50, CONTROL_DT)
    body_pos, body_quat, body_lin_vel, body_ang_vel = model.body_arrays(
        root_pos_50, root_quat_50, joints_50
    )
    np.savez_compressed(
        npz_dir / f"{name}.npz",
        fps=np.array([OUTPUT_FPS], dtype=np.int32),
        joint_pos=joints_50.astype(np.float32),
        joint_vel=joint_vel_50.astype(np.float32),
        body_pos_w=body_pos.astype(np.float32),
        body_quat_w=body_quat.astype(np.float32),
        body_lin_vel_w=body_lin_vel.astype(np.float32),
        body_ang_vel_w=body_ang_vel.astype(np.float32),
    )
    yaw = _yaw(root_quat_30)
    return {
        "name": name,
        "csv": f"csv/{name}.csv",
        "npz": f"npz/{name}.npz",
        "source_frames": int(root_pos_30.shape[0]),
        "source_fps": SOURCE_FPS,
        "output_frames": int(root_pos_50.shape[0]),
        "output_fps": float(OUTPUT_FPS),
        "duration_s": float((root_pos_30.shape[0] - 1) / SOURCE_FPS),
        "root_displacement_m": float(np.linalg.norm(root_pos_30[-1, :2] - root_pos_30[0, :2])),
        "root_yaw_change_deg": float(np.rad2deg(yaw[-1] - yaw[0])),
        "root_z_min_m": float(root_pos_30[:, 2].min()),
        "root_z_max_m": float(root_pos_30[:, 2].max()),
        "joint_vel_abs_max": float(np.abs(joint_vel_50).max()),
        **extra_manifest,
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beyondmimic-root", type=Path, default=DEFAULT_MM_ROOT)
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--clips",
        nargs="*",
        default=None,
        help="Optional subset of output clip names (e.g. lafan1_jumps1_subject1 bm_kungfu).",
    )
    args = parser.parse_args(argv)

    mm_root = args.beyondmimic_root.expanduser().resolve()
    gmr_dir = mm_root / "GMR" / "RetargetData" / "lafan1" / "csv" / "pi_plus"
    bm_dir = mm_root / "source" / "motion" / "hightorque" / "pi_plus" / "npz"
    output_dir = args.output_dir.expanduser().resolve()
    csv_dir = output_dir / "csv"
    npz_dir = output_dir / "npz"
    csv_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    model = PiPlusModel(args.model_file.expanduser().resolve())

    selected = set(args.clips) if args.clips else None
    manifest_path = output_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    existing_clips = {str(item["name"]): item for item in manifest.get("clips", [])}
    new_entries: list[dict[str, object]] = []

    gmr_files = sorted(gmr_dir.glob("pi_plus_*.csv"))
    if not gmr_files:
        raise FileNotFoundError(f"No GMR pi_plus CSVs found under {gmr_dir}")
    for index, path in enumerate(gmr_files, start=1):
        stem = path.stem.removeprefix("pi_plus_")
        name = f"lafan1_{stem}"
        if selected is not None and name not in selected:
            continue
        root_pos, root_quat, raw_joints = _load_gmr_csv(path)
        joints = np.clip(raw_joints, model.q_lo, model.q_hi)
        joint_clamp = float(np.abs(joints - raw_joints).max())
        lowest = model.lowest_body_z(root_pos, root_quat, joints)
        need = -lowest
        if GROUND_LOCKED_PATTERN.search(stem):
            dz = need
            rule = "ground-locked per-frame floor contact"
        else:
            dz = np.maximum(DEFAULT_VERTICAL_OFFSET, need)
            rule = f"vertical +{DEFAULT_VERTICAL_OFFSET:.2f} m with floor clamp"
        corrected = root_pos.copy()
        corrected[:, 2] += dz

        root_pos_50, root_quat_50, joints_50 = _resample_trajectory(
            corrected, root_quat, joints, src_fps=SOURCE_FPS, dst_fps=OUTPUT_FPS
        )
        entry = _write_clip_outputs(
            name,
            corrected,
            root_quat,
            joints,
            root_pos_50,
            root_quat_50,
            joints_50,
            model,
            csv_dir,
            npz_dir,
            {
                "source": f"GMR/RetargetData/lafan1/csv/pi_plus/{path.name}",
                "source_project": "beyondmimic_gmr_lafan1",
                "ground_correction": rule,
                "max_root_z_correction_m": float(np.abs(dz).max()),
                "joint_clamp_max_rad": joint_clamp,
            },
        )
        new_entries.append(entry)
        print(
            f"[GMR {index}/{len(gmr_files)}] {name}: {entry['source_frames']} -> "
            f"{entry['output_frames']} frames, dz_max={float(np.abs(dz).max()):.3f} m",
            flush=True,
        )

    bm_files = sorted(bm_dir.glob("*.npz"))
    if not bm_files:
        raise FileNotFoundError(f"No BeyondMimic pi_plus NPZs found under {bm_dir}")
    for index, path in enumerate(bm_files, start=1):
        stem = path.stem.removeprefix("pi_plus_")
        name = f"bm_{stem}"
        if selected is not None and name not in selected:
            continue
        root_pos_50, root_quat_50, raw_joints_50 = _load_beyondmimic_npz(path)
        joints_50 = np.clip(raw_joints_50, model.q_lo, model.q_hi)
        joint_clamp = float(np.abs(joints_50 - raw_joints_50).max())
        root_pos_30, root_quat_30, joints_30 = _resample_trajectory(
            root_pos_50,
            root_quat_50,
            joints_50,
            src_fps=50.0,
            dst_fps=SOURCE_FPS,
        )
        entry = _write_clip_outputs(
            name,
            root_pos_30,
            root_quat_30,
            joints_30,
            root_pos_50,
            root_quat_50,
            joints_50,
            model,
            csv_dir,
            npz_dir,
            {
                "source": f"source/motion/hightorque/pi_plus/npz/{path.name}",
                "source_project": "beyondmimic_source_motion",
                "ground_correction": "none (source already ground-aligned)",
                "max_root_z_correction_m": 0.0,
                "joint_clamp_max_rad": joint_clamp,
            },
        )
        new_entries.append(entry)
        print(
            f"[BM {index}/{len(bm_files)}] {name}: {entry['source_frames']} -> "
            f"{entry['output_frames']} frames",
            flush=True,
        )

    for entry in new_entries:
        existing_clips[str(entry["name"])] = entry
    amp_order = [name for name, item in existing_clips.items() if "source_project" not in item]
    manifest["clips"] = [existing_clips[name] for name in amp_order] + [
        existing_clips[name] for name in sorted(existing_clips) if name not in amp_order
    ]
    manifest.setdefault("robot", "pi_plus")
    manifest["extra_sources"] = {
        "beyondmimic_gmr_lafan1": "GMR/RetargetData/lafan1/csv/pi_plus (77 LAFAN1 clips)",
        "beyondmimic_source_motion": "source/motion/hightorque/pi_plus/npz (5 clips)",
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {manifest_path} ({len(manifest['clips'])} clips total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
