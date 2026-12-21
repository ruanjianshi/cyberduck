"""Torch forward kinematics built from the pi_plus MJCF on the cold path."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch

from unilab.tasks.supermimic.contracts.geometry import (
    axis_angle_to_mat,
    matmul,
    matvec,
    quat_to_mat,
)

from .robot import NUM_JOINTS, PI_PLUS_JOINT_NAMES, TRACKED_BODIES


class PiPlusKinematics:
    """Differentiable forward kinematics of the pi_plus body tree.

    Reads the MuJoCo body/joint tree once at construction and replays it with
    torch operations. Unlike a pure hinge-tree walker, fixed child bodies (the
    pi_plus wrists are welded to the elbows) are included as zero-joint nodes so
    they can be tracked by the reward and critic.
    """

    def __init__(
        self,
        mjcf_path: str,
        device: str | torch.device,
        tracked: Sequence[str] = TRACKED_BODIES,
    ):
        import mujoco

        model = mujoco.MjModel.from_xml_path(mjcf_path)
        self.device = torch.device(device)
        joint_name_to_idx = {name: index for index, name in enumerate(PI_PLUS_JOINT_NAMES)}
        bodies: list[str] = []
        parent: list[int] = []
        joint_idx: list[int] = []
        axes, offsets_p, offsets_r = [], [], []
        mj_to_local: dict[int, int] = {}
        for body_id in range(1, model.nbody):
            name = model.body(body_id).name
            if not name:
                raise ValueError(f"pi_plus MJCF has an unnamed body (id {body_id})")
            joint_num = int(model.body_jntnum[body_id])
            if joint_num > 1:
                raise ValueError(f"pi_plus body {name!r} has {joint_num} joints; expected <= 1")
            if joint_num == 1:
                joint_id = int(model.body_jntadr[body_id])
                joint_type = int(model.jnt_type[joint_id])
                if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
                    bodies.append(name)
                    parent.append(-1)
                    joint_idx.append(-1)
                    mj_to_local[body_id] = len(bodies) - 1
                    axes.append([0.0, 0.0, 1.0])
                    offsets_p.append([0.0, 0.0, 0.0])
                    offsets_r.append([1.0, 0.0, 0.0, 0.0])
                    continue
                if joint_type != int(mujoco.mjtJoint.mjJNT_HINGE):
                    raise ValueError(f"pi_plus body {name!r} has an unsupported joint type")
                joint_name = model.joint(joint_id).name
                if joint_name not in joint_name_to_idx:
                    raise ValueError(
                        f"pi_plus MJCF joint {joint_name!r} is not in the natural order"
                    )
                local_joint_idx = joint_name_to_idx[joint_name]
            else:
                local_joint_idx = -1
            parent_id = int(model.body_parentid[body_id])
            if parent_id not in mj_to_local:
                raise ValueError(f"pi_plus body {name!r} has a parent outside the tracked tree")
            bodies.append(name)
            parent.append(mj_to_local[parent_id])
            joint_idx.append(local_joint_idx)
            if joint_num == 1:
                joint_id = int(model.body_jntadr[body_id])
                axes.append(model.jnt_axis[joint_id].tolist())
            else:
                axes.append([0.0, 0.0, 1.0])
            offsets_p.append(model.body_pos[body_id].tolist())
            offsets_r.append(model.body_quat[body_id].tolist())
            mj_to_local[body_id] = len(bodies) - 1

        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(axes, dtype=torch.float32, device=self.device)
        self.off_p = torch.tensor(offsets_p, dtype=torch.float32, device=self.device)
        self.off_R = quat_to_mat(torch.tensor(offsets_r, dtype=torch.float32, device=self.device))
        missing = [name for name in tracked if name not in bodies]
        if missing:
            raise ValueError(f"pi_plus tracked bodies missing from MJCF: {missing}")
        self.tracked_idx = [bodies.index(name) for name in tracked]
        self.num_bodies = len(bodies)
        self.num_joints = NUM_JOINTS

        lower = [0.0] * NUM_JOINTS
        upper = [0.0] * NUM_JOINTS
        for joint_id in range(model.njnt):
            name = model.joint(joint_id).name
            if name in joint_name_to_idx:
                index = joint_name_to_idx[name]
                lower[index] = float(model.jnt_range[joint_id][0])
                upper[index] = float(model.jnt_range[joint_id][1])
        self.q_lo = torch.tensor(lower, dtype=torch.float32, device=self.device)
        self.q_hi = torch.tensor(upper, dtype=torch.float32, device=self.device)

    def to(self, device: str | torch.device) -> "PiPlusKinematics":
        """Return a copy on ``device``; the original instance is left untouched."""
        device = torch.device(device)
        if device == self.device:
            return self
        new = copy.copy(self)
        new.device = device
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(new, name, value.to(device))
        return new

    def forward(
        self,
        p: torch.Tensor,
        R: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
        all_bodies: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return tracked-body world poses and link-origin linear/angular velocities."""
        positions = [p]
        rotations = [R]
        linear_velocities = [v]
        angular_velocities = [w]
        for index in range(1, self.num_bodies):
            parent_index = self.parent[index]
            joint_index = self.joint_idx[index]
            parent_rotation = rotations[parent_index]
            position = positions[parent_index] + matvec(parent_rotation, self.off_p[index])
            offset_rotation = matmul(parent_rotation, self.off_R[index])
            if joint_index >= 0:
                rotation = matmul(
                    offset_rotation, axis_angle_to_mat(self.axes[index], q[..., joint_index])
                )
                axis_world = matvec(offset_rotation, self.axes[index])
                angular_velocity = (
                    angular_velocities[parent_index]
                    + axis_world * qd[..., joint_index : joint_index + 1]
                )
            else:
                rotation = offset_rotation
                angular_velocity = angular_velocities[parent_index]
            linear_velocity = linear_velocities[parent_index] + torch.cross(
                angular_velocities[parent_index],
                position - positions[parent_index],
                dim=-1,
            )
            positions.append(position)
            rotations.append(rotation)
            linear_velocities.append(linear_velocity)
            angular_velocities.append(angular_velocity)
        indices = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            torch.stack([positions[index] for index in indices], -2),
            torch.stack([rotations[index] for index in indices], -3),
            torch.stack([linear_velocities[index] for index in indices], -2),
            torch.stack([angular_velocities[index] for index in indices], -2),
        )


__all__ = ["PiPlusKinematics"]
