"""UFO-family algorithm registry (RoboParty research designs).

The shared UFO pi_plus environment, observation contract, expert dataset,
buffers and trainer are algorithm-agnostic; each design owns its networks and
update equations:

- ``fb`` / ``fb_cpr_aux``: UFO baseline FB-CPR-Aux (optional shared critic).
- ``tech``: UFO TeCH temporal-distance representation.
- ``ibfm``: I-BFM interaction variant (FB-CPR-Aux + LOGO hindsight objective).
- ``pbfm``: P-BFM perceptive design components/contract (requires a
  depth/terrain-enabled observation provider).
"""

from __future__ import annotations

from typing import Any

import torch

from .fb_cpr_aux import FBcprAuxAgent, FBcprAuxModel
from .ibfm import (
    IBFMAgent,
    combine_baseline_and_native_actor_losses,
    combine_native_actor_losses,
    select_hindsight_prompt_embeddings,
)
from .pbfm import (
    DepthEncoder,
    DirectDepthActor,
    PBFMActorConfig,
    PBFMDesign,
    align_heading_sequence,
    heading_observation,
    locomotion_motion_name,
    normalize_heading_xy,
    relative_heading_target,
    root_heading_xy,
    rotation_between_heading_xy,
    temporal_reference_velocity,
    velocity_observation,
    velocity_reward,
    world_to_yaw,
    yaw_to_world,
)
from .tech import TeCHAgent, TeCHModel

ALGORITHM_ALIASES = {
    "fb": "fb",
    "fb_cpr_aux": "fb",
    "tech": "tech",
    "ibfm": "ibfm",
    "pbfm": "pbfm",
}
ALGORITHM_NAMES = ("fb", "tech", "ibfm", "pbfm")
AGENT_CLASSES = {
    "fb": FBcprAuxAgent,
    "tech": TeCHAgent,
    "ibfm": IBFMAgent,
}


def normalize_algorithm(name: str) -> str:
    key = str(name).strip().lower()
    if key not in ALGORITHM_ALIASES:
        raise ValueError(f"Unsupported UFO algorithm {name!r}; choose from {ALGORITHM_NAMES}")
    return ALGORITHM_ALIASES[key]


def build_agent(
    algorithm: str,
    obs_dims: dict[str, int],
    action_dim: int,
    model_cfg: Any,
    train_cfg: Any,
    device: str | torch.device = "cpu",
    seed: int | None = None,
):
    """Construct the selected UFO-family agent."""
    name = normalize_algorithm(algorithm)
    if name == "pbfm":
        raise NotImplementedError(
            "P-BFM training requires a perceptive task providing the depth image "
            f"(and ERI heading/velocity command observations); the pi_plus flat UFO task "
            "only provides state/privileged_state/last_action/history_actor. Ported "
            "P-BFM components are available in unilab.tasks.UFO.algorithms.pbfm "
            f"(required keys: {PBFMDesign.requires_observation_keys})."
        )
    cls = AGENT_CLASSES[name]
    return cls(
        obs_dims,
        action_dim,
        model_cfg,
        train_cfg,
        device=device,
        seed=seed,
    )


__all__ = [
    "AGENT_CLASSES",
    "ALGORITHM_ALIASES",
    "ALGORITHM_NAMES",
    "DepthEncoder",
    "DirectDepthActor",
    "FBcprAuxAgent",
    "FBcprAuxModel",
    "IBFMAgent",
    "PBFMActorConfig",
    "PBFMDesign",
    "TeCHAgent",
    "TeCHModel",
    "align_heading_sequence",
    "build_agent",
    "combine_baseline_and_native_actor_losses",
    "combine_native_actor_losses",
    "heading_observation",
    "locomotion_motion_name",
    "normalize_algorithm",
    "normalize_heading_xy",
    "relative_heading_target",
    "root_heading_xy",
    "rotation_between_heading_xy",
    "select_hindsight_prompt_embeddings",
    "temporal_reference_velocity",
    "velocity_observation",
    "velocity_reward",
    "world_to_yaw",
    "yaw_to_world",
]
