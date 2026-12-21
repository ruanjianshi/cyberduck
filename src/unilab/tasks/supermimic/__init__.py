"""SuperMimic for UniLab: one differentiable world model, trained on any task that provides the contract.

The library holds the learner (world model, imagination, critic, policy) and
its support code. A task brings a state codec, a reward and an environment that
publishes transitions; every other head has a default (see
:mod:`unilab.tasks.supermimic.contracts`).
Tasks, assets and training entry points live in downstream packages.

Importing ``unilab.tasks.supermimic`` is light: the names below resolve lazily, so
``import torch`` only happens when one of them is used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from unilab.tasks.supermimic.config import RunConfig, SuperMimicConfig
    from unilab.tasks.supermimic.contracts.codec import (
        FloatingBaseCodec,
        FloatingBaseState,
        StateCodec,
        flatten_state,
        invariant_features,
        unflatten_state,
    )
    from unilab.tasks.supermimic.contracts.env import (
        ExamEnv,
        MarginExamEnv,
        SuperMimicActor,
        SuperMimicEnv,
        SuperMimicState,
    )
    from unilab.tasks.supermimic.contracts.mdp import MdpBase, SuperMimicMdp
    from unilab.tasks.supermimic.contracts.schema import TensorSpec
    from unilab.tasks.supermimic.inference import ActorRunner, ObservationHistory
    from unilab.tasks.supermimic.models.networks import (
        Critic,
        JointTokenPolicy,
        Policy,
        RunningNorm,
        WorldModel,
        mlp,
        run_mlp,
    )
    from unilab.tasks.supermimic.models.optim import MuonAdam
    from unilab.tasks.supermimic.runtime import AR1, Exploration, Gaussian, set_lr
    from unilab.tasks.supermimic.training.graphs import (
        CapturedUpdate,
        ReplayGuard,
        cumprod_without_host_sync,
        snapshot_tensors,
    )
    from unilab.tasks.supermimic.training.kernels import (
        clip_policy_gradients,
        critic_regression,
        imagined_step,
        policy_gradient_step,
        survival_weighted_objective,
        td_lambda,
        world_model_error,
        world_model_rollout,
    )
    from unilab.tasks.supermimic.training.learner import (
        ALGORITHM,
        CHECKPOINT_FORMAT,
        ActorFactory,
        SuperMimicLearner,
    )
    from unilab.tasks.supermimic.training.logger import SuperMimicLogger
    from unilab.tasks.supermimic.training.replay import ReplayBuffer
    from unilab.tasks.supermimic.training.sink import (
        IterationReport,
        LogPeriod,
        SilentSink,
        TrainingSink,
    )

__version__ = "0.2.0"

_LAZY_ATTRS: dict[str, str] = {
    "ALGORITHM": "unilab.tasks.supermimic.training.learner",
    "AR1": "unilab.tasks.supermimic.runtime",
    "ActorFactory": "unilab.tasks.supermimic.training.learner",
    "ActorRunner": "unilab.tasks.supermimic.inference",
    "CHECKPOINT_FORMAT": "unilab.tasks.supermimic.training.learner",
    "CapturedUpdate": "unilab.tasks.supermimic.training.graphs",
    "Critic": "unilab.tasks.supermimic.models.networks",
    "ExamEnv": "unilab.tasks.supermimic.contracts.env",
    "Exploration": "unilab.tasks.supermimic.runtime",
    "FloatingBaseCodec": "unilab.tasks.supermimic.contracts.codec",
    "flatten_state": "unilab.tasks.supermimic.contracts.codec",
    "FloatingBaseState": "unilab.tasks.supermimic.contracts.codec",
    "Gaussian": "unilab.tasks.supermimic.runtime",
    "IterationReport": "unilab.tasks.supermimic.training.sink",
    "LogPeriod": "unilab.tasks.supermimic.training.sink",
    "MarginExamEnv": "unilab.tasks.supermimic.contracts.env",
    "invariant_features": "unilab.tasks.supermimic.contracts.codec",
    "MdpBase": "unilab.tasks.supermimic.contracts.mdp",
    "MuonAdam": "unilab.tasks.supermimic.models.optim",
    "mlp": "unilab.tasks.supermimic.models.networks",
    "policy_gradient_step": "unilab.tasks.supermimic.training.kernels",
    "ObservationHistory": "unilab.tasks.supermimic.inference",
    "JointTokenPolicy": "unilab.tasks.supermimic.models.networks",
    "Policy": "unilab.tasks.supermimic.models.networks",
    "ReplayBuffer": "unilab.tasks.supermimic.training.replay",
    "ReplayGuard": "unilab.tasks.supermimic.training.graphs",
    "RunConfig": "unilab.tasks.supermimic.config",
    "RunningNorm": "unilab.tasks.supermimic.models.networks",
    "SilentSink": "unilab.tasks.supermimic.training.sink",
    "StateCodec": "unilab.tasks.supermimic.contracts.codec",
    "SuperMimicActor": "unilab.tasks.supermimic.contracts.env",
    "SuperMimicConfig": "unilab.tasks.supermimic.config",
    "SuperMimicEnv": "unilab.tasks.supermimic.contracts.env",
    "SuperMimicLearner": "unilab.tasks.supermimic.training.learner",
    "SuperMimicLogger": "unilab.tasks.supermimic.training.logger",
    "SuperMimicMdp": "unilab.tasks.supermimic.contracts.mdp",
    "SuperMimicState": "unilab.tasks.supermimic.contracts.env",
    "TensorSpec": "unilab.tasks.supermimic.contracts.schema",
    "TrainingSink": "unilab.tasks.supermimic.training.sink",
    "unflatten_state": "unilab.tasks.supermimic.contracts.codec",
    "WorldModel": "unilab.tasks.supermimic.models.networks",
    "clip_policy_gradients": "unilab.tasks.supermimic.training.kernels",
    "critic_regression": "unilab.tasks.supermimic.training.kernels",
    "cumprod_without_host_sync": "unilab.tasks.supermimic.training.graphs",
    "imagined_step": "unilab.tasks.supermimic.training.kernels",
    "run_mlp": "unilab.tasks.supermimic.models.networks",
    "set_lr": "unilab.tasks.supermimic.runtime",
    "snapshot_tensors": "unilab.tasks.supermimic.training.graphs",
    "survival_weighted_objective": "unilab.tasks.supermimic.training.kernels",
    "td_lambda": "unilab.tasks.supermimic.training.kernels",
    "world_model_error": "unilab.tasks.supermimic.training.kernels",
    "world_model_rollout": "unilab.tasks.supermimic.training.kernels",
}

__all__ = [
    "__version__",
    "ALGORITHM",
    "AR1",
    "ActorFactory",
    "ActorRunner",
    "CHECKPOINT_FORMAT",
    "CapturedUpdate",
    "Critic",
    "ExamEnv",
    "Exploration",
    "FloatingBaseCodec",
    "FloatingBaseState",
    "Gaussian",
    "IterationReport",
    "LogPeriod",
    "MarginExamEnv",
    "MdpBase",
    "MuonAdam",
    "ObservationHistory",
    "JointTokenPolicy",
    "Policy",
    "ReplayBuffer",
    "ReplayGuard",
    "RunConfig",
    "RunningNorm",
    "SilentSink",
    "StateCodec",
    "SuperMimicActor",
    "SuperMimicConfig",
    "SuperMimicEnv",
    "SuperMimicLearner",
    "SuperMimicLogger",
    "SuperMimicMdp",
    "SuperMimicState",
    "TensorSpec",
    "TrainingSink",
    "WorldModel",
    "clip_policy_gradients",
    "critic_regression",
    "cumprod_without_host_sync",
    "flatten_state",
    "imagined_step",
    "invariant_features",
    "mlp",
    "policy_gradient_step",
    "run_mlp",
    "set_lr",
    "snapshot_tensors",
    "survival_weighted_objective",
    "td_lambda",
    "unflatten_state",
    "world_model_error",
    "world_model_rollout",
]


def __getattr__(name: str) -> Any:
    """Resolve a public name lazily: its module is imported on first use."""
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module_name), name)


def __dir__() -> list[str]:
    """List the public names."""
    return sorted(_LAZY_ATTRS) + ["__version__"]
