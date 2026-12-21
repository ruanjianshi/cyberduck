"""Replay, expert, and latent buffers for the pi_plus UFO port."""

from __future__ import annotations

from typing import Any

import torch

OBS_KEYS = ("state", "privileged_state", "last_action", "history_actor")


class OnlineReplayBuffer:
    """Device-resident ring buffer of UFO online transitions.

    Stores explicit ``(obs_t, action_t, z_t, aux_rewards_t, next_obs_t,
    terminated_t, truncated_t)`` rows. Values are batched dictionaries of
    Torch tensors on the learner device; sampling returns nested dictionaries
    matching the upstream ``TrajectoryDictBufferMultiDim`` interface
    (``observation``, ``action``, ``z``, ``next.observation``,
    ``next.terminated``, ``aux_rewards``).
    """

    def __init__(
        self,
        capacity: int,
        obs_dims: dict[str, int],
        action_dim: int,
        z_dim: int,
        aux_reward_names: tuple[str, ...],
        device: torch.device | str = "cpu",
    ):
        if capacity <= 0:
            raise ValueError("Replay buffer capacity must be positive")
        self.capacity = int(capacity)
        self.obs_dims = dict(obs_dims)
        self.action_dim = int(action_dim)
        self.z_dim = int(z_dim)
        self.aux_reward_names = tuple(aux_reward_names)
        self.device = torch.device(device)
        self._idx = 0
        self._size = 0
        self._storage: dict[str, Any] | None = None

    def _allocate(self, batch_size: int) -> None:
        del batch_size
        capacity, device = self.capacity, self.device

        def obs_storage() -> dict[str, torch.Tensor]:
            return {
                key: torch.zeros((capacity, dim), dtype=torch.float32, device=device)
                for key, dim in self.obs_dims.items()
            }

        self._storage = {
            "observation": obs_storage(),
            "next": {"observation": obs_storage()},
            "action": torch.zeros((capacity, self.action_dim), dtype=torch.float32, device=device),
            "z": torch.zeros((capacity, self.z_dim), dtype=torch.float32, device=device),
            "aux_rewards": {
                name: torch.zeros((capacity,), dtype=torch.float32, device=device)
                for name in self.aux_reward_names
            },
            "terminated": torch.zeros((capacity,), dtype=torch.bool, device=device),
            "truncated": torch.zeros((capacity,), dtype=torch.bool, device=device),
            "reward": torch.zeros((capacity,), dtype=torch.float32, device=device),
        }

    def __len__(self) -> int:
        return self._size

    def empty(self) -> bool:
        return self._size == 0

    @torch.no_grad()
    def add(self, data: dict[str, Any]) -> None:
        if self._storage is None:
            first = next(iter(data["observation"].values()))
            self._validate_first(first)
            self._allocate(first.shape[0] if first.ndim > 0 else 0)
        assert self._storage is not None
        batch = next(iter(data["observation"].values())).shape[0]
        if batch <= 0:
            return
        if batch > self.capacity:
            # Keep the newest ``capacity`` rows in chronological order.
            trim = batch - self.capacity
            data = _slice_transition(data, slice(trim, batch))
            batch = self.capacity
        indices = (self._idx + torch.arange(batch, device=self.device)) % self.capacity
        self._idx = (self._idx + batch) % self.capacity
        self._size = min(self._size + batch, self.capacity)
        storage = self._storage
        for key in OBS_KEYS:
            storage["observation"][key][indices] = _as_tensor(
                data["observation"][key], self.device, torch.float32
            )
            storage["next"]["observation"][key][indices] = _as_tensor(
                data["next"]["observation"][key], self.device, torch.float32
            )
        storage["action"][indices] = _as_tensor(data["action"], self.device, torch.float32)
        storage["z"][indices] = _as_tensor(data["z"], self.device, torch.float32)
        storage["terminated"][indices] = _as_tensor(data["terminated"], self.device, torch.bool)
        storage["truncated"][indices] = _as_tensor(
            data.get("truncated", torch.zeros(batch, dtype=torch.bool)), self.device, torch.bool
        )
        storage["reward"][indices] = _as_tensor(
            data.get("reward", torch.zeros(batch)), self.device, torch.float32
        )
        aux = data.get("aux_rewards", {})
        for name in self.aux_reward_names:
            if name in aux:
                storage["aux_rewards"][name][indices] = _as_tensor(
                    aux[name], self.device, torch.float32
                )

    def _validate_first(self, value: torch.Tensor) -> None:
        if value.shape[0] > self.capacity:
            return

    def state_dict(self) -> dict[str, Any]:
        """Return a torch-saveable snapshot of the ring buffer (optional resume)."""
        return {"idx": self._idx, "size": self._size, "storage": self._storage}

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        """Restore a snapshot produced by :meth:`state_dict` on this device."""
        if not state or state.get("storage") is None:
            return
        if self._storage is None:
            self._allocate(0)
        assert self._storage is not None
        _load_nested(state["storage"], self._storage, self.device)
        self._idx = int(state.get("idx", 0)) % self.capacity
        self._size = min(int(state.get("size", 0)), self.capacity)

    def sample(self, batch_size: int) -> dict[str, Any]:
        if self._size == 0 or self._storage is None:
            raise RuntimeError("Cannot sample from an empty UFO replay buffer")
        indices = torch.randint(0, self._size, (batch_size,), device=self.device)

        def gather_obs(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return {key: obs[key][indices].clone() for key in OBS_KEYS}

        storage = self._storage
        return {
            "observation": gather_obs(storage["observation"]),
            "action": storage["action"][indices].clone(),
            "z": storage["z"][indices].clone(),
            "next": {
                "observation": gather_obs(storage["next"]["observation"]),
                "terminated": storage["terminated"][indices].clone(),
                "truncated": storage["truncated"][indices].clone(),
            },
            "aux_rewards": {
                name: values[indices].reshape(batch_size, 1).clone()
                for name, values in storage["aux_rewards"].items()
            },
            "reward": storage["reward"][indices].clone(),
        }


def _load_nested(source: Any, target: Any, device: torch.device) -> None:
    if isinstance(target, dict):
        for key, target_value in target.items():
            if key in source:
                _load_nested(source[key], target_value, device)
        return
    if isinstance(target, torch.Tensor):
        target.copy_(source.to(device=device, dtype=target.dtype))
        return
    raise TypeError(f"Unsupported replay buffer storage value {type(target).__name__}")


def _as_tensor(value: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


def _slice_batched(value: Any, selection: slice) -> Any:
    if isinstance(value, torch.Tensor):
        return value[selection]
    if isinstance(value, dict):
        return {key: _slice_batched(item, selection) for key, item in value.items()}
    return value


def _slice_transition(data: dict[str, Any], selection: slice) -> dict[str, Any]:
    return {key: _slice_batched(item, selection) for key, item in data.items()}


class ZBuffer:
    """Ring buffer of recently mixed latent prompts (upstream ``ZBuffer``)."""

    def __init__(self, capacity: int, dim: int, device: torch.device | str):
        self.capacity = int(capacity)
        self.storage = torch.zeros((self.capacity, dim), dtype=torch.float32, device=device)
        self.device = torch.device(device)
        self._idx = 0
        self._is_full = False

    def __len__(self) -> int:
        return self.capacity if self._is_full else self._idx

    def empty(self) -> bool:
        return self._idx == 0 and not self._is_full

    @torch.no_grad()
    def add(self, data: torch.Tensor) -> None:
        if data.ndim != 2 or data.shape[1] != self.storage.shape[1]:
            raise ValueError(
                f"ZBuffer expected (batch, {self.storage.shape[1]}), got {tuple(data.shape)}"
            )
        batch = data.shape[0]
        if batch > self.capacity:
            data = data[-self.capacity :]
            batch = self.capacity
        indices = (self._idx + torch.arange(batch, device=self.storage.device)) % self.capacity
        self.storage[indices] = data.to(self.storage.device, dtype=self.storage.dtype)
        if self._idx + batch >= self.capacity:
            self._is_full = True
        self._idx = (self._idx + batch) % self.capacity

    def sample(self, num: int, device: torch.device | str | None = None) -> torch.Tensor:
        if len(self) == 0:
            raise RuntimeError("Cannot sample from an empty ZBuffer")
        indices = torch.randint(0, len(self), (num,), device=self.storage.device)
        out = self.storage[indices].clone()
        target_device = self.device if device is None else torch.device(device)
        return out.to(target_device)


__all__ = ["OBS_KEYS", "OnlineReplayBuffer", "ZBuffer"]
