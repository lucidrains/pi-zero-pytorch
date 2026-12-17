"""Intent-level operations over the labeller's replay buffer.

Routes talk to this store instead of poking at raw buffer arrays, so the
buffer schema (defined by `storage.init_replay_buffer`) is handled in one
place.
"""

import logging
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np
import torch

from pi_zero_pytorch.recap.ops import compute_advantage_quantiles

from .errors import ApiError
from .state import AppState, app_state

logger = logging.getLogger(__name__)


def nan_to_none(values: List[float]) -> List[Optional[float]]:
    """NaN is not valid JSON; the UI treats None as 'not computed'."""
    return [None if isinstance(v, float) and np.isnan(v) else v for v in values]


class EpisodeStore:
    # Fixed by the buffer schema in `storage.init_replay_buffer`
    ACTION_HORIZON = 16
    ACTION_DIM = 6

    def __init__(self, state: AppState):
        self._state = state

    # ---- access -------------------------------------------------------

    @property
    def has_data(self) -> bool:
        return self._state.replay_buffer is not None

    @property
    def buffer(self):
        if self._state.replay_buffer is None:
            raise ApiError("ReplayBuffer not initialized", status_code=409)
        return self._state.replay_buffer

    def resolve(self, filename: str) -> int:
        """Map a video filename to its episode index in the replay buffer."""
        if not self.has_data:
            raise ApiError("ReplayBuffer not initialized", status_code=409)
        episode_id = self._state.video_to_episode.get(filename)
        if episode_id is None:
            raise ApiError(f"Video {filename} not found in buffer", status_code=404)
        return episode_id

    def episode_length(self, episode_id: int) -> int:
        return int(self.buffer.meta_data["episode_lens"][episode_id].item())

    def _validate_timestep(self, episode_id: int, timestep: int):
        ep_len = self.episode_length(episode_id)
        if timestep < 0 or timestep >= ep_len:
            raise ApiError(
                f"Timestep {timestep} out of bounds for episode of length {ep_len}",
                status_code=400,
            )

    def task_keys(self) -> List[str]:
        return list(self._state.recap_config.get("tasks", {}).keys())

    # ---- listing ------------------------------------------------------

    def video_infos(self) -> List[dict]:
        if not self.has_data:
            return []
        infos = []
        for filename, ep_id in self._state.video_to_episode.items():
            encoded = quote(filename, safe="")
            views = self._state.video_to_views.get(filename, [])
            num_views = len(views) if views else int(self._state.num_views)
            infos.append({
                "filename": filename,
                "url": f"/videos/{encoded}",
                "view_urls": [f"/videos/{encoded}/view/{v}" for v in range(num_views)],
                "frames": self.episode_length(ep_id),
                "num_views": num_views,
            })
        return infos

    def all_labels(self) -> Dict[str, dict]:
        if not self.has_data:
            return {}

        buffer = self.buffer
        keys = self.task_keys()

        result = {}
        for filename, episode_id in self._state.video_to_episode.items():
            task_idx = int(buffer.meta_data["task_id"][episode_id].item())
            result[filename] = {
                "episode_len": self.episode_length(episode_id),
                "task_completed": int(buffer.meta_data["task_completed"][episode_id].item()),
                "marked_timestep": int(buffer.meta_data["marked_timestep"][episode_id].item()),
                "fail": bool(buffer.meta_data["fail"][episode_id].item()),
                "task_id": keys[task_idx] if 0 <= task_idx < len(keys) else None,
                "returns": nan_to_none(buffer.data["returns"][episode_id].tolist()),
                "value": nan_to_none(buffer.data["value"][episode_id].tolist()),
                "advantages": nan_to_none(buffer.data["advantages"][episode_id].tolist()),
                "advantage_quantiles": nan_to_none(buffer.data["advantage_quantiles"][episode_id].tolist()),
                "is_expert_intervention": bool(buffer.meta_data["is_expert_intervention"][episode_id].item()),
                "expert_segment": [bool(x) for x in buffer.data["expert_segment"][episode_id].tolist()],
                "invalidated": bool(buffer.meta_data["invalidated"][episode_id].item()),
            }
        return result

    # ---- labelling ----------------------------------------------------

    def label(self, episode_id: int, timestep: int, success: bool, penalty: float) -> List[Optional[float]]:
        """Mark the outcome of an episode at a timestep and recompute its returns."""
        buffer = self.buffer
        self._validate_timestep(episode_id, timestep)

        # Clear any previously stored terminal reward before writing the new one
        buffer.data["reward"][episode_id] = 0.0
        reward = 0.0 if success else float(penalty)
        buffer.store_datapoint(episode_id, timestep, "reward", torch.tensor(reward, dtype=torch.float32))
        buffer.store_meta_datapoint(episode_id, "fail", not success)
        buffer.store_meta_datapoint(episode_id, "task_completed", 1 if success else 0)
        buffer.store_meta_datapoint(episode_id, "marked_timestep", timestep)

        self._clear_derived(episode_id)
        returns = self._write_returns(episode_id, timestep)
        buffer.flush()
        return returns

    def reset(self, episode_id: int):
        """Clear all labelling state for an episode."""
        buffer = self.buffer

        buffer.store_meta_datapoint(episode_id, "fail", False)
        buffer.store_meta_datapoint(episode_id, "task_completed", -1)
        buffer.store_meta_datapoint(episode_id, "marked_timestep", -1)
        buffer.store_meta_datapoint(episode_id, "task_id", torch.tensor(-1))
        buffer.store_meta_datapoint(episode_id, "is_expert_intervention", False)

        buffer.data["reward"][episode_id] = 0.0
        buffer.data["returns"][episode_id] = float("nan")
        buffer.data["expert_segment"][episode_id] = False
        self._clear_derived(episode_id)

        buffer.flush()

    def mark_intervention(self, episode_id: int, timestep: int) -> dict:
        """Everything up to the marked timestep is expert controlled; expert
        interventions count as ground-truth top quantiles in RECAP."""
        buffer = self.buffer
        self._validate_timestep(episode_id, timestep)

        buffer.store_meta_datapoint(episode_id, "is_expert_intervention", True)

        expert_mask = buffer.data["expert_segment"][episode_id]
        expert_mask[:timestep + 1] = True
        buffer.data["expert_segment"][episode_id] = expert_mask

        adv_quantiles = buffer.data["advantage_quantiles"][episode_id]
        adv_quantiles[:timestep + 1] = 1.0
        buffer.data["advantage_quantiles"][episode_id] = adv_quantiles

        buffer.flush()
        return {
            "expert_segment": [bool(x) for x in expert_mask.tolist()],
            "advantage_quantiles": nan_to_none(adv_quantiles.tolist()),
        }

    def clear_intervention(self, episode_id: int) -> dict:
        """Clear expert intervention flags on an episode and refresh quantiles."""
        buffer = self.buffer
        buffer.store_meta_datapoint(episode_id, "is_expert_intervention", False)
        buffer.data["expert_segment"][episode_id] = False

        all_advs = buffer.data["advantages"][:]
        expert_mask = buffer.data["expert_segment"][:]
        quantiles = compute_advantage_quantiles(all_advs, expert_mask=expert_mask)
        buffer.data["advantage_quantiles"][:] = quantiles
        buffer.flush()
        return {
            "expert_segment": [bool(x) for x in buffer.data["expert_segment"][episode_id].tolist()],
            "advantage_quantiles": nan_to_none(buffer.data["advantage_quantiles"][episode_id].tolist()),
        }

    def assign_task(self, episode_id: int, task_key: str):
        keys = self.task_keys()
        if task_key not in keys:
            raise ApiError(f"Task {task_key} not found in config", status_code=404)

        self.buffer.store_meta_datapoint(episode_id, "task_id", torch.tensor(keys.index(task_key)))
        self.buffer.flush()

    # ---- actions ------------------------------------------------------

    def get_action(self, episode_id: int, timestep: int) -> List[float]:
        self._validate_timestep(episode_id, timestep)
        # actions shape: (episodes, timesteps, horizon, action_dim); expose
        # the first action of the horizon for editing.
        return [float(x) for x in self.buffer.data["actions"][episode_id, timestep, 0].tolist()]

    def set_action(self, episode_id: int, timestep: int, action: List[float]):
        """Hand-edited action: mark as expert with top quantile."""
        buffer = self.buffer
        self._validate_timestep(episode_id, timestep)

        if len(action) != self.ACTION_DIM:
            raise ApiError(f"Invalid action dimension. Expected {self.ACTION_DIM}, got {len(action)}")
        if any(not np.isfinite(val) for val in action):
            raise ApiError("Action values must be finite numbers")

        buffer.data["actions"][episode_id, timestep, 0] = np.asarray(action, dtype=np.float32)

        expert_mask = buffer.data["expert_segment"][episode_id]
        expert_mask[timestep] = True
        buffer.data["expert_segment"][episode_id] = expert_mask

        adv_quantiles = buffer.data["advantage_quantiles"][episode_id]
        adv_quantiles[timestep] = 1.0
        buffer.data["advantage_quantiles"][episode_id] = adv_quantiles

        buffer.flush()

    # ---- returns / advantage pipeline ---------------------------------

    def recalculate_returns(self, episode_id: int) -> List[Optional[float]]:
        buffer = self.buffer

        if int(buffer.meta_data["task_completed"][episode_id].item()) == -1:
            raise ApiError("Episode is not labelled yet — mark Success or Failure first", status_code=409)

        marked_timestep = int(buffer.meta_data["marked_timestep"][episode_id].item())
        returns = self._write_returns(episode_id, marked_timestep)
        self._clear_derived(episode_id)
        buffer.flush()
        return returns

    def compute_advantage_quantiles(self, require_advantages: bool = True) -> int:
        """Precompute continuous advantage quantiles over the replay buffer."""
        buffer = self.buffer
        all_advs = buffer.data["advantages"][:]
        expert_mask = buffer.data["expert_segment"][:]

        if require_advantages and np.isnan(all_advs).all() and not expert_mask.any():
            raise ApiError("No advantages calculated yet", status_code=409)

        quantiles = compute_advantage_quantiles(all_advs, expert_mask=expert_mask)
        buffer.data["advantage_quantiles"][:] = quantiles
        buffer.flush()
        return int(np.sum(~np.isnan(quantiles)))

    def invalidate(self, episode_id: int, cutoff: float) -> bool:
        """RECAP invalidates the whole episode if any advantage falls at or below the cutoff."""
        buffer = self.buffer
        advs = buffer.data["advantages"][episode_id]
        valid_mask = ~np.isnan(advs)
        if not valid_mask.any():
            raise ApiError("No advantages calculated for this episode yet", status_code=409)

        is_invalid = bool((advs[valid_mask] <= cutoff).any())
        buffer.store_meta_datapoint(episode_id, "invalidated", is_invalid)
        buffer.flush()
        return is_invalid

    # ---- export -------------------------------------------------------

    def export_arrays(self) -> Tuple[dict, dict]:
        buffer = self.buffer
        data = {name: buffer.data[name][:] for name in buffer.data.keys()}
        meta = {name: buffer.meta_data[name][:] for name in buffer.meta_data.keys()}
        return data, meta

    # ---- internals ----------------------------------------------------

    def _max_duration(self, episode_id: int) -> float:
        """Max episode length of the assigned task (1.0 if unassigned)."""
        task_idx = int(self.buffer.meta_data["task_id"][episode_id].item())
        keys = self.task_keys()
        if 0 <= task_idx < len(keys):
            return float(self._state.recap_config["tasks"][keys[task_idx]].get("max_episode_length", 1.0))
        return 1.0

    def _clear_derived(self, episode_id: int):
        """Value/advantage estimates are stale whenever labels change."""
        buffer = self.buffer
        buffer.data["value"][episode_id] = float("nan")
        buffer.data["advantages"][episode_id] = float("nan")
        buffer.data["advantage_quantiles"][episode_id] = np.where(
            buffer.data["expert_segment"][episode_id],
            1.0,
            float("nan"),
        )
        buffer.store_meta_datapoint(episode_id, "invalidated", False)

    def _write_returns(self, episode_id: int, marked_timestep: int) -> List[Optional[float]]:
        """RECAP returns: negative time-to-completion plus optional failure penalty,
        normalized by the task's max duration."""
        buffer = self.buffer
        num_episodes, max_timesteps = buffer.data["returns"].shape
        returns = torch.full((max_timesteps,), float("nan"))

        max_duration = max(1e-6, self._max_duration(episode_id))
        is_fail = bool(buffer.meta_data["fail"][episode_id].item())
        terminal_penalty = float(buffer.data["reward"][episode_id, marked_timestep]) if is_fail else 0.0

        end_t = min(marked_timestep + 1, max_timesteps)
        steps = torch.arange(end_t, dtype=torch.float32)
        returns[:end_t] = (steps - float(marked_timestep) + terminal_penalty) / max_duration

        buffer.data["returns"][episode_id] = returns.numpy()
        return nan_to_none(returns.tolist())


store = EpisodeStore(app_state)
