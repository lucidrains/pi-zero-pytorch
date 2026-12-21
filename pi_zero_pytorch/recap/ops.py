from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from pi_zero_pytorch.pi_zero import calc_generalized_advantage_estimate

from .schema import atomic_write_json, default, exists, read_json

# tokenizer

class SimpleInstructionTokenizer:
    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    OFFSET = 3

    def __init__(
        self,
        vocab_size: int = 256,
        max_len: int = 32
    ):
        self.vocab_size = max(16, int(vocab_size))
        self.max_len = max(2, int(max_len))

    def encode(self, text: str | None) -> np.ndarray:
        tokens = np.full((self.max_len,), self.PAD_ID, dtype = np.int64)
        cleaned = (text or '').strip()

        if not cleaned:
            return tokens

        raw_bytes = cleaned.encode('utf-8')[: self.max_len - 2]
        usable = self.vocab_size - self.OFFSET

        tokens[0] = self.BOS_ID

        for idx, b in enumerate(raw_bytes):
            tokens[idx + 1] = self.OFFSET + (b % usable)

        tokens[len(raw_bytes) + 1] = self.EOS_ID
        return tokens

class HuggingFaceInstructionTokenizer:
    def __init__(
        self,
        hf_tokenizer,
        max_len: int = 32
    ):
        self.hf_tokenizer = hf_tokenizer
        self.max_len = max(2, int(max_len))
        self.pad_id = int(getattr(hf_tokenizer, 'pad_token_id', 0) or 0)

    def encode(self, text: str | None) -> np.ndarray:
        tokens = np.full((self.max_len,), self.pad_id, dtype = np.int64)
        cleaned = (text or '').strip()

        if not cleaned:
            return tokens

        ids = self.hf_tokenizer.encode(
            cleaned,
            add_special_tokens = True,
            truncation = True,
            max_length = self.max_len
        )
        copy_len = min(self.max_len, len(ids))
        tokens[:copy_len] = np.asarray(ids[:copy_len], dtype = np.int64)
        return tokens

def load_instruction_tokenizer(
    tokenizer = None,
    vocab_size: int = 256,
    max_len: int = 32
):
    if exists(tokenizer) and not isinstance(tokenizer, str):
        if hasattr(tokenizer, 'encode'):
            if isinstance(tokenizer, (SimpleInstructionTokenizer, HuggingFaceInstructionTokenizer)):
                return tokenizer
            return HuggingFaceInstructionTokenizer(tokenizer, max_len = max_len)

        class _CallableTokenizer:
            def encode(self, text: str | None) -> np.ndarray:
                arr = np.asarray(tokenizer(text or ''), dtype = np.int64).reshape(-1)
                out = np.zeros((max_len,), dtype = np.int64)
                copy_len = min(max_len, arr.size)
                out[:copy_len] = arr[:copy_len]
                return out

        return _CallableTokenizer()

    if isinstance(tokenizer, str) and tokenizer.strip():
        from transformers import AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained(tokenizer.strip())
        return HuggingFaceInstructionTokenizer(hf_tok, max_len = max_len)

    return SimpleInstructionTokenizer(vocab_size = vocab_size, max_len = max_len)

# state / action normalization stats

@dataclass
class NormStats:
    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    eps: float = 1e-6

    @staticmethod
    def _align(arr: np.ndarray, stats_vec: np.ndarray) -> np.ndarray:
        *_, feat_dim = arr.shape
        out = np.zeros((feat_dim,), dtype = np.float32)
        copy_dim = min(feat_dim, stats_vec.size)
        out[:copy_dim] = stats_vec[:copy_dim]
        return out

    @staticmethod
    def _align_std(arr: np.ndarray, stats_vec: np.ndarray) -> np.ndarray:
        *_, feat_dim = arr.shape
        out = np.ones((feat_dim,), dtype = np.float32)
        copy_dim = min(feat_dim, stats_vec.size)
        out[:copy_dim] = stats_vec[:copy_dim]
        return out

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        arr = np.asarray(state, dtype = np.float32)
        mean = self._align(arr, self.state_mean)
        std = np.maximum(self._align_std(arr, self.state_std), self.eps)
        return (arr - mean) / std

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        arr = np.asarray(action, dtype = np.float32)
        mean = self._align(arr, self.action_mean)
        std = np.maximum(self._align_std(arr, self.action_std), self.eps)
        return (arr - mean) / std

    def unnormalize_action(self, action: np.ndarray) -> np.ndarray:
        arr = np.asarray(action, dtype = np.float32)
        mean = self._align(arr, self.action_mean)
        std = np.maximum(self._align_std(arr, self.action_std), self.eps)
        return arr * std + mean

    @classmethod
    def from_arrays(
        cls,
        states: np.ndarray,
        actions: np.ndarray,
        eps: float = 1e-6
    ) -> NormStats:
        s_flat = np.asarray(states, dtype = np.float32).reshape(-1, states.shape[-1])
        a_flat = np.asarray(actions, dtype = np.float32).reshape(-1, actions.shape[-1])

        s_std = np.std(s_flat, axis = 0)
        a_std = np.std(a_flat, axis = 0)

        return cls(
            state_mean = np.mean(s_flat, axis = 0).astype(np.float32),
            state_std = np.where(s_std < eps, 1., s_std).astype(np.float32),
            action_mean = np.mean(a_flat, axis = 0).astype(np.float32),
            action_std = np.where(a_std < eps, 1., a_std).astype(np.float32),
            eps = eps
        )

    @classmethod
    def from_buffer(cls, buffer, eps: float = 1e-6) -> NormStats:
        state_key = 'internal' if 'internal' in buffer.data else 'proprio'
        states = []
        actions = []

        for ep_idx in range(int(buffer.num_episodes)):
            ep_len = int(buffer.episode_lens[ep_idx])
            if ep_len <= 0:
                continue

            states.append(np.asarray(buffer.data[state_key][ep_idx, :ep_len], dtype = np.float32))
            actions.append(np.asarray(buffer.data['actions'][ep_idx, :ep_len], dtype = np.float32))

        if not states or not actions:
            raise ValueError('Cannot compute NormStats from an empty buffer.')

        return cls.from_arrays(
            states = np.concatenate(states, axis = 0),
            actions = np.concatenate(actions, axis = 0),
            eps = eps
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(
            state_mean = [float(x) for x in self.state_mean.tolist()],
            state_std = [float(x) for x in self.state_std.tolist()],
            action_mean = [float(x) for x in self.action_mean.tolist()],
            action_std = [float(x) for x in self.action_std.tolist()],
            eps = float(self.eps)
        )

    def save(self, path: Path):
        atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: Path) -> NormStats | None:
        raw = read_json(Path(path))
        if not isinstance(raw, dict) or 'action_mean' not in raw:
            return None

        return cls(
            state_mean = np.asarray(raw['state_mean'], dtype = np.float32),
            state_std = np.asarray(raw['state_std'], dtype = np.float32),
            action_mean = np.asarray(raw['action_mean'], dtype = np.float32),
            action_std = np.asarray(raw['action_std'], dtype = np.float32),
            eps = float(raw.get('eps', 1e-6))
        )

# rewards & returns (pi*0.6 eq. 5)

def compute_sparse_time_rewards(
    marked_timestep: int,
    episode_length: int,
    success: bool = True,
    fail_penalty: float = -10.,
    max_duration: float = 200.
) -> np.ndarray:
    rewards = np.zeros((episode_length,), dtype = np.float32)

    if episode_length <= 0 or marked_timestep < 0:
        return rewards

    scale = max(1e-6, float(max_duration))
    term_t = min(marked_timestep, episode_length - 1)

    if term_t > 0:
        rewards[:term_t] = -1. / scale

    rewards[term_t] = 0. if success else float(fail_penalty) / scale
    return rewards

def compute_mc_returns(
    rewards: np.ndarray,
    marked_timestep: int | None = None,
    gamma: float = 1.,
    clip_min: float | None = None,
    clip_max: float | None = None
) -> np.ndarray:
    episode_length = len(rewards)
    returns = np.full((episode_length,), np.nan, dtype = np.float32)

    if episode_length == 0:
        return returns

    has_mark = exists(marked_timestep) and marked_timestep >= 0
    end_t = min(marked_timestep + 1, episode_length) if has_mark else episode_length

    running = 0.
    for t in range(end_t - 1, -1, -1):
        running = float(rewards[t]) + float(gamma) * running
        returns[t] = running

    if exists(clip_min) or exists(clip_max):
        valid = ~np.isnan(returns)
        lo = default(clip_min, -np.inf)
        hi = default(clip_max, np.inf)
        returns[valid] = np.clip(returns[valid], lo, hi)

    return returns

def calculate_returns_vectorized(
    marked_timestep: int,
    episode_length: int,
    max_duration: float = 100.,
    rewards: np.ndarray | None = None,
    gamma: float = 0.99,
    success: bool = True,
    fail_penalty: float = 0.,
    clip_min: float | None = None,
    clip_max: float | None = None
) -> np.ndarray:
    if exists(rewards) and len(rewards) > 0:
        return compute_mc_returns(
            np.asarray(rewards[:episode_length], dtype = np.float32),
            marked_timestep = marked_timestep if marked_timestep >= 0 else None,
            gamma = gamma,
            clip_min = clip_min,
            clip_max = clip_max
        )

    if marked_timestep < 0 or episode_length <= 0:
        return np.full((episode_length,), np.nan, dtype = np.float32)

    sparse_rewards = compute_sparse_time_rewards(
        marked_timestep = marked_timestep,
        episode_length = episode_length,
        success = success,
        fail_penalty = fail_penalty,
        max_duration = max_duration
    )

    return compute_mc_returns(
        sparse_rewards,
        marked_timestep = marked_timestep,
        gamma = 1.,
        clip_min = clip_min,
        clip_max = clip_max
    )

# advantages (n-step, gae, mc)

def calculate_nstep_advantages(
    rewards: Tensor,
    values: Tensor,
    lookahead: int = 50,
    gamma: float = 1.,
    masks: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    (num_steps,) = rewards.shape

    if num_steps == 0:
        empty = torch.zeros_like(rewards)
        return empty, empty

    masks_f = default(masks, lambda: torch.ones_like(rewards)).float()
    rewards_f = rewards.float()
    values_f = values.float()

    # full-episode monte carlo returns

    mc_returns = torch.zeros_like(rewards_f)
    running = 0.

    for t in range(num_steps - 1, -1, -1):
        running = rewards_f[t] + gamma * masks_f[t] * running
        mc_returns[t] = running

    if lookahead <= 0 or lookahead >= num_steps:
        return mc_returns - values_f, mc_returns

    # truncated n-step bootstrapped returns

    nstep_returns = torch.zeros_like(rewards_f)

    for t in range(num_steps):
        end_t = min(t + lookahead, num_steps)
        acc = 0.
        discount = 1.
        stopped = False

        for k in range(t, end_t):
            acc = acc + discount * rewards_f[k]
            if masks_f[k].item() == 0.:
                stopped = True
                break
            discount *= gamma

        if not stopped and end_t < num_steps:
            acc = acc + discount * values_f[end_t]

        nstep_returns[t] = acc

    return nstep_returns - values_f, nstep_returns

def calculate_gae_vectorized(
    rewards: Tensor,
    values: Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
    masks: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    (num_steps,) = rewards.shape

    if num_steps == 0:
        empty = torch.zeros_like(rewards)
        return empty, empty

    gae = calc_generalized_advantage_estimate(
        rewards = rewards.float(),
        values = values.float(),
        masks = default(masks, lambda: torch.ones_like(rewards)).float(),
        gamma = gamma,
        lam = lam,
        use_accelerated = False
    )

    return gae.advantages, gae.returns

def compute_advantages(
    rewards: Tensor,
    values: Tensor,
    mode: Literal['nstep', 'gae', 'mc'] = 'nstep',
    lookahead: int = 50,
    gamma: float = 0.99,
    lam: float = 0.95,
    masks: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    if mode == 'gae':
        return calculate_gae_vectorized(
            rewards,
            values,
            gamma = gamma,
            lam = lam,
            masks = masks
        )

    resolved_lookahead = -1 if mode == 'mc' else lookahead

    return calculate_nstep_advantages(
        rewards,
        values,
        lookahead = resolved_lookahead,
        gamma = gamma,
        masks = masks
    )

# quantiles & stats

def calculate_advantage_stats_vectorized(
    advantages_list: list[np.ndarray],
    quantile: float = 0.5,
    num_bins: int = 20
) -> dict[str, Any]:
    valid = [
        a[~np.isnan(a)]
        for a in advantages_list
        if exists(a) and len(a) > 0 and (~np.isnan(a)).any()
    ]

    if not valid:
        raise ValueError('No valid advantage data available.')

    all_advs = np.concatenate(valid).astype(np.float64)
    cutoff = float(np.quantile(all_advs, quantile))
    counts, edges = np.histogram(all_advs, bins = max(4, int(num_bins)))

    return dict(
        cutoff = cutoff,
        count = int(all_advs.size),
        mean = float(np.mean(all_advs)),
        std = float(np.std(all_advs)),
        min = float(np.min(all_advs)),
        max = float(np.max(all_advs)),
        p10 = float(np.quantile(all_advs, 0.10)),
        p50 = float(np.quantile(all_advs, 0.50)),
        p90 = float(np.quantile(all_advs, 0.90)),
        positive_fraction = float(np.mean(all_advs > cutoff)),
        histogram = dict(
            counts = [int(c) for c in counts.tolist()],
            edges = [float(e) for e in edges.tolist()]
        )
    )

def _rank_quantiles(values: np.ndarray) -> np.ndarray:
    sorted_vals = np.sort(values)
    return np.searchsorted(sorted_vals, values, side = 'right') / sorted_vals.size

def compute_advantage_quantiles(
    advantages: np.ndarray,
    expert_mask: np.ndarray | None = None,
    task_ids: np.ndarray | None = None,
    invalidated_mask: np.ndarray | None = None
) -> np.ndarray:
    quantiles = np.full(advantages.shape, np.nan, dtype = np.float32)

    inv_mask = np.zeros(advantages.shape, dtype = bool)
    if exists(invalidated_mask):
        inv = np.asarray(invalidated_mask, dtype = bool)
        if inv.ndim == 1 and advantages.ndim == 2:
            inv_mask = np.broadcast_to(inv[:, None], advantages.shape).copy()
        else:
            inv_mask = inv

    valid = (~np.isnan(advantages)) & (~inv_mask)

    # per-task continuous empirical CDF quantiles

    if exists(task_ids) and advantages.ndim == 2:
        task_arr = np.asarray(task_ids)

        for tid in np.unique(task_arr):
            ep_mask = task_arr == tid
            group_valid = valid[ep_mask]

            if not group_valid.any():
                continue

            group_advs = advantages[ep_mask]
            group_q = np.full(group_advs.shape, np.nan, dtype = np.float32)
            group_q[group_valid] = _rank_quantiles(group_advs[group_valid])
            quantiles[ep_mask] = group_q
    elif valid.any():
        quantiles[valid] = _rank_quantiles(advantages[valid])

    # pin human expert intervention steps to 1.0

    if exists(expert_mask):
        pin_mask = np.asarray(expert_mask, dtype = bool) & (~inv_mask)
        quantiles[pin_mask] = 1.

    return quantiles
