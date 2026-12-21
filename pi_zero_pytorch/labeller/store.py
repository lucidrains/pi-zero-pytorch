from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

import numpy as np
from torch import tensor

from pi_zero_pytorch.recap.adapters import is_replay_buffer_dir, sync_annotations_to_buffer
from pi_zero_pytorch.recap.ops import (
    SimpleInstructionTokenizer,
    calculate_advantage_stats_vectorized,
    compute_advantage_quantiles,
    compute_mc_returns,
    compute_sparse_time_rewards
)
from pi_zero_pytorch.recap.schema import (
    AnnotationStore,
    EpisodeAnnotation,
    exists,
    mask_to_segments
)

from .errors import ApiError
from .state import AppState, app_state

logger = logging.getLogger(__name__)

MAX_UNDO_HISTORY = 50
SNAPSHOT_ARRAY_KEYS = ('reward', 'returns', 'value', 'advantages', 'advantage_quantiles', 'expert_segment')

def nan_to_none(values: list[float]) -> list[float | None]:
    return [None if isinstance(v, float) and np.isnan(v) else v for v in values]

# episode store

class EpisodeStore:
    def __init__(self, state: AppState):
        self._state = state

    @property
    def ACTION_HORIZON(self) -> int:
        if not self.has_data or 'actions' not in self._state.replay_buffer.data:
            return int(self._state.schema.action_horizon)

        _, _, action_horizon, _ = self._state.replay_buffer.data['actions'].shape
        return int(action_horizon)

    @property
    def ACTION_DIM(self) -> int:
        if not self.has_data or 'actions' not in self._state.replay_buffer.data:
            return int(self._state.schema.action_dim)

        _, _, _, action_dim = self._state.replay_buffer.data['actions'].shape
        return int(action_dim)

    @property
    def has_data(self) -> bool:
        return exists(self._state.replay_buffer)

    @property
    def buffer(self):
        if not self.has_data:
            raise ApiError('ReplayBuffer not initialized', status_code = 409)
        return self._state.replay_buffer

    def resolve(self, filename: str) -> int:
        if not self.has_data:
            raise ApiError('ReplayBuffer not initialized', status_code = 409)

        episode_id = self._state.video_to_episode.get(filename)
        if not exists(episode_id):
            raise ApiError(f'Video {filename} not found in buffer', status_code = 404)

        return episode_id

    def filename_for(self, episode_id: int) -> str | None:
        return next(
            (name for name, eid in self._state.video_to_episode.items() if eid == episode_id),
            None
        )

    def episode_length(self, episode_id: int) -> int:
        return int(self.buffer.meta_data['episode_lens'][episode_id].item())

    def _validate_timestep(self, episode_id: int, timestep: int):
        ep_len = self.episode_length(episode_id)
        if timestep < 0 or timestep >= ep_len:
            raise ApiError(f'Timestep {timestep} out of bounds for episode of length {ep_len}', status_code = 400)

    def task_keys(self) -> list[str]:
        return list(self._state.recap_config.get('tasks', {}).keys())

    def set_invalidated_flag(self, episode_id: int, value: bool):
        buf = self.buffer
        buf.store_meta_datapoint(episode_id, 'invalidated', bool(value))

        if 'invalidated_episode' in buf.meta_data:
            buf.store_meta_datapoint(episode_id, 'invalidated_episode', bool(value))

    # undo / redo

    def _capture_snapshot(self, episode_id: int) -> dict[str, Any]:
        buf = self.buffer
        fname = self.filename_for(episode_id)

        return dict(
            episode_id = episode_id,
            filename = fname,
            task_id = int(buf.meta_data['task_id'][episode_id].item()),
            fail = bool(buf.meta_data['fail'][episode_id].item()),
            task_completed = int(buf.meta_data['task_completed'][episode_id].item()),
            marked_timestep = int(buf.meta_data['marked_timestep'][episode_id].item()),
            invalidated = bool(buf.meta_data['invalidated'][episode_id].item()),
            is_expert_intervention = bool(buf.meta_data['is_expert_intervention'][episode_id].item()),
            instruction = self._state.video_to_instruction.get(fname, '') if fname else '',
            arrays = {k: buf.data[k][episode_id].copy() for k in SNAPSHOT_ARRAY_KEYS}
        )

    def _restore_snapshot(self, snap: dict[str, Any]):
        buf = self.buffer
        eid = snap['episode_id']

        buf.store_meta_datapoint(eid, 'task_id', tensor(snap['task_id']))

        for key in ('fail', 'task_completed', 'marked_timestep', 'is_expert_intervention'):
            buf.store_meta_datapoint(eid, key, snap[key])

        self.set_invalidated_flag(eid, snap['invalidated'])

        for key, arr in snap['arrays'].items():
            buf.data[key][eid] = arr

        if snap.get('filename'):
            self._state.video_to_instruction[snap['filename']] = snap.get('instruction', '')

        buf.flush()
        self._persist_episode(eid)

    def _push_undo(self, episode_id: int):
        self._state.undo_stack.append(self._capture_snapshot(episode_id))
        if len(self._state.undo_stack) > MAX_UNDO_HISTORY:
            self._state.undo_stack.pop(0)
        self._state.redo_stack.clear()

    def _apply_history(
        self,
        src_stack: list,
        dst_stack: list,
        empty_msg: str
    ) -> dict[str, Any]:
        if not src_stack:
            raise ApiError(empty_msg, status_code = 409)

        snap = src_stack.pop()
        dst_stack.append(self._capture_snapshot(snap['episode_id']))
        self._restore_snapshot(snap)

        return dict(
            status = 'ok',
            filename = snap['filename'],
            can_undo = bool(self._state.undo_stack),
            can_redo = bool(self._state.redo_stack)
        )

    def undo(self) -> dict[str, Any]:
        with self._state.store_lock:
            return self._apply_history(self._state.undo_stack, self._state.redo_stack, 'Nothing to undo')

    def redo(self) -> dict[str, Any]:
        with self._state.store_lock:
            return self._apply_history(self._state.redo_stack, self._state.undo_stack, 'Nothing to redo')

    # persistence to recap_labels.json & PiZeroSix ReplayBuffer

    def _persist_episode(
        self,
        episode_id: int,
        edited_action: tuple[int, list[float]] | None = None
    ):
        filename = self.filename_for(episode_id)
        source_dir = self._state.video_to_source_dir.get(filename) if filename else None

        if not filename or not exists(source_dir) or not source_dir.exists():
            return

        local_name = self._state.video_to_local_name.get(filename, filename)
        buf = self.buffer
        ep_len = self.episode_length(episode_id)
        keys = self.task_keys()

        task_idx = int(buf.meta_data['task_id'][episode_id].item())
        marked_t = int(buf.meta_data['marked_timestep'][episode_id].item())
        is_fail = bool(buf.meta_data['fail'][episode_id].item())

        if is_fail and 0 <= marked_t < ep_len:
            penalty = float(buf.data['reward'][episode_id, marked_t])
        else:
            penalty = float(self._state.recap_config.get('task_fail_penalty', -10.))

        ann_store = AnnotationStore(source_dir)
        existing = ann_store.load_all().get(local_name)
        edited_actions = dict(existing.edited_actions) if exists(existing) else {}

        if exists(edited_action):
            step_idx, act_vec = edited_action
            edited_actions[str(step_idx)] = [float(x) for x in act_vec]

        reward_mode = self._state.video_to_reward_mode.get(filename, 'sparse_time')
        expert_slice = np.asarray(buf.data['expert_segment'][episode_id, :ep_len], dtype = bool)

        ann = EpisodeAnnotation(
            task_id = keys[task_idx] if 0 <= task_idx < len(keys) else None,
            instruction = self._state.video_to_instruction.get(filename, ''),
            task_completed = int(buf.meta_data['task_completed'][episode_id].item()),
            marked_timestep = marked_t,
            fail = is_fail,
            penalty = penalty,
            reward_mode = 'native_dense' if reward_mode == 'native_dense' else 'sparse_time',
            expert_segments = mask_to_segments(expert_slice),
            edited_actions = edited_actions,
            invalidated = bool(buf.meta_data['invalidated'][episode_id].item())
        )

        try:
            ann_store.upsert(local_name, ann)

            if is_replay_buffer_dir(source_dir):
                max_lens = {
                    k: int(v.get('max_episode_length', 200))
                    for k, v in self._state.recap_config.get('tasks', {}).items()
                    if isinstance(v, dict)
                }
                sync_annotations_to_buffer(
                    source_dir,
                    task_names = keys,
                    task_max_lengths = max_lens
                )
        except Exception:
            logger.exception('failed to persist annotation for %s', filename)

    # queries

    def video_infos(self) -> list[dict]:
        if not self.has_data:
            return []

        infos = []

        for filename, ep_id in self._state.video_to_episode.items():
            encoded = quote(filename, safe = '')
            views = self._state.video_to_views.get(filename, [])
            num_views = len(views) if views else int(self._state.num_views)

            infos.append(dict(
                filename = filename,
                url = f'/videos/{encoded}',
                view_urls = [f'/videos/{encoded}/view/{v}' for v in range(num_views)],
                frames = self.episode_length(ep_id),
                num_views = num_views,
                instruction = self._state.video_to_instruction.get(filename, ''),
                uncertainty = self._state.video_to_uncertainty.get(filename),
                reward_mode = self._state.video_to_reward_mode.get(filename, 'sparse_time')
            ))

        return infos

    def all_labels(self) -> dict[str, dict]:
        if not self.has_data:
            return {}

        buf = self.buffer
        keys = self.task_keys()
        result = {}

        for filename, eid in self._state.video_to_episode.items():
            ep_len = self.episode_length(eid)
            task_idx = int(buf.meta_data['task_id'][eid].item())
            expert_list = [bool(x) for x in buf.data['expert_segment'][eid].tolist()]

            result[filename] = dict(
                episode_len = ep_len,
                task_completed = int(buf.meta_data['task_completed'][eid].item()),
                marked_timestep = int(buf.meta_data['marked_timestep'][eid].item()),
                fail = bool(buf.meta_data['fail'][eid].item()),
                task_id = keys[task_idx] if 0 <= task_idx < len(keys) else None,
                instruction = self._state.video_to_instruction.get(filename, ''),
                reward_mode = self._state.video_to_reward_mode.get(filename, 'sparse_time'),
                uncertainty = self._state.video_to_uncertainty.get(filename),
                returns = nan_to_none(buf.data['returns'][eid].tolist()),
                value = nan_to_none(buf.data['value'][eid].tolist()),
                advantages = nan_to_none(buf.data['advantages'][eid].tolist()),
                advantage_quantiles = nan_to_none(buf.data['advantage_quantiles'][eid].tolist()),
                is_expert_intervention = bool(buf.meta_data['is_expert_intervention'][eid].item()),
                expert_segment = expert_list,
                expert_segments = mask_to_segments(np.asarray(expert_list[:ep_len], dtype = bool)),
                invalidated = bool(buf.meta_data['invalidated'][eid].item())
            )

        return result

    # mutations

    def label(
        self,
        episode_id: int,
        timestep: int,
        success: bool,
        penalty: float,
        reward_mode: str | None = None
    ) -> list[float | None]:
        with self._state.store_lock:
            buf = self.buffer
            self._validate_timestep(episode_id, timestep)
            self._push_undo(episode_id)

            filename = self.filename_for(episode_id)
            if exists(reward_mode) and filename:
                self._state.video_to_reward_mode[filename] = reward_mode

            active_mode = self._state.video_to_reward_mode.get(filename, 'sparse_time') if filename else 'sparse_time'
            if active_mode == 'sparse_time':
                buf.data['reward'][episode_id] = 0.
                term_rew = 0. if success else float(penalty)
                buf.store_datapoint(episode_id, timestep, 'reward', tensor(term_rew, dtype = tensor(0.).dtype))

            buf.store_meta_datapoint(episode_id, 'fail', not success)
            buf.store_meta_datapoint(episode_id, 'task_completed', 1 if success else 0)
            buf.store_meta_datapoint(episode_id, 'marked_timestep', timestep)

            self._clear_derived(episode_id)
            returns = self._write_returns(episode_id, timestep)

            buf.flush()
            self._persist_episode(episode_id)
            return returns

    def reset(self, episode_id: int):
        with self._state.store_lock:
            buf = self.buffer
            self._push_undo(episode_id)

            buf.store_meta_datapoint(episode_id, 'fail', False)
            buf.store_meta_datapoint(episode_id, 'task_completed', -1)
            buf.store_meta_datapoint(episode_id, 'marked_timestep', -1)
            buf.store_meta_datapoint(episode_id, 'task_id', tensor(-1))
            buf.store_meta_datapoint(episode_id, 'is_expert_intervention', False)

            buf.data['reward'][episode_id] = 0.
            buf.data['returns'][episode_id] = float('nan')
            buf.data['expert_segment'][episode_id] = False

            self._clear_derived(episode_id)
            buf.flush()
            self._persist_episode(episode_id)

    def mark_intervention(
        self,
        episode_id: int,
        timestep: int,
        start_timestep: int | None = None
    ) -> dict:
        start_t = 0 if not exists(start_timestep) else min(start_timestep, timestep)
        return self.set_intervention_segment(episode_id, start_t, max(start_t, timestep), value = True)

    def set_intervention_segment(
        self,
        episode_id: int,
        start_timestep: int,
        end_timestep: int,
        value: bool = True
    ) -> dict:
        with self._state.store_lock:
            buf = self.buffer
            self._validate_timestep(episode_id, start_timestep)
            self._validate_timestep(episode_id, end_timestep)
            self._push_undo(episode_id)

            lo = min(start_timestep, end_timestep)
            hi = max(start_timestep, end_timestep)

            mask = buf.data['expert_segment'][episode_id].copy()
            mask[lo : hi + 1] = bool(value)
            buf.data['expert_segment'][episode_id] = mask

            has_any = bool(mask.any())
            buf.store_meta_datapoint(episode_id, 'is_expert_intervention', has_any)

            if value:
                quantiles = buf.data['advantage_quantiles'][episode_id].copy()
                quantiles[lo : hi + 1] = 1.
                buf.data['advantage_quantiles'][episode_id] = quantiles
            else:
                self._recompute_quantiles_internal()

            buf.flush()
            self._persist_episode(episode_id)

            ep_len = self.episode_length(episode_id)
            expert_slice = np.asarray(buf.data['expert_segment'][episode_id, :ep_len], dtype = bool)

            return dict(
                is_expert_intervention = has_any,
                expert_segment = [bool(x) for x in buf.data['expert_segment'][episode_id].tolist()],
                expert_segments = mask_to_segments(expert_slice),
                advantage_quantiles = nan_to_none(buf.data['advantage_quantiles'][episode_id].tolist())
            )

    def clear_intervention(self, episode_id: int) -> dict:
        with self._state.store_lock:
            buf = self.buffer
            self._push_undo(episode_id)

            buf.store_meta_datapoint(episode_id, 'is_expert_intervention', False)
            buf.data['expert_segment'][episode_id] = False
            self._recompute_quantiles_internal()

            buf.flush()
            self._persist_episode(episode_id)

            return dict(
                expert_segment = [bool(x) for x in buf.data['expert_segment'][episode_id].tolist()],
                expert_segments = [],
                advantage_quantiles = nan_to_none(buf.data['advantage_quantiles'][episode_id].tolist())
            )

    def assign_task(self, episode_id: int, task_key: str):
        with self._state.store_lock:
            keys = self.task_keys()
            if task_key not in keys:
                raise ApiError(f'Task {task_key} not found in config', status_code = 404)

            self._push_undo(episode_id)
            self.buffer.store_meta_datapoint(episode_id, 'task_id', tensor(keys.index(task_key)))

            fname = self.filename_for(episode_id)
            if fname and not self._state.video_to_instruction.get(fname):
                tcfg = self._state.recap_config.get('tasks', {}).get(task_key, {})
                instruction = str(tcfg.get('instruction') or task_key.replace('_', ' '))
                self._set_instruction_tokens(episode_id, fname, instruction)

            self.buffer.flush()
            self._persist_episode(episode_id)

    def set_instruction(self, episode_id: int, instruction: str) -> str:
        with self._state.store_lock:
            fname = self.filename_for(episode_id)
            if not fname:
                raise ApiError('Episode not found', status_code = 404)

            self._push_undo(episode_id)
            self._set_instruction_tokens(episode_id, fname, instruction)
            self.buffer.flush()
            self._persist_episode(episode_id)
            return instruction

    def _set_instruction_tokens(self, episode_id: int, filename: str, instruction: str):
        self._state.video_to_instruction[filename] = instruction
        buf = self.buffer

        if 'text' in buf.data:
            _, _, max_text_len = buf.data['text'].shape
            tok = SimpleInstructionTokenizer(vocab_size = self._state.schema.vocab_size, max_len = int(max_text_len))
            ep_len = self.episode_length(episode_id)
            buf.data['text'][episode_id, :ep_len] = tok.encode(instruction)[None, :]

    # actions

    def get_action(self, episode_id: int, timestep: int, chunk_offset: int = 0) -> list[float]:
        self._validate_timestep(episode_id, timestep)
        offset = max(0, min(chunk_offset, self.ACTION_HORIZON - 1))
        return [float(x) for x in self.buffer.data['actions'][episode_id, timestep, offset].tolist()]

    def get_action_chunk(self, episode_id: int, timestep: int) -> list[list[float]]:
        self._validate_timestep(episode_id, timestep)
        return self.buffer.data['actions'][episode_id, timestep].astype(float).tolist()

    def set_action(
        self,
        episode_id: int,
        timestep: int,
        action: list[float],
        chunk_offset: int = 0
    ):
        with self._state.store_lock:
            buf = self.buffer
            self._validate_timestep(episode_id, timestep)

            if len(action) != self.ACTION_DIM:
                raise ApiError(f'Invalid action dimension. Expected {self.ACTION_DIM}, got {len(action)}')

            if any(not np.isfinite(val) for val in action):
                raise ApiError('Action values must be finite numbers')

            offset = max(0, min(chunk_offset, self.ACTION_HORIZON - 1))
            self._push_undo(episode_id)

            buf.data['actions'][episode_id, timestep, offset] = np.asarray(action, dtype = np.float32)
            buf.data['expert_segment'][episode_id, timestep] = True
            buf.store_meta_datapoint(episode_id, 'is_expert_intervention', True)
            buf.data['advantage_quantiles'][episode_id, timestep] = 1.

            buf.flush()
            self._persist_episode(episode_id, edited_action = (timestep, action) if offset == 0 else None)

    # returns, quantiles & invalidation

    def effective_rewards(self, episode_id: int, num_frames: int | None = None) -> np.ndarray:
        buf = self.buffer
        ep_len = self.episode_length(episode_id)
        marked_t = int(buf.meta_data['marked_timestep'][episode_id].item())

        if exists(num_frames):
            active_len = num_frames
        elif marked_t >= 0:
            active_len = min(marked_t + 1, ep_len)
        else:
            active_len = ep_len

        fname = self.filename_for(episode_id)
        mode = self._state.video_to_reward_mode.get(fname, 'sparse_time') if fname else 'sparse_time'

        if mode == 'native_dense' or marked_t < 0:
            return np.asarray(buf.data['reward'][episode_id, :active_len], dtype = np.float32)

        is_fail = bool(buf.meta_data['fail'][episode_id].item())
        terminal_penalty = float(buf.data['reward'][episode_id, marked_t]) if is_fail else 0.

        return compute_sparse_time_rewards(
            marked_timestep = min(marked_t, active_len - 1),
            episode_length = active_len,
            success = not is_fail,
            fail_penalty = terminal_penalty,
            max_duration = max(1e-6, self._max_duration(episode_id))
        )

    def recalculate_returns(self, episode_id: int) -> list[float | None]:
        with self._state.store_lock:
            buf = self.buffer
            if int(buf.meta_data['task_completed'][episode_id].item()) == -1:
                raise ApiError('Episode is not labelled yet — mark Success or Failure first', status_code = 409)

            marked_t = int(buf.meta_data['marked_timestep'][episode_id].item())
            returns = self._write_returns(episode_id, marked_t)
            self._clear_derived(episode_id)
            buf.flush()
            return returns

    def _recompute_quantiles_internal(self) -> np.ndarray:
        buf = self.buffer
        n = len(buf)

        quantiles = compute_advantage_quantiles(
            buf.data['advantages'][:n],
            expert_mask = buf.data['expert_segment'][:n],
            task_ids = buf.meta_data['task_id'][:n] if 'task_id' in buf.meta_data else None,
            invalidated_mask = buf.meta_data['invalidated'][:n] if 'invalidated' in buf.meta_data else None
        )

        buf.data['advantage_quantiles'][:n] = quantiles
        return quantiles

    def compute_advantage_quantiles(self, require_advantages: bool = True) -> int:
        with self._state.store_lock:
            buf = self.buffer
            n = len(buf)

            no_advs = np.isnan(buf.data['advantages'][:n]).all()
            no_expert = not buf.data['expert_segment'][:n].any()
            if require_advantages and no_advs and no_expert:
                raise ApiError('No advantages calculated yet', status_code = 409)

            quantiles = self._recompute_quantiles_internal()
            buf.flush()
            return int(np.sum(~np.isnan(quantiles)))

    def advantage_stats(self, quantile: float = 0.5) -> dict[str, Any]:
        with self._state.store_lock:
            buf = self.buffer
            slices = [
                buf.data['advantages'][i, : self.episode_length(i)]
                for i in range(len(buf))
                if not bool(buf.meta_data['invalidated'][i].item())
            ]

        try:
            return calculate_advantage_stats_vectorized(slices, quantile = quantile)
        except ValueError:
            return dict(count = 0, histogram = dict(counts = [], edges = []))

    def invalidate(self, episode_id: int, cutoff: float) -> bool:
        with self._state.store_lock:
            buf = self.buffer
            advs = buf.data['advantages'][episode_id]
            valid = ~np.isnan(advs)

            if not valid.any():
                raise ApiError('No advantages calculated for this episode yet', status_code = 409)

            self._push_undo(episode_id)
            is_invalid = bool((advs[valid] <= cutoff).any())
            self.set_invalidated_flag(episode_id, is_invalid)
            self._recompute_quantiles_internal()

            buf.flush()
            self._persist_episode(episode_id)
            return is_invalid

    def export_arrays(self) -> tuple[dict, dict]:
        buf = self.buffer
        data = {k: buf.data[k][:] for k in buf.data}
        meta = {k: buf.meta_data[k][:] for k in buf.meta_data}
        return data, meta

    def _max_duration(self, episode_id: int) -> float:
        task_idx = int(self.buffer.meta_data['task_id'][episode_id].item())
        keys = self.task_keys()

        if 0 <= task_idx < len(keys):
            return float(self._state.recap_config['tasks'][keys[task_idx]].get('max_episode_length', 1.))

        return float(max(self.episode_length(episode_id), 1))

    def _clear_derived(self, episode_id: int):
        buf = self.buffer
        buf.data['value'][episode_id] = float('nan')
        buf.data['advantages'][episode_id] = float('nan')
        buf.data['advantage_quantiles'][episode_id] = np.where(buf.data['expert_segment'][episode_id], 1., float('nan'))
        self.set_invalidated_flag(episode_id, False)

    def _write_returns(self, episode_id: int, marked_timestep: int) -> list[float | None]:
        buf = self.buffer
        _, max_timesteps = buf.data['returns'].shape
        end_t = min(marked_timestep + 1, max_timesteps)

        fname = self.filename_for(episode_id)
        is_dense = fname and self._state.video_to_reward_mode.get(fname) == 'native_dense'
        gamma = 0.99 if is_dense else 1.

        eff_rewards = self.effective_rewards(episode_id, num_frames = end_t)
        computed = compute_mc_returns(eff_rewards, marked_timestep = end_t - 1, gamma = gamma)

        returns = np.full((max_timesteps,), np.nan, dtype = np.float32)
        returns[:end_t] = computed
        buf.data['returns'][episode_id] = returns

        return nan_to_none(returns.tolist())

store = EpisodeStore(app_state)
