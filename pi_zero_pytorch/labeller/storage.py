from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
import threading
import uuid
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
from torch import from_numpy, tensor
from memmap_replay_buffer import ReplayBuffer

from pi_zero_pytorch.recap.adapters import (
    adapter_registry,
    ensure_preview_videos,
    format_action_chunks,
    format_proprio,
    format_text_tokens,
    merge_expert_mask,
    read_episode_frames_uint8
)
from pi_zero_pytorch.recap.ops import (
    SimpleInstructionTokenizer,
    compute_mc_returns,
    compute_sparse_time_rewards
)
from pi_zero_pytorch.recap.schema import DataSchema, exists

from .errors import ApiError
from .state import AppState

logger = logging.getLogger(__name__)

# path & video helpers

def safe_child_path(base: Path, *parts: str) -> Path:
    resolved_base = base.resolve()

    for part in parts:
        invalid = (
            not part
            or '\x00' in part
            or part in ('.', '..')
            or '/' in part
            or '\\' in part
        )
        if invalid:
            raise ApiError(f'Invalid path component: {part!r}', status_code = 400)

    candidate = resolved_base.joinpath(*parts).resolve()

    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise ApiError('Path escapes allowed directory', status_code = 400) from exc

    return candidate

def frame_cache_key(video_path: Path) -> str:
    resolved = video_path.resolve()

    try:
        st = resolved.stat()
        fingerprint = f'{resolved}:{st.st_mtime_ns}:{st.st_size}'
    except OSError:
        fingerprint = str(resolved)

    digest = hashlib.sha256(fingerprint.encode('utf-8')).hexdigest()[:12]
    stem = ''.join(ch if ch.isalnum() or ch in ('-', '_', '.') else '_' for ch in video_path.stem)
    return f'{stem}_{digest}'

def get_frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0

    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(0, length)

def extract_frames(
    video_path: Path,
    cache_path: Path,
    lock: threading.Lock | None = None
):
    guard = lock if exists(lock) else nullcontext()

    with guard:
        marker = cache_path / '.complete'
        if marker.exists() and any(cache_path.glob('*.jpg')):
            return

        cache_path.parent.mkdir(parents = True, exist_ok = True)
        staging = cache_path.parent / f'.staging_{cache_path.name}_{uuid.uuid4().hex[:8]}'
        staging.mkdir(parents = True, exist_ok = True)

        try:
            try:
                subprocess.run(
                    [
                        'ffmpeg', '-i', str(video_path),
                        '-vf', 'scale=min(480\\,iw):-2',
                        '-q:v', '5',
                        str(staging / 'frame_%04d.jpg'),
                        '-hide_banner', '-loglevel', 'warning'
                    ],
                    check = True,
                    capture_output = True
                )
                ok = any(staging.glob('*.jpg'))
            except Exception:
                ok = False

            if not ok:
                cap = cv2.VideoCapture(str(video_path))
                idx = 0

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_height, frame_width, _ = frame.shape
                    if frame_width > 480:
                        target_height = max(2, int(round(frame_height * (480. / frame_width))) // 2 * 2)
                        frame = cv2.resize(frame, (480, target_height), interpolation = cv2.INTER_AREA)

                    cv2.imwrite(str(staging / f'frame_{idx:04d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    idx += 1

                cap.release()

            if any(staging.glob('*.jpg')):
                (staging / '.complete').touch()
                shutil.rmtree(cache_path, ignore_errors = True)
                staging.replace(cache_path)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors = True)

def get_video_path(state: AppState, filename: str) -> Path | None:
    if filename in state.video_to_path:
        return state.video_to_path[filename]

    if filename in state.video_to_views and state.video_to_views[filename]:
        return state.video_to_views[filename][0]

    if not filename or any(s in filename for s in ('/', '\\', '..')):
        return None

    for root in (*state.video_dirs, state.data_dir):
        cand = root / filename
        if cand.exists():
            return cand

    return None

# replay buffer hydration

def start_buffer_hydration(state: AppState, dirs: list[Path]):
    gen = state.conversion_status.get('generation', 0) + 1
    state.video_dirs = list(dirs)
    state.conversion_status.update(
        is_converting = True,
        progress = 0,
        total = 0,
        current_video = '',
        error = None,
        generation = gen
    )
    state.broadcast_event('conversion_update', status = dict(state.conversion_status))
    threading.Thread(
        target = init_replay_buffer,
        args = (state, list(dirs), gen),
        daemon = True
    ).start()

def _reset_state_mappings(state: AppState):
    mappings = (
        state.video_to_episode,
        state.video_to_path,
        state.video_to_views,
        state.video_to_proprio,
        state.video_to_source_dir,
        state.video_to_local_name,
        state.video_to_instruction,
        state.video_to_reward_mode,
        state.video_to_uncertainty,
        state.viewpoints
    )
    for mapping in mappings:
        mapping.clear()

    state.undo_stack.clear()
    state.redo_stack.clear()
    state.replay_buffer = None
    state.schema = DataSchema()

def _slice_precomputed(arr: np.ndarray | None, length: int) -> np.ndarray:
    if exists(arr) and len(arr) >= length:
        return arr[:length].astype(np.float32)
    return np.full((length,), np.nan, dtype = np.float32)

def init_replay_buffer(
    state: AppState,
    video_dirs: list[Path] | Path,
    expected_generation: int | None = None
):
    with state.conversion_lock:
        if exists(expected_generation) and state.conversion_status.get('generation') != expected_generation:
            return

        with state.store_lock:
            _reset_state_mappings(state)
        state.conversion_status.update(
            is_converting = True,
            progress = 0,
            total = 0,
            current_video = '',
            error = None
        )
        state.broadcast_event('conversion_update', status = dict(state.conversion_status))

        try:
            if state.buffer_dir.exists():
                shutil.rmtree(state.buffer_dir)
            state.buffer_dir.mkdir(parents = True, exist_ok = True)

            dirs = [video_dirs] if isinstance(video_dirs, Path) else list(video_dirs)
            bundle = adapter_registry.load_paths([Path(d) for d in dirs])
            if not bundle.episodes:
                return

            schema = bundle.schema
            state.schema = schema
            state.num_views = schema.num_views
            state.viewpoints = dict(bundle.viewpoints)

            longest = max(ep.num_frames for ep in bundle.episodes)
            max_frames = max(1, min(longest, 36)) if state.fast_mock else longest

            task_keys = list(state.recap_config.get('tasks', {}).keys())
            tokenizer = SimpleInstructionTokenizer(vocab_size = schema.vocab_size, max_len = schema.max_text_len)
            internal_dim = schema.proprio_dim if schema.proprio_dim > 0 else 32

            fields = dict(
                images              = ('uint8', (schema.channels, schema.num_views, schema.image_height, schema.image_width)),
                text                = ('int', (schema.max_text_len,)),
                internal            = ('float', (internal_dim,)),
                actions             = ('float', (schema.action_horizon, schema.action_dim)),
                actions_last_step   = ('float', (schema.action_horizon, schema.action_dim)),
                reward              = 'float',
                terminated          = 'bool',
                returns             = ('float', (), float('nan')),
                value               = ('float', (), float('nan')),
                advantages          = ('float', (), float('nan')),
                advantage_quantiles = ('float', (), float('nan')),
                expert_segment      = 'bool'
            )
            if schema.proprio_dim > 0:
                fields['proprio'] = ('float', (schema.proprio_dim,))

            meta_fields = dict(
                task_id                = ('int', (), -1),
                fail                   = 'bool',
                task_completed         = ('int', (), -1),
                marked_timestep        = ('int', (), -1),
                invalidated            = 'bool',
                invalidated_episode    = 'bool',
                recap_step             = ('int', (), -1),
                is_expert_intervention = 'bool'
            )

            state.replay_buffer = ReplayBuffer(
                str(state.buffer_dir),
                max_episodes = len(bundle.episodes),
                max_timesteps = max_frames,
                meta_fields = meta_fields,
                fields = fields
            )

            state.conversion_status['total'] = len(bundle.episodes)

            for ep_idx, ep in enumerate(bundle.episodes):
                state.conversion_status.update(
                    current_video = ep.name,
                    progress = ep_idx
                )
                state.broadcast_event('conversion_update', status = dict(state.conversion_status))

                views = ep.view_paths
                if not views and exists(ep.images_loader):
                    views = ensure_preview_videos(ep, state.cache_dir)

                state.video_to_episode[ep.name] = ep_idx
                state.video_to_source_dir[ep.name] = ep.source_dir
                state.video_to_local_name[ep.name] = ep.local_name
                state.video_to_views[ep.name] = views

                if views:
                    state.video_to_path[ep.name] = views[0]
                    for v_idx, vp in enumerate(views):
                        state.video_to_path[vp.name] = vp
                        state.video_to_path[f'{ep.name}.{v_idx}{vp.suffix}'] = vp

                if exists(ep.proprio) and ep.proprio.size > 0:
                    state.video_to_proprio[ep.name] = ep.proprio.tolist()

                ann = ep.annotation
                ep_task = (ann.task_id if exists(ann) and ann.task_id else ep.task_id)
                task_idx = task_keys.index(ep_task) if ep_task in task_keys else -1
                task_cfg = state.recap_config.get('tasks', {}).get(ep_task, {}) if ep_task else {}

                ann_inst = ann.instruction if (exists(ann) and ann.instruction) else ''
                instruction = ann_inst or ep.instruction or str(task_cfg.get('instruction', ''))

                if exists(ann):
                    reward_mode = ann.reward_mode
                elif exists(ep.rewards) and len(ep.rewards) > 0 and task_cfg.get('reward_mode') == 'native_dense':
                    reward_mode = 'native_dense'
                else:
                    reward_mode = 'sparse_time'

                state.video_to_instruction[ep.name] = instruction
                state.video_to_reward_mode[ep.name] = reward_mode

                if state.fast_mock:
                    ep_len = min(ep.num_frames, max_frames)
                    img_shape = (ep_len, schema.channels, schema.num_views, schema.image_height, schema.image_width)
                    imgs = np.random.randint(0, 256, img_shape, dtype = np.uint8)
                else:
                    imgs = read_episode_frames_uint8(ep, schema.num_views, schema.image_height, schema.image_width)
                    raw_len, *_ = imgs.shape
                    ep_len = min(raw_len, max_frames)
                    imgs = imgs[:ep_len]

                acts = format_action_chunks(
                    ep.actions,
                    ep_len,
                    schema.action_horizon,
                    schema.action_dim,
                    edited_actions = ann.edited_actions if exists(ann) else None
                )
                prop = format_proprio(ep.proprio, ep_len, internal_dim)
                tok_arr = format_text_tokens(ep.text_tokens, instruction, ep_len, schema.max_text_len, tokenizer)
                expert_arr = merge_expert_mask(ep.expert_mask, ann, ep_len)

                use_dense = exists(ep.rewards) and len(ep.rewards) >= ep_len and reward_mode == 'native_dense'
                base_rew = ep.rewards[:ep_len].astype(np.float32) if use_dense else np.zeros((ep_len,), dtype = np.float32)

                ret_arr = _slice_precomputed(ep.precomputed_returns, ep_len)
                val_arr = _slice_precomputed(ep.precomputed_value, ep_len)
                adv_arr = _slice_precomputed(ep.precomputed_advantages, ep_len)
                q_arr = _slice_precomputed(ep.precomputed_quantiles, ep_len)

                meta_tc = -1
                meta_mt = -1
                meta_fail = False
                meta_inv = bool(ann.invalidated) if exists(ann) else False

                if exists(ann) and ann.task_completed != -1 and ann.marked_timestep >= 0:
                    meta_tc = int(ann.task_completed)
                    meta_mt = min(int(ann.marked_timestep), ep_len - 1)
                    meta_fail = bool(ann.fail)

                    if reward_mode == 'sparse_time':
                        base_rew[:] = 0.
                        base_rew[meta_mt] = 0. if meta_tc == 1 else float(ann.penalty)
                        max_dur = float(task_cfg.get('max_episode_length', max(ep_len, 1)))
                        eff_rew = compute_sparse_time_rewards(
                            marked_timestep = meta_mt,
                            episode_length = ep_len,
                            success = (meta_tc == 1),
                            fail_penalty = float(ann.penalty),
                            max_duration = max_dur
                        )
                        ret_arr = compute_mc_returns(eff_rew, marked_timestep = meta_mt, gamma = 1.)
                    else:
                        ret_arr = compute_mc_returns(base_rew, marked_timestep = meta_mt, gamma = 0.99)

                if expert_arr.any():
                    q_arr = np.where(expert_arr, 1., q_arr)

                with state.replay_buffer.one_episode(
                    task_id = tensor(task_idx),
                    fail = meta_fail,
                    task_completed = meta_tc,
                    marked_timestep = meta_mt,
                    invalidated = meta_inv,
                    invalidated_episode = meta_inv,
                    is_expert_intervention = bool(expert_arr.any())
                ):
                    prev_act = np.zeros((schema.action_horizon, schema.action_dim), dtype = np.float32)

                    for t in range(ep_len):
                        row = dict(
                            images = from_numpy(imgs[t]),
                            text = from_numpy(tok_arr[t]),
                            internal = from_numpy(prop[t]),
                            actions = from_numpy(acts[t]),
                            actions_last_step = from_numpy(prev_act.copy()),
                            reward = float(base_rew[t]),
                            terminated = (t == ep_len - 1),
                            returns = float(ret_arr[t]),
                            value = float(val_arr[t]),
                            advantages = float(adv_arr[t]),
                            advantage_quantiles = float(q_arr[t]),
                            expert_segment = bool(expert_arr[t])
                        )
                        if schema.proprio_dim > 0:
                            row['proprio'] = from_numpy(prop[t, : schema.proprio_dim])

                        state.replay_buffer.store(**row)
                        prev_act = acts[t]

            state.replay_buffer.flush()
        except Exception as exc:
            state.conversion_status['error'] = str(exc)
            logger.exception('init_replay_buffer failed')
        finally:
            state.conversion_status['is_converting'] = False
            state.conversion_status['progress'] = len(state.video_to_episode) if exists(state.replay_buffer) else 0
            state.broadcast_event('conversion_update', status = dict(state.conversion_status))
