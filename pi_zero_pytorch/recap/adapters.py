from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from torch import from_numpy, tensor
from memmap_replay_buffer import ReplayBuffer

from .env import write_h264_video
from .ops import (
    NormStats,
    compute_mc_returns,
    compute_sparse_time_rewards,
    load_instruction_tokenizer
)
from .schema import AnnotationStore, DataSchema, EpisodeAnnotation, default, exists, read_json

logger = logging.getLogger(__name__)

# constants

VIDEO_EXTENSIONS = ('.mp4', '.webm', '.avi', '.mov')

PROPRIO_KEYS = ('proprio', 'joint_state', 'qpos', 'robot_state', 'state', 'observation.state', 'internal')
ACTION_KEYS = ('actions', 'action')
REWARD_KEYS = ('rewards', 'reward')
TERMINATED_KEYS = ('terminated', 'dones', 'done')
EXPERT_KEYS = ('expert_mask', 'expert_segment', 'intervention', 'is_intervention')
TEXT_KEYS = ('text', 'token_ids')

META_JSON_NAMES = {
    'viewpoints.json',
    'recap_labels.json',
    'recap_config.json',
    'batch_metrics.json',
    'metrics.json'
}

KNOWN_VIEW_TOKENS = {
    'overhead', 'top', 'front', 'back', 'side', 'left', 'right',
    'wrist', 'wrist_cam', 'left_wrist', 'right_wrist', 'cam_high', 'cam_low',
    'cam_left_wrist', 'cam_right_wrist', 'ego', 'third_person', 'main', 'main_view',
    'flipped_view', 'cam0', 'cam1', 'cam2', 'cam3', 'view0', 'view1', 'view2', 'view3'
}

# data structures

@dataclass
class LoadedEpisode:
    name: str
    local_name: str
    source_dir: Path
    num_frames: int
    view_paths: list[Path] = field(default_factory = list)
    view_names: list[str] = field(default_factory = list)
    images_loader: Callable[[], np.ndarray] | None = None
    proprio: np.ndarray | None = None
    actions: np.ndarray | None = None
    rewards: np.ndarray | None = None
    terminated: np.ndarray | None = None
    text_tokens: np.ndarray | None = None
    instruction: str = ''
    task_id: str | None = None
    expert_mask: np.ndarray | None = None
    annotation: EpisodeAnnotation | None = None
    precomputed_returns: np.ndarray | None = None
    precomputed_value: np.ndarray | None = None
    precomputed_advantages: np.ndarray | None = None
    precomputed_quantiles: np.ndarray | None = None
    action_names: list[str] = field(default_factory = list)
    proprio_names: list[str] = field(default_factory = list)
    source_format: str = 'video_folder'

@dataclass
class DatasetBundle:
    episodes: list[LoadedEpisode]
    schema: DataSchema
    viewpoints: dict[str, str] = field(default_factory = dict)
    source_paths: list[Path] = field(default_factory = list)

# helpers

def is_replay_buffer_dir(folder: Path) -> bool:
    return folder.is_dir() and (
        (folder / 'metadata.pkl').exists() or (folder / 'metadata.json').exists()
    )

def parse_episode_and_view(filename: str) -> tuple[str, str]:
    stem = filename.rsplit('.', 1)[0]
    parts = stem.rsplit('.', 1)

    if len(parts) == 2 and (parts[1].isdigit() or parts[1].lower() in KNOWN_VIEW_TOKENS):
        return parts[0], parts[1]

    return stem, '0'

def _view_sort_key(token: str) -> tuple[int, int, str]:
    if token.isdigit():
        return (0, int(token), token)
    return (1, 0, token.lower())

def get_video_info(video_path: Path) -> tuple[int, int, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0, 0, 0

    frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    ret, frame = cap.read()
    cap.release()

    if not ret or not exists(frame):
        return frame_count, 0, 0, 0

    frame_height, frame_width, channels = frame.shape
    return max(frame_count, 1), int(frame_height), int(frame_width), int(channels)

def _to_uint8_rgb(images: np.ndarray) -> np.ndarray:
    arr = np.asarray(images)
    if arr.dtype == np.uint8:
        return arr

    arr_f = arr.astype(np.float32)
    min_v = float(np.nanmin(arr_f)) if arr_f.size else 0.
    max_v = float(np.nanmax(arr_f)) if arr_f.size else 1.

    if max_v <= 1.5 and min_v >= -0.05:
        arr_f = np.clip(arr_f, 0., 1.) * 255.
    elif max_v <= 1.5 and min_v >= -1.5:
        arr_f = np.clip((arr_f + 1.) * 0.5, 0., 1.) * 255.
    elif max_v > 255. or min_v < 0.:
        arr_f = np.clip((arr_f - min_v) / max(1e-6, max_v - min_v), 0., 1.) * 255.

    return np.clip(arr_f, 0., 255.).astype(np.uint8)

def _first_present(mapping, keys):
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None

def _extract_npz_fields(npz_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}

    with np.load(npz_path, allow_pickle = True) as data:
        keys = set(data.files)

        raw_prop = _first_present({k: data[k] for k in PROPRIO_KEYS if k in keys}, PROPRIO_KEYS)
        if exists(raw_prop):
            arr = np.asarray(raw_prop, dtype = np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim >= 2:
                out['proprio'] = arr.reshape(arr.shape[0], -1)

        raw_act = _first_present({k: data[k] for k in ACTION_KEYS if k in keys}, ACTION_KEYS)
        if exists(raw_act):
            arr = np.asarray(raw_act, dtype = np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim >= 2:
                out['actions'] = arr

        scalar_specs = (
            ('rewards', REWARD_KEYS, np.float32, True),
            ('terminated', TERMINATED_KEYS, bool, True),
            ('expert_mask', EXPERT_KEYS, bool, True),
            ('text_tokens', TEXT_KEYS, np.int64, False)
        )

        for out_key, cand_keys, dtype, flatten in scalar_specs:
            for k in cand_keys:
                if k in keys:
                    arr = np.asarray(data[k], dtype = dtype)
                    out[out_key] = arr.reshape(-1) if flatten else arr
                    break

    return out

# dataset adapters

class DatasetAdapter(ABC):
    name: str = 'base'

    @abstractmethod
    def can_load(self, path: Path) -> bool: ...

    @abstractmethod
    def load(self, path: Path) -> list[LoadedEpisode]: ...

class VideoFolderAdapter(DatasetAdapter):
    name = 'video_folder'

    def can_load(self, path: Path) -> bool:
        if not path.is_dir():
            return False

        return any(
            p.stat().st_size > 0
            for ext in VIDEO_EXTENSIONS
            for p in path.rglob(f'*{ext}')
        )

    def load(self, path: Path) -> list[LoadedEpisode]:
        ep_views: dict[str, dict[str, Path]] = {}
        ep_dirs: dict[str, Path] = {}

        for ext in VIDEO_EXTENSIONS:
            for vf in sorted(path.rglob(f'*{ext}')):
                if vf.stat().st_size == 0:
                    continue

                ep_name, view_token = parse_episode_and_view(vf.name)
                ep_views.setdefault(ep_name, {})[view_token] = vf
                ep_dirs.setdefault(ep_name, vf.parent)

        if not ep_views:
            return []

        vp_data = read_json(path / 'viewpoints.json', {}) or {}
        vp_map = vp_data.get('viewpoints', {})

        npz_map = {
            (f.stem[:-6] if f.stem.endswith('.state') else f.stem): f
            for f in sorted(path.rglob('*.npz'))
        }
        json_map = {
            f.stem: f
            for f in sorted(path.rglob('*.json'))
            if f.name not in META_JSON_NAMES
        }

        ann_cache: dict[Path, dict[str, EpisodeAnnotation]] = {}
        episodes: list[LoadedEpisode] = []

        for ep_name in sorted(ep_views):
            vmap = ep_views[ep_name]
            tokens = sorted(vmap, key = _view_sort_key)
            ordered_paths = [vmap[t] for t in tokens]

            view_names = [
                vp_map.get(str(i), vp_map.get(t, f'view_{t}' if t.isdigit() else t))
                for i, t in enumerate(tokens)
            ]

            num_frames = max((get_video_info(p)[0] for p in ordered_paths), default = 0)
            if num_frames <= 0:
                continue

            ep_dir = ep_dirs[ep_name]
            ann = ann_cache.setdefault(ep_dir, AnnotationStore(ep_dir).load_all()).get(ep_name)
            if not exists(ann) and ep_dir != path:
                ann = ann_cache.setdefault(path, AnnotationStore(path).load_all()).get(ep_name)

            sidecar: dict[str, Any] = {}
            if ep_name in npz_map:
                try:
                    sidecar = _extract_npz_fields(npz_map[ep_name])
                except Exception:
                    logger.exception('failed to parse sidecar %s', npz_map[ep_name])

            meta = read_json(json_map[ep_name], {}) if ep_name in json_map else {}
            if isinstance(meta.get('view_names'), list) and len(meta['view_names']) >= len(ordered_paths):
                view_names = [str(v) for v in meta['view_names'][: len(ordered_paths)]]

            ann_inst = ann.instruction if (exists(ann) and ann.instruction) else ''
            instruction = str(ann_inst or meta.get('instruction', ''))
            task_id = (ann.task_id if exists(ann) else None) or meta.get('task')

            episodes.append(LoadedEpisode(
                name = ep_name,
                local_name = ep_name,
                source_dir = ep_dir,
                num_frames = num_frames,
                view_paths = ordered_paths,
                view_names = view_names,
                proprio = sidecar.get('proprio'),
                actions = sidecar.get('actions'),
                rewards = sidecar.get('rewards'),
                terminated = sidecar.get('terminated'),
                text_tokens = sidecar.get('text_tokens'),
                expert_mask = sidecar.get('expert_mask'),
                instruction = instruction,
                task_id = task_id,
                annotation = ann,
                action_names = [str(x) for x in meta.get('action_names', [])],
                proprio_names = [str(x) for x in meta.get('proprio_names', [])],
                source_format = self.name
            ))

        return episodes

class ReplayBufferAdapter(DatasetAdapter):
    name = 'replay_buffer'

    def can_load(self, path: Path) -> bool:
        return is_replay_buffer_dir(path)

    def load(self, path: Path) -> list[LoadedEpisode]:
        buf = ReplayBuffer.from_folder(path, read_only = True)
        num_episodes = int(buf.num_episodes)

        if num_episodes <= 0:
            return []

        annotations = AnnotationStore(path).load_all()
        fields = set(buf.data.keys())
        metas = set(buf.meta_data.keys())

        vp_data = read_json(path / 'viewpoints.json', {}) or {}
        vp_map = vp_data.get('viewpoints', {})

        episodes: list[LoadedEpisode] = []

        for ep_idx in range(num_episodes):
            ep_len = int(buf.episode_lens[ep_idx])
            if ep_len <= 0:
                continue

            ep_name = f'episode_{ep_idx}'
            ann = annotations.get(ep_name)

            existing_views: list[Path] = []
            for ext in VIDEO_EXTENSIONS:
                multi = sorted(path.glob(f'{ep_name}.*{ext}'))
                single = path / f'{ep_name}{ext}'

                if multi:
                    existing_views = multi
                    break
                if single.exists():
                    existing_views = [single]
                    break

            images_loader = None
            view_names = [vp_map.get('0', 'view_0')]

            if 'images' in fields:
                img_shape = buf.data['images'].shape[2:]
                num_v = int(img_shape[1]) if len(img_shape) == 4 else 1
                view_names = [vp_map.get(str(i), f'view_{i}') for i in range(num_v)]

                def _make_loader(b = buf, idx = ep_idx, length = ep_len):
                    def _load():
                        raw = np.asarray(b.data['images'][idx, :length])
                        if raw.ndim == 4:
                            raw = raw[:, :, None, :, :]
                        return _to_uint8_rgb(raw)

                    return _load

                images_loader = _make_loader()

            def _slice(key, dtype):
                if key not in fields:
                    return None
                return np.asarray(buf.data[key][ep_idx, :ep_len], dtype = dtype)

            joint_key = 'proprio' if 'proprio' in fields else 'internal'
            proprio_raw = _slice(joint_key, np.float32)
            proprio = proprio_raw.reshape(ep_len, -1) if exists(proprio_raw) else None

            if not exists(ann) and 'task_completed' in metas:
                tc = int(buf.meta_data['task_completed'][ep_idx])
                mt = int(buf.meta_data['marked_timestep'][ep_idx]) if 'marked_timestep' in metas else -1

                if tc != -1 and mt >= 0:
                    is_fail = bool(buf.meta_data['fail'][ep_idx]) if 'fail' in metas else (tc == 0)
                    ann = EpisodeAnnotation(
                        task_completed = tc,
                        marked_timestep = mt,
                        fail = is_fail
                    )

            episodes.append(LoadedEpisode(
                name = ep_name,
                local_name = ep_name,
                source_dir = path,
                num_frames = ep_len,
                view_paths = existing_views,
                view_names = view_names,
                images_loader = images_loader,
                proprio = proprio,
                actions = _slice('actions', np.float32),
                rewards = _slice('reward', np.float32),
                terminated = _slice('terminated', bool),
                text_tokens = _slice('text', np.int64),
                expert_mask = _slice('expert_segment', bool),
                annotation = ann,
                precomputed_returns = _slice('returns', np.float32),
                precomputed_value = _slice('value', np.float32),
                precomputed_advantages = _slice('advantages', np.float32),
                precomputed_quantiles = _slice('advantage_quantiles', np.float32),
                source_format = self.name
            ))

        return episodes

class HDF5Adapter(DatasetAdapter):
    name = 'hdf5'

    def can_load(self, path: Path) -> bool:
        if path.is_file():
            return path.suffix.lower() in ('.hdf5', '.h5')
        return path.is_dir() and (any(path.glob('*.hdf5')) or any(path.glob('*.h5')))

    def load(self, path: Path) -> list[LoadedEpisode]:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError('Loading HDF5 datasets requires `h5py` (`pip install h5py`).') from exc

        h5_files = [path] if path.is_file() else sorted([*path.glob('*.hdf5'), *path.glob('*.h5')])
        source_dir = path.parent if path.is_file() else path
        annotations = AnnotationStore(source_dir).load_all()
        episodes: list[LoadedEpisode] = []

        for h5_path in h5_files:
            with h5py.File(h5_path, 'r') as fh:
                if 'data' in fh and isinstance(fh['data'], h5py.Group):
                    groups = [(k, fh['data'][k]) for k in sorted(fh['data'])]
                else:
                    groups = [(h5_path.stem, fh)]

                for demo_key, grp in groups:
                    obs = grp['observations'] if 'observations' in grp else grp.get('obs', grp)
                    has_img_grp = 'images' in obs and isinstance(obs['images'], h5py.Group)
                    img_src = obs['images'] if has_img_grp else obs

                    img_arrays = []
                    view_names = []

                    for key in sorted(img_src):
                        if img_src is obs and not ('image' in key or 'rgb' in key):
                            continue

                        arr = np.asarray(img_src[key])
                        if arr.ndim != 4:
                            continue

                        if arr.shape[-1] in (1, 3, 4):
                            arr = np.transpose(arr, (0, 3, 1, 2))

                        img_arrays.append(_to_uint8_rgb(arr[:, :3]))
                        view_names.append(key)

                    if not img_arrays:
                        continue

                    min_t = min(a.shape[0] for a in img_arrays)
                    stacked = np.stack([a[:min_t] for a in img_arrays], axis = 2)

                    raw_prop = _first_present(obs, ('qpos', 'proprio', 'joint_state', 'robot_state', 'state'))
                    proprio = np.asarray(raw_prop[:min_t], dtype = np.float32).reshape(min_t, -1) if exists(raw_prop) else None

                    raw_act = _first_present(grp, ('action', 'actions'))
                    actions = np.asarray(raw_act[:min_t], dtype = np.float32) if exists(raw_act) else None
                    if exists(actions) and actions.ndim == 1:
                        actions = actions[:, None]

                    rewards = np.asarray(grp['rewards'][:min_t], dtype = np.float32).reshape(-1) if 'rewards' in grp else None
                    ep_name = demo_key if len(h5_files) == 1 else f'{h5_path.stem}__{demo_key}'
                    instruction = str(grp.attrs.get('instruction', grp.attrs.get('language', '')))

                    episodes.append(LoadedEpisode(
                        name = ep_name,
                        local_name = ep_name,
                        source_dir = source_dir,
                        num_frames = int(min_t),
                        view_names = view_names,
                        images_loader = (lambda arr = stacked: arr),
                        proprio = proprio,
                        actions = actions,
                        rewards = rewards,
                        instruction = instruction,
                        annotation = annotations.get(ep_name),
                        source_format = self.name
                    ))

        return episodes

class LeRobotAdapter(DatasetAdapter):
    name = 'lerobot'

    def can_load(self, path: Path) -> bool:
        return path.is_dir() and (path / 'meta' / 'info.json').exists()

    def load(self, path: Path) -> list[LoadedEpisode]:
        info = read_json(path / 'meta' / 'info.json', {})
        features = info.get('features', {})

        video_keys = sorted(
            k for k, v in features.items()
            if isinstance(v, dict) and v.get('dtype') in ('video', 'image')
        )

        def _names(feat_key: str) -> list[str]:
            raw = features.get(feat_key, {}).get('names') or []
            if isinstance(raw, dict) and raw:
                return [str(x) for x in next(iter(raw.values()))]
            return [str(x) for x in raw]

        action_names = _names('action')
        proprio_names = _names('observation.state')

        # episode metadata

        ep_records: dict[int, dict[str, Any]] = {}
        ep_jsonl = path / 'meta' / 'episodes.jsonl'

        if ep_jsonl.exists():
            for line in ep_jsonl.read_text(encoding = 'utf-8').splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if 'episode_index' in rec:
                    ep_records[int(rec['episode_index'])] = rec

        # videos & parquet files

        ep_view_map: dict[int, dict[str, Path]] = {}
        if (path / 'videos').exists():
            for mp4 in sorted((path / 'videos').rglob('*.mp4')):
                if not mp4.stem.startswith('episode_'):
                    continue
                try:
                    ep_num = int(mp4.stem.split('_', 1)[1].split('.')[0])
                    ep_view_map.setdefault(ep_num, {})[mp4.parent.name] = mp4
                except ValueError:
                    continue

        try:
            import pyarrow.parquet as pq
            read_parquet = pq.read_table
        except ImportError:
            read_parquet = None

        parquet_by_ep: dict[int, Path] = {}
        if (path / 'data').exists():
            for pqf in sorted((path / 'data').rglob('episode_*.parquet')):
                try:
                    parquet_by_ep[int(pqf.stem.split('_', 1)[1])] = pqf
                except ValueError:
                    continue

        annotations = AnnotationStore(path).load_all()
        episodes: list[LoadedEpisode] = []

        for ep_idx in sorted(ep_view_map):
            vmap = ep_view_map[ep_idx]
            cam_order = [k for k in video_keys if k in vmap] or sorted(vmap)
            view_paths = [vmap[k] for k in cam_order]

            num_frames = max((get_video_info(p)[0] for p in view_paths), default = 0)
            if num_frames <= 0:
                continue

            proprio = None
            actions = None
            rewards = None

            if exists(read_parquet) and ep_idx in parquet_by_ep:
                try:
                    tbl = read_parquet(parquet_by_ep[ep_idx])
                    cols = set(tbl.column_names)

                    if 'observation.state' in cols:
                        proprio = np.asarray(tbl['observation.state'].to_pylist(), dtype = np.float32)
                    if 'action' in cols:
                        actions = np.asarray(tbl['action'].to_pylist(), dtype = np.float32)
                    if 'next.reward' in cols:
                        rewards = np.asarray(tbl['next.reward'].to_pylist(), dtype = np.float32)
                except Exception:
                    logger.exception('failed reading LeRobot parquet %s', parquet_by_ep[ep_idx])

            tasks_list = ep_records.get(ep_idx, {}).get('tasks') or []
            ep_name = f'episode_{ep_idx:06d}'

            episodes.append(LoadedEpisode(
                name = ep_name,
                local_name = ep_name,
                source_dir = path,
                num_frames = num_frames,
                view_paths = view_paths,
                view_names = cam_order,
                proprio = proprio,
                actions = actions,
                rewards = rewards,
                instruction = str(tasks_list[0]) if tasks_list else '',
                annotation = annotations.get(ep_name),
                action_names = action_names,
                proprio_names = proprio_names,
                source_format = self.name
            ))

        return episodes

# registry & schema inference

class AdapterRegistry:
    def __init__(self):
        self._adapters: list[DatasetAdapter] = [
            LeRobotAdapter(),
            HDF5Adapter(),
            ReplayBufferAdapter(),
            VideoFolderAdapter()
        ]

    def register(self, adapter: DatasetAdapter, prepend: bool = True):
        if prepend:
            self._adapters.insert(0, adapter)
        else:
            self._adapters.append(adapter)

    def detect(self, path: Path) -> DatasetAdapter | None:
        return next((a for a in self._adapters if a.can_load(path)), None)

    def load_paths(self, paths: list[Path]) -> DatasetBundle:
        per_source = []
        name_counts: dict[str, int] = {}

        for raw in paths:
            src = Path(raw)
            adapter = self.detect(src) if src.exists() else None
            if not exists(adapter):
                continue

            loaded = adapter.load(src)
            for ep in loaded:
                name_counts[ep.name] = name_counts.get(ep.name, 0) + 1

            per_source.append((src, loaded))

        final_episodes = []
        seen = set()

        for idx, (src, eps) in enumerate(per_source):
            prefix = src.name or f'src_{idx}'

            for ep in eps:
                name = f'{prefix}__{ep.name}' if name_counts[ep.name] > 1 else ep.name
                if name in seen:
                    name = f'{prefix}_{idx}__{ep.name}'

                seen.add(name)
                ep.name = name
                final_episodes.append(ep)

        schema = infer_schema(final_episodes)
        viewpoints = {str(i): n for i, n in enumerate(schema.resolved_view_names())}

        return DatasetBundle(
            episodes = final_episodes,
            schema = schema,
            viewpoints = viewpoints,
            source_paths = [p for p, _ in per_source]
        )

adapter_registry = AdapterRegistry()

def register_dataset_adapter(adapter: DatasetAdapter, prepend: bool = True):
    adapter_registry.register(adapter, prepend = prepend)

def infer_schema(episodes: list[LoadedEpisode]) -> DataSchema:
    if not episodes:
        return DataSchema()

    num_views = 1
    image_height = 180
    image_width = 320
    channels = 3
    action_dim = 0
    action_horizon = 16
    proprio_dim = 0

    view_names: list[str] = []
    action_names: list[str] = []
    proprio_names: list[str] = []
    found_img = False

    for ep in episodes:
        num_views = max(num_views, len(ep.view_paths), len(ep.view_names))
        if len(ep.view_names) > len(view_names):
            view_names = list(ep.view_names)

        if not found_img:
            if ep.view_paths:
                _, vid_height, vid_width, vid_channels = get_video_info(ep.view_paths[0])
                if vid_height > 0 and vid_width > 0:
                    image_height = vid_height
                    image_width = vid_width
                    channels = vid_channels
                    found_img = True
            elif exists(ep.images_loader):
                sample = ep.images_loader()
                if sample.ndim == 5 and sample.shape[0] > 0:
                    _, img_channels, img_views, img_height, img_width = sample.shape
                    channels = int(img_channels)
                    num_views = max(num_views, int(img_views))
                    image_height = int(img_height)
                    image_width = int(img_width)
                    found_img = True

        if exists(ep.actions) and ep.actions.size > 0:
            if ep.actions.ndim == 3:
                _, act_horizon, act_dim = ep.actions.shape
                action_horizon = int(act_horizon)
                action_dim = max(action_dim, int(act_dim))
            elif ep.actions.ndim == 2:
                _, act_dim = ep.actions.shape
                action_dim = max(action_dim, int(act_dim))

        if exists(ep.proprio) and ep.proprio.size > 0:
            *_, ep_proprio_dim = ep.proprio.shape
            proprio_dim = max(proprio_dim, int(ep_proprio_dim))

        if len(ep.action_names) > len(action_names):
            action_names = list(ep.action_names)

        if len(ep.proprio_names) > len(proprio_names):
            proprio_names = list(ep.proprio_names)

    return DataSchema(
        num_views = num_views,
        view_names = view_names,
        image_height = image_height,
        image_width = image_width,
        channels = channels,
        action_dim = action_dim or 6,
        action_horizon = action_horizon,
        proprio_dim = proprio_dim,
        action_names = action_names,
        proprio_names = proprio_names,
        source_format = episodes[0].source_format
    )

def ensure_preview_videos(
    episode: LoadedEpisode,
    cache_dir: Path,
    fps: float = 15.
) -> list[Path]:
    if episode.view_paths and all(p.exists() for p in episode.view_paths):
        return episode.view_paths

    if not exists(episode.images_loader):
        return []

    imgs = episode.images_loader()
    if imgs.ndim != 5 or imgs.shape[0] == 0:
        return []

    num_steps, _, num_views, _, _ = imgs.shape
    preview_dir = cache_dir / '_rendered_videos' / episode.name
    preview_dir.mkdir(parents = True, exist_ok = True)

    paths = []
    for v in range(num_views):
        out = preview_dir / f'{episode.name}.{v}.mp4'
        if not out.exists() or out.stat().st_size == 0:
            frames = [np.transpose(imgs[t, :, v], (1, 2, 0)) for t in range(num_steps)]
            write_h264_video(out, frames, fps = fps)
        paths.append(out)

    episode.view_paths = paths
    return paths

# tensor formatters

def read_episode_frames_uint8(
    episode: LoadedEpisode,
    num_views: int,
    image_height: int,
    image_width: int
) -> np.ndarray:
    if exists(episode.images_loader):
        raw = episode.images_loader()
        num_steps, _, raw_views, raw_height, raw_width = raw.shape
        out = np.zeros((num_steps, 3, num_views, image_height, image_width), dtype = np.uint8)

        for t in range(num_steps):
            for v in range(num_views):
                frame_chw = raw[t, :, min(v, raw_views - 1)]
                if (raw_height, raw_width) != (image_height, image_width):
                    hwc = np.transpose(frame_chw, (1, 2, 0))
                    resized = cv2.resize(hwc, (image_width, image_height), interpolation = cv2.INTER_AREA)
                    out[t, :, v] = np.transpose(resized, (2, 0, 1))
                else:
                    out[t, :, v] = frame_chw

        return out

    if not episode.view_paths:
        return np.zeros((max(1, episode.num_frames), 3, num_views, image_height, image_width), dtype = np.uint8)

    caps = [cv2.VideoCapture(str(vp)) for vp in episode.view_paths]
    frames = []

    try:
        while True:
            step = np.zeros((3, num_views, image_height, image_width), dtype = np.uint8)
            any_read = False

            for v in range(num_views):
                cap = caps[v] if v < len(caps) else caps[0]
                ret, frame = cap.read()

                if ret:
                    any_read = True
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    resized = cv2.resize(rgb, (image_width, image_height), interpolation = cv2.INTER_AREA)
                    step[:, v] = np.transpose(resized, (2, 0, 1))

            if not any_read:
                break

            frames.append(step)
    finally:
        for cap in caps:
            cap.release()

    if frames:
        return np.stack(frames, axis = 0)

    return np.zeros((max(1, episode.num_frames), 3, num_views, image_height, image_width), dtype = np.uint8)

def format_action_chunks(
    raw_actions: np.ndarray | None,
    num_steps: int,
    horizon: int,
    action_dim: int,
    edited_actions: dict[str, list[float]] | None = None
) -> np.ndarray:
    chunks = np.zeros((num_steps, horizon, action_dim), dtype = np.float32)

    if exists(raw_actions) and raw_actions.size > 0:
        arr = np.asarray(raw_actions, dtype = np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]

        if arr.ndim == 2:
            raw_len, raw_dim = arr.shape
            copy_d = min(action_dim, raw_dim)

            for t in range(num_steps):
                for h_idx in range(horizon):
                    chunks[t, h_idx, :copy_d] = arr[min(t + h_idx, raw_len - 1), :copy_d]
        elif arr.ndim == 3:
            raw_len, raw_h, raw_dim = arr.shape
            copy_t = min(num_steps, raw_len)
            copy_h = min(horizon, raw_h)
            copy_d = min(action_dim, raw_dim)

            chunks[:copy_t, :copy_h, :copy_d] = arr[:copy_t, :copy_h, :copy_d]
            if 0 < copy_t < num_steps:
                chunks[copy_t:] = chunks[copy_t - 1]

    for t_str, act_vec in (edited_actions or {}).items():
        if t_str.isdigit() and int(t_str) < num_steps:
            vec = np.asarray(act_vec, dtype = np.float32).reshape(-1)
            copy_d = min(action_dim, vec.size)
            chunks[int(t_str), 0, :copy_d] = vec[:copy_d]

    return chunks

def format_proprio(
    proprio: np.ndarray | None,
    num_steps: int,
    proprio_dim: int
) -> np.ndarray:
    out = np.zeros((num_steps, proprio_dim), dtype = np.float32)

    if not exists(proprio) or proprio.size == 0 or proprio_dim <= 0:
        return out

    arr = np.asarray(proprio, dtype = np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]

    raw_len, raw_dim = arr.shape
    copy_t = min(num_steps, raw_len)
    copy_d = min(proprio_dim, raw_dim)

    out[:copy_t, :copy_d] = arr[:copy_t, :copy_d]
    if 0 < copy_t < num_steps:
        out[copy_t:] = out[copy_t - 1]

    return out

def format_text_tokens(
    raw_tokens: np.ndarray | None,
    instruction: str,
    num_steps: int,
    max_text_len: int,
    tokenizer
) -> np.ndarray:
    if exists(raw_tokens) and raw_tokens.size > 0 and raw_tokens.any():
        tok_arr = np.zeros((num_steps, max_text_len), dtype = np.int64)

        if raw_tokens.ndim == 2:
            raw_len, raw_text_len = raw_tokens.shape
            copy_t = min(num_steps, raw_len)
            copy_l = min(max_text_len, raw_text_len)
            tok_arr[:copy_t, :copy_l] = raw_tokens[:copy_t, :copy_l]
        else:
            copy_l = min(max_text_len, raw_tokens.size)
            tok_arr[:, :copy_l] = raw_tokens.reshape(-1)[:copy_l]

        return tok_arr

    encoded = tokenizer.encode(instruction)
    return np.repeat(encoded[None, :], num_steps, axis = 0)

def merge_expert_mask(
    raw_mask: np.ndarray | None,
    annotation: EpisodeAnnotation | None,
    num_steps: int
) -> np.ndarray:
    mask = np.zeros((num_steps,), dtype = bool)

    if exists(raw_mask) and len(raw_mask) >= num_steps:
        mask |= raw_mask[:num_steps].astype(bool)

    if exists(annotation) and annotation.expert_segments:
        mask |= annotation.expert_mask(num_steps)

    return mask

# PiZeroSix ReplayBuffer builders & sync

def _pizero_buffer_schema(
    channels: int,
    num_views: int,
    img_h: int,
    img_w: int,
    text_len: int,
    joint_dim: int,
    act_h: int,
    act_dim: int,
    image_dtype: str = 'uint8'
):
    meta_fields = dict(
        task_id                = ('int', (), -1),
        fail                   = 'bool',
        task_completed         = ('int', (), -1),
        marked_timestep        = ('int', (), -1),
        recap_step             = ('int', (), -1),
        invalidated_episode    = 'bool',
        is_expert_intervention = 'bool'
    )

    fields = dict(
        images              = (image_dtype, (channels, num_views, img_h, img_w)),
        text                = ('int', (text_len,)),
        internal            = ('float', (joint_dim,)),
        reward              = 'float',
        actions             = ('float', (act_h, act_dim)),
        actions_last_step   = ('float', (act_h, act_dim)),
        terminated          = 'bool',
        value               = ('float', (), float('nan')),
        advantages          = ('float', (), float('nan')),
        returns             = ('float', (), float('nan')),
        advantage_quantiles = ('float', (), float('nan')),
        expert_segment      = 'bool',
        invalidated         = 'bool'
    )

    return meta_fields, fields

def export_to_pizero_six_buffer(
    source_buffer: ReplayBuffer,
    dest_dir: Path,
    schema: DataSchema,
    exclude_invalidated: bool = True,
    default_task_id: int = 0
) -> dict[str, Any]:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents = True, exist_ok = True)

    valid_eps = []
    for i in range(len(source_buffer)):
        ep_len = int(source_buffer.meta_data['episode_lens'][i].item())
        if ep_len <= 0:
            continue

        is_inv = (
            exclude_invalidated
            and 'invalidated' in source_buffer.meta_data
            and bool(source_buffer.meta_data['invalidated'][i].item())
        )
        if not is_inv:
            valid_eps.append(i)

    if not valid_eps:
        raise ValueError('No valid episodes available to export.')

    max_timesteps = max(int(source_buffer.meta_data['episode_lens'][i].item()) for i in valid_eps)
    has_proprio = 'proprio' in source_buffer.data
    has_expert = 'expert_segment' in source_buffer.data

    _, _, act_horizon, act_dim = source_buffer.data['actions'].shape
    _, _, channels, num_views, img_h, img_w = source_buffer.data['images'].shape
    _, _, text_len = source_buffer.data['text'].shape
    _, _, internal_dim = source_buffer.data['internal'].shape

    joint_dim = schema.proprio_dim if (has_proprio and schema.proprio_dim > 0) else int(internal_dim)

    meta_fields, fields = _pizero_buffer_schema(
        channels = channels,
        num_views = num_views,
        img_h = img_h,
        img_w = img_w,
        text_len = text_len,
        joint_dim = joint_dim,
        act_h = act_horizon,
        act_dim = act_dim,
        image_dtype = 'float'
    )

    out_buf = ReplayBuffer(
        str(dest_dir),
        max_episodes = len(valid_eps),
        max_timesteps = max_timesteps,
        overwrite = True,
        meta_fields = meta_fields,
        fields = fields
    )

    joint_key = 'proprio' if has_proprio else 'internal'
    total_timesteps = 0

    for ep_idx in valid_eps:
        ep_len = int(source_buffer.meta_data['episode_lens'][ep_idx].item())
        marked_t = int(source_buffer.meta_data['marked_timestep'][ep_idx].item())
        active_len = min(ep_len, marked_t + 1) if marked_t >= 0 else ep_len

        task_id = int(source_buffer.meta_data['task_id'][ep_idx].item())
        if task_id < 0:
            task_id = default_task_id

        recap_step = (
            int(source_buffer.meta_data['recap_step'][ep_idx].item())
            if 'recap_step' in source_buffer.meta_data
            else 0
        )
        is_expert = (
            bool(source_buffer.meta_data['is_expert_intervention'][ep_idx].item())
            if 'is_expert_intervention' in source_buffer.meta_data
            else False
        )

        with out_buf.one_episode(
            task_id = task_id,
            fail = bool(source_buffer.meta_data['fail'][ep_idx].item()),
            task_completed = int(source_buffer.meta_data['task_completed'][ep_idx].item()),
            marked_timestep = marked_t if marked_t >= 0 else active_len - 1,
            recap_step = recap_step,
            invalidated_episode = False,
            is_expert_intervention = is_expert
        ):
            prev_act = np.zeros((act_horizon, act_dim), dtype = np.float32)

            for t in range(active_len):
                act = source_buffer.data['actions'][ep_idx, t].astype(np.float32)
                joint = source_buffer.data[joint_key][ep_idx, t].astype(np.float32)
                img_f = source_buffer.data['images'][ep_idx, t].astype(np.float32) / 127.5 - 1.

                out_buf.store(
                    images = from_numpy(img_f),
                    text = from_numpy(source_buffer.data['text'][ep_idx, t].copy()),
                    internal = from_numpy(joint.copy()),
                    reward = float(source_buffer.data['reward'][ep_idx, t]),
                    actions = from_numpy(act.copy()),
                    actions_last_step = from_numpy(prev_act.copy()),
                    terminated = (t == active_len - 1),
                    value = float(np.nan_to_num(source_buffer.data['value'][ep_idx, t], nan = 0.)),
                    advantages = float(np.nan_to_num(source_buffer.data['advantages'][ep_idx, t], nan = 0.)),
                    returns = float(np.nan_to_num(source_buffer.data['returns'][ep_idx, t], nan = 0.)),
                    advantage_quantiles = float(np.nan_to_num(source_buffer.data['advantage_quantiles'][ep_idx, t], nan = 0.5)),
                    expert_segment = bool(source_buffer.data['expert_segment'][ep_idx, t]) if has_expert else False,
                    invalidated = False
                )

                prev_act = act
                total_timesteps += 1

    out_buf.flush()

    return dict(
        path = str(dest_dir),
        num_episodes = len(valid_eps),
        total_timesteps = total_timesteps,
        action_shape = [act_horizon, act_dim],
        joint_dim = joint_dim,
        num_views = num_views
    )

def sync_annotations_to_buffer(
    folder: Path,
    buffer: ReplayBuffer | None = None,
    task_names: list[str] | None = None,
    task_max_lengths: dict[str, int] | None = None
) -> ReplayBuffer | None:
    folder = Path(folder)

    if not exists(buffer):
        if not is_replay_buffer_dir(folder):
            return None
        buffer = ReplayBuffer.from_folder(folder)

    annotations = AnnotationStore(folder).load_all()
    if not annotations:
        return buffer

    task_list = list(task_names or [])
    max_len_map = dict(task_max_lengths or {})
    fields = set(buffer.data.keys())
    metas = set(buffer.meta_data.keys())
    modified = False

    for ep_idx in range(int(buffer.num_episodes)):
        ann = annotations.get(f'episode_{ep_idx}')
        ep_len = int(buffer.episode_lens[ep_idx])

        if not exists(ann) or ep_len <= 0:
            continue

        if ann.task_id and ann.task_id in task_list and 'task_id' in metas:
            buffer.store_meta_datapoint(ep_idx, 'task_id', tensor(task_list.index(ann.task_id)))
            modified = True

        for inv_key in ('invalidated_episode', 'invalidated'):
            if inv_key in metas:
                buffer.store_meta_datapoint(ep_idx, inv_key, bool(ann.invalidated))
                modified = True

        if ann.task_completed != -1 and ann.marked_timestep >= 0:
            marked_t = min(int(ann.marked_timestep), ep_len - 1)

            meta_updates = (
                ('task_completed', int(ann.task_completed)),
                ('fail', bool(ann.fail)),
                ('marked_timestep', marked_t)
            )
            for k, val in meta_updates:
                if k in metas:
                    buffer.store_meta_datapoint(ep_idx, k, val)

            if ann.reward_mode == 'sparse_time' and 'reward' in fields:
                max_dur = float(max_len_map.get(ann.task_id or '', max(ep_len, 1)))
                eff_rew = compute_sparse_time_rewards(
                    marked_timestep = marked_t,
                    episode_length = ep_len,
                    success = (int(ann.task_completed) == 1),
                    fail_penalty = float(ann.penalty),
                    max_duration = max_dur
                )
                buffer.data['reward'][ep_idx, :ep_len] = eff_rew

                if 'returns' in fields:
                    buffer.data['returns'][ep_idx, :ep_len] = compute_mc_returns(
                        eff_rew,
                        marked_timestep = marked_t,
                        gamma = 1.
                    )

            modified = True

        if 'expert_segment' in fields:
            exp_mask = ann.expert_mask(ep_len)
            buffer.data['expert_segment'][ep_idx, :ep_len] = exp_mask

            if 'is_expert_intervention' in metas:
                buffer.store_meta_datapoint(ep_idx, 'is_expert_intervention', bool(exp_mask.any()))

            modified = True

        if ann.edited_actions and 'actions' in fields:
            *_, act_dim = buffer.data['actions'].shape
            for t_str, act_vec in ann.edited_actions.items():
                if t_str.isdigit() and int(t_str) < ep_len:
                    vec = np.asarray(act_vec, dtype = np.float32).reshape(-1)
                    copy_d = min(int(act_dim), vec.size)
                    buffer.data['actions'][ep_idx, int(t_str), 0, :copy_d] = vec[:copy_d]

            modified = True

    if modified:
        buffer.flush()

    return buffer

def build_pizero_replay_buffer(
    data_dirs: list[Path],
    dest_dir: Path,
    task_names: list[str] | None = None,
    task_configs: dict[str, Any] | None = None,
    image_size: int | None = None,
    action_dim: int | None = None,
    action_horizon: int | None = None,
    joint_dim: int | None = None,
    max_text_len: int = 32,
    vocab_size: int = 256,
    default_task_id: int = 0,
    exclude_invalidated: bool = False,
    tokenizer = None,
    norm_stats: NormStats | None = None
) -> tuple[ReplayBuffer, DataSchema]:
    bundle = adapter_registry.load_paths([Path(d) for d in data_dirs])
    episodes = [
        ep for ep in bundle.episodes
        if not (exclude_invalidated and exists(ep.annotation) and ep.annotation.invalidated)
    ]

    if not episodes:
        raise ValueError(f'No valid episodes found in {[str(d) for d in data_dirs]}')

    schema = bundle.schema
    img_h = int(default(image_size, schema.image_height))
    img_w = int(default(image_size, schema.image_width))
    act_dim = int(default(action_dim, schema.action_dim))
    act_h = int(default(action_horizon, schema.action_horizon))
    j_dim = int(default(joint_dim, schema.proprio_dim if schema.proprio_dim > 0 else 32))
    txt_len = int(max_text_len or schema.max_text_len)
    v_size = int(vocab_size or schema.vocab_size)
    max_timesteps = max(ep.num_frames for ep in episodes)

    task_list = list(task_names or [])
    task_cfg_map = dict(task_configs or {})
    tok = load_instruction_tokenizer(tokenizer, vocab_size = v_size, max_len = txt_len)

    meta_fields, fields = _pizero_buffer_schema(
        channels = schema.channels,
        num_views = schema.num_views,
        img_h = img_h,
        img_w = img_w,
        text_len = txt_len,
        joint_dim = j_dim,
        act_h = act_h,
        act_dim = act_dim,
        image_dtype = 'uint8'
    )

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents = True, exist_ok = True)

    buf = ReplayBuffer(
        str(dest_dir),
        max_episodes = len(episodes),
        max_timesteps = max_timesteps,
        overwrite = True,
        meta_fields = meta_fields,
        fields = fields
    )

    for ep in episodes:
        ann = ep.annotation
        ep_task_key = (ann.task_id if exists(ann) and ann.task_id else ep.task_id)

        if ep_task_key and ep_task_key in task_list:
            tid = task_list.index(ep_task_key)
        else:
            tid = default_task_id if task_list else -1

        t_cfg = task_cfg_map.get(ep_task_key, {}) if ep_task_key else {}
        ann_inst = ann.instruction if (exists(ann) and ann.instruction) else ''
        instruction = ann_inst or ep.instruction or str(t_cfg.get('instruction', ''))

        imgs = read_episode_frames_uint8(ep, schema.num_views, img_h, img_w)
        ep_len, *_ = imgs.shape

        acts = format_action_chunks(
            ep.actions,
            ep_len,
            act_h,
            act_dim,
            edited_actions = ann.edited_actions if exists(ann) else None
        )
        prop = format_proprio(ep.proprio, ep_len, j_dim)

        if exists(norm_stats):
            acts = norm_stats.normalize_action(acts)
            prop = norm_stats.normalize_state(prop)

        tok_arr = format_text_tokens(ep.text_tokens, instruction, ep_len, txt_len, tok)
        expert_arr = merge_expert_mask(ep.expert_mask, ann, ep_len)

        meta_tc = -1
        meta_mt = -1
        meta_fail = False
        meta_inv = bool(ann.invalidated) if exists(ann) else False
        max_dur = float(t_cfg.get('max_episode_length', max(ep_len, 1)))

        if exists(ann) and ann.task_completed != -1 and ann.marked_timestep >= 0:
            meta_tc = int(ann.task_completed)
            meta_mt = min(int(ann.marked_timestep), ep_len - 1)
            meta_fail = bool(ann.fail)

            if ann.reward_mode == 'native_dense' and exists(ep.rewards) and len(ep.rewards) >= ep_len:
                rews = ep.rewards[:ep_len].astype(np.float32)
                rets = compute_mc_returns(rews, marked_timestep = meta_mt, gamma = 0.99)
            else:
                rews = compute_sparse_time_rewards(
                    marked_timestep = meta_mt,
                    episode_length = ep_len,
                    success = (meta_tc == 1),
                    fail_penalty = float(ann.penalty),
                    max_duration = max_dur
                )
                rets = compute_mc_returns(rews, marked_timestep = meta_mt, gamma = 1.)
        elif exists(ep.rewards) and len(ep.rewards) >= ep_len:
            rews = ep.rewards[:ep_len].astype(np.float32)
            rets = compute_mc_returns(rews, marked_timestep = ep_len - 1, gamma = 1.)
        else:
            rews = compute_sparse_time_rewards(
                marked_timestep = ep_len - 1,
                episode_length = ep_len,
                success = True,
                fail_penalty = -10.,
                max_duration = max_dur
            )
            rets = compute_mc_returns(rews, marked_timestep = ep_len - 1, gamma = 1.)

        active_len = min(ep_len, meta_mt + 1) if meta_mt >= 0 else ep_len

        with buf.one_episode(
            task_id = tid,
            fail = meta_fail,
            task_completed = meta_tc,
            marked_timestep = meta_mt if meta_mt >= 0 else active_len - 1,
            recap_step = -1,
            invalidated_episode = meta_inv,
            is_expert_intervention = bool(expert_arr[:active_len].any())
        ):
            prev_act = np.zeros((act_h, act_dim), dtype = np.float32)

            for t in range(active_len):
                buf.store(
                    images = from_numpy(imgs[t]),
                    text = from_numpy(tok_arr[t]),
                    internal = from_numpy(prop[t]),
                    reward = float(rews[t]),
                    actions = from_numpy(acts[t]),
                    actions_last_step = from_numpy(prev_act.copy()),
                    terminated = (t == active_len - 1),
                    value = float('nan'),
                    advantages = float('nan'),
                    returns = float(rets[t]),
                    advantage_quantiles = 1. if expert_arr[t] else float('nan'),
                    expert_segment = bool(expert_arr[t]),
                    invalidated = False
                )
                prev_act = acts[t]

    buf.flush()

    out_schema = schema.model_copy(
        update = dict(
            image_height = img_h,
            image_width = img_w,
            action_dim = act_dim,
            action_horizon = act_h,
            proprio_dim = j_dim,
            max_text_len = txt_len,
            vocab_size = v_size
        )
    )

    return buf, out_schema
