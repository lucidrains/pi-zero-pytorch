from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

# constants

DEFAULT_RECAP_CONFIG_PATH = Path(__file__).resolve().parent.parent / 'recap_config.json'

# helpers

def exists(v):
    return v is not None

def default(v, d):
    if exists(v):
        return v
    return d() if callable(d) else d

def read_json(path: Path, fallback = None):
    if not path.exists():
        return fallback

    try:
        return json.loads(path.read_text(encoding = 'utf-8'))
    except Exception:
        return fallback

def atomic_write_json(path: Path, payload: dict[str, Any]):
    path.parent.mkdir(parents = True, exist_ok = True)

    fd, tmp_name = tempfile.mkstemp(
        prefix = f'.{path.name}.',
        suffix = '.tmp',
        dir = str(path.parent)
    )

    try:
        with os.fdopen(fd, 'w', encoding = 'utf-8') as f:
            json.dump(payload, f, indent = 2)
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

def _pad_names(names: list[str], count: int, prefix: str) -> list[str]:
    padded = list(names[:count])
    missing = [f'{prefix}{i}' for i in range(len(padded), count)]
    return padded + missing

def mask_to_segments(mask: np.ndarray) -> list[list[int]]:
    segments = []
    start = None

    for idx, val in enumerate(mask.tolist()):
        if val and not exists(start):
            start = idx
        elif not val and exists(start):
            segments.append([start, idx - 1])
            start = None

    if exists(start):
        segments.append([start, len(mask) - 1])

    return segments

def segments_to_mask(segments: list[list[int]], length: int) -> np.ndarray:
    mask = np.zeros((length,), dtype = bool)

    if length <= 0:
        return mask

    for seg in segments:
        if len(seg) != 2:
            continue

        lo = max(0, min(length - 1, int(seg[0])))
        hi = max(0, min(length - 1, int(seg[1])))

        if hi >= lo:
            mask[lo : hi + 1] = True

    return mask

# dataset schema

class DataSchema(BaseModel):
    num_views: int = Field(default = 1, ge = 1)
    view_names: list[str] = Field(default_factory = list)
    image_height: int = Field(default = 180, ge = 1)
    image_width: int = Field(default = 320, ge = 1)
    channels: int = Field(default = 3, ge = 1)
    action_dim: int = Field(default = 6, ge = 1)
    action_horizon: int = Field(default = 16, ge = 1)
    action_type: Literal['continuous', 'discrete'] = 'continuous'
    num_discrete_actions: int | None = None
    action_names: list[str] = Field(default_factory = list)
    proprio_dim: int = Field(default = 0, ge = 0)
    proprio_names: list[str] = Field(default_factory = list)
    max_text_len: int = Field(default = 32, ge = 1)
    vocab_size: int = Field(default = 256, ge = 16)
    source_format: str = 'video_folder'

    def resolved_view_names(self) -> list[str]:
        return _pad_names(self.view_names, self.num_views, 'view_')

    def resolved_action_names(self) -> list[str]:
        return _pad_names(self.action_names, self.action_dim, 'Dim ')

    def resolved_proprio_names(self) -> list[str]:
        return _pad_names(self.proprio_names, self.proprio_dim, 'Joint ')

# project & task config

class AdvantageConfig(BaseModel):
    mode: Literal['nstep', 'gae', 'mc'] = 'nstep'
    advantage_lookahead: int = Field(default = 50, description = '-1 for full-episode MC.')
    gamma: float = Field(default = 0.99, ge = 0., le = 1.)
    lam: float = Field(default = 0.95, ge = 0., le = 1.)
    positive_data_fraction: float = Field(default = 0.30, ge = 0., le = 1.)
    percentile_cutoff: int = Field(default = 70, ge = 0, le = 100)

class TaskSpec(BaseModel):
    max_episode_length: int = Field(default = 200, ge = 1)
    instruction: str = ''
    fail_penalty: float | None = None
    reward_mode: Literal['sparse_time', 'native_dense'] = 'sparse_time'
    env_id: str | None = None
    env_kwargs: dict[str, Any] = Field(default_factory = dict)
    inference_advantage_quantile: float = Field(default = 0.9, ge = 0., le = 1.)
    cond_scale: float = Field(default = 1., ge = 0.)
    qgf_scale: float = Field(default = 0., ge = 0.)

    pretrain: AdvantageConfig = Field(
        default_factory = lambda: AdvantageConfig(
            mode = 'mc',
            advantage_lookahead = -1,
            gamma = 1.,
            lam = 1.,
            positive_data_fraction = 0.30,
            percentile_cutoff = 70
        )
    )
    finetune: AdvantageConfig = Field(
        default_factory = lambda: AdvantageConfig(
            mode = 'nstep',
            advantage_lookahead = 50,
            gamma = 1.,
            lam = 0.95,
            positive_data_fraction = 0.40,
            percentile_cutoff = 60
        )
    )

class RecapProjectConfig(BaseModel):
    tasks: dict[str, TaskSpec] = Field(default_factory = dict)
    task_fail_penalty: float = -10.
    default_env_id: str = 'reacher2d'
    checkpoint: str | None = None
    tokenizer_name: str | None = None
    mixed_precision: Literal['no', 'fp16', 'bf16'] | None = None
    use_norm_stats: bool = True
    value_min: float = -1.
    value_max: float = 0.
    value_num_bins: int = Field(default = 201, ge = 2)
    schema_spec: DataSchema | None = None

    @classmethod
    def from_raw_dict(cls, raw: dict[str, Any]) -> RecapProjectConfig:
        if not raw:
            return cls()

        parsed_tasks = {}

        for name, cfg in raw.get('tasks', {}).items():
            if isinstance(cfg, TaskSpec):
                parsed_tasks[name] = cfg
            elif isinstance(cfg, dict):
                instruction = cfg.get('instruction') or name.replace('_', ' ')
                parsed_tasks[name] = TaskSpec(**{**cfg, 'instruction': instruction})

        raw_schema = raw.get('schema_spec')

        return cls(
            tasks = parsed_tasks,
            task_fail_penalty = float(raw.get('task_fail_penalty', -10.)),
            default_env_id = str(raw.get('default_env_id', 'reacher2d')),
            checkpoint = raw.get('checkpoint'),
            tokenizer_name = raw.get('tokenizer_name'),
            mixed_precision = raw.get('mixed_precision'),
            use_norm_stats = bool(raw.get('use_norm_stats', True)),
            value_min = float(raw.get('value_min', -1.)),
            value_max = float(raw.get('value_max', 0.)),
            value_num_bins = int(raw.get('value_num_bins', 201)),
            schema_spec = DataSchema(**raw_schema) if raw_schema else None
        )

    def to_raw_dict(self) -> dict[str, Any]:
        return self.model_dump(mode = 'json', exclude_none = True)

    @classmethod
    def load(
        cls,
        workspace: Path | None = None,
        config_path: Path | None = None
    ) -> RecapProjectConfig:
        candidates = []

        if exists(config_path):
            candidates.append(Path(config_path))

        if exists(workspace):
            candidates.append(Path(workspace) / 'recap_config.json')

        candidates.append(DEFAULT_RECAP_CONFIG_PATH)

        for path in candidates:
            raw = read_json(path)
            if isinstance(raw, dict):
                return cls.from_raw_dict(raw)

        return cls()

    def save(self, path: Path):
        atomic_write_json(path, self.to_raw_dict())

class TrainHyperparams(BaseModel):
    config: str = 'small'
    epochs: int = Field(default = 5, ge = 1, le = 500)
    max_steps: int | None = Field(default = None, ge = 1)
    batch_size: int = Field(default = 8, ge = 1, le = 1024)
    lr: float = Field(default = 3e-4, gt = 0.)
    weight_decay: float = Field(default = 1e-2, ge = 0.)
    max_grad_norm: float = Field(default = 1., gt = 0.)
    grad_accum_steps: int = Field(default = 1, ge = 1)
    freeze_vlm: bool = False
    advantage_dropout_prob: float = Field(default = 0.3, ge = 0., le = 1.)
    val_fraction: float = Field(default = 0.1, ge = 0., le = 0.5)
    data_scope: Literal['current', 'task_all', 'workspace_all'] = 'current'
    task_name: str | None = None
    resume_from: str | None = None
    use_value_expert: bool = False
    exclude_invalidated: bool = True
    fixed_advantage_quantile: float | None = Field(default = None, ge = 0., le = 1.)
    optimizer: Literal['adamw', 'adam_atan2', 'adam'] = 'adamw'

# episode annotations

class EpisodeAnnotation(BaseModel):
    task_id: str | None = None
    instruction: str = ''
    task_completed: int = -1 # -1 unmarked, 0 fail, 1 success
    marked_timestep: int = -1
    fail: bool = False
    penalty: float = -10.
    reward_mode: Literal['sparse_time', 'native_dense'] = 'sparse_time'
    expert_segments: list[list[int]] = Field(default_factory = list)
    edited_actions: dict[str, list[float]] = Field(default_factory = dict)
    invalidated: bool = False
    notes: str = ''

    def expert_mask(self, length: int) -> np.ndarray:
        return segments_to_mask(self.expert_segments, length)

class AnnotationStore:
    FILENAME = 'recap_labels.json'

    _locks_guard = threading.Lock()
    _path_locks: dict[Path, threading.Lock] = {}

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.path = self.directory / self.FILENAME

    @classmethod
    def _lock_for(cls, path: Path) -> threading.Lock:
        resolved = path.resolve()
        with cls._locks_guard:
            return cls._path_locks.setdefault(resolved, threading.Lock())

    def _read_unlocked(self) -> dict[str, EpisodeAnnotation]:
        raw = read_json(self.path)
        if not isinstance(raw, dict):
            return {}

        episodes_raw = raw.get('episodes', raw)
        out = {}

        for name, data in episodes_raw.items():
            if not isinstance(data, dict):
                continue

            try:
                out[name] = EpisodeAnnotation(**data)
            except Exception:
                continue

        return out

    def _write_unlocked(self, annotations: dict[str, EpisodeAnnotation]):
        payload = dict(
            version = 2,
            episodes = {
                k: v.model_dump(mode = 'json')
                for k, v in sorted(annotations.items())
            }
        )
        atomic_write_json(self.path, payload)

    def load_all(self) -> dict[str, EpisodeAnnotation]:
        with self._lock_for(self.path):
            return self._read_unlocked()

    def save_all(self, annotations: dict[str, EpisodeAnnotation]):
        with self._lock_for(self.path):
            self._write_unlocked(annotations)

    def upsert(self, episode_name: str, annotation: EpisodeAnnotation):
        with self._lock_for(self.path):
            current = self._read_unlocked()
            current[episode_name] = annotation
            self._write_unlocked(current)

    def delete(self, episode_name: str):
        with self._lock_for(self.path):
            current = self._read_unlocked()
            if episode_name in current:
                del current[episode_name]
                self._write_unlocked(current)
