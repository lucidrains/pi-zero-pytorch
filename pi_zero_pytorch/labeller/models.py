from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# labelling

class LabelRequest(BaseModel):
    filename: str
    timestep: int = Field(ge = 0)
    success: bool
    penalty: float = -10.0
    reward_mode: Literal['sparse_time', 'native_dense'] | None = None

class InterventionRequest(BaseModel):
    filename: str
    timestep: int = Field(ge = 0)
    start_timestep: int | None = Field(default = None, ge = 0)

class InterventionSegmentRequest(BaseModel):
    filename: str
    start_timestep: int = Field(ge = 0)
    end_timestep: int = Field(ge = 0)
    value: bool = True

class ActionUpdateRequest(BaseModel):
    filename: str
    timestep: int = Field(ge = 0)
    action: list[float]
    chunk_offset: int = Field(default = 0, ge = 0)

class InstructionRequest(BaseModel):
    filename: str
    instruction: str

class FilenameRequest(BaseModel):
    filename: str

class TaskAssignRequest(BaseModel):
    filename: str
    task_id: str

# tasks & datasets

class TaskCreateRequest(BaseModel):
    name: str
    instruction: str = ''
    max_episode_length: int = Field(default = 200, ge = 1)
    fail_penalty: float | None = None
    reward_mode: Literal['sparse_time', 'native_dense'] = 'sparse_time'
    env_id: str | None = None
    env_kwargs: dict[str, Any] = Field(default_factory = dict)
    advantage_mode: Literal['nstep', 'gae', 'mc'] = 'nstep'
    advantage_lookahead: int = 50
    gamma: float = Field(default = 0.99, ge = 0.0, le = 1.0)
    lam: float = Field(default = 0.95, ge = 0.0, le = 1.0)
    inference_advantage_quantile: float = Field(default = 0.9, ge = 0.0, le = 1.0)
    cond_scale: float = Field(default = 1.0, ge = 0.0)
    qgf_scale: float = Field(default = 0.0, ge = 0.0)

class DatasetMountRequest(BaseModel):
    path: str | None = None
    paths: list[str] | None = None

class DatasetImportRequest(BaseModel):
    source_path: str
    target: Literal['pretrained_data', 'iteration', 'pretrained', 'rollout'] = 'pretrained_data'
    task_name: str | None = None
    iter_id: int = Field(default = 0, ge = 0)
    copy_files: bool = True

class ExportBufferRequest(BaseModel):
    dest_path: str
    exclude_invalidated: bool = True

# advantage pipeline

class AdvantageCalcRequest(BaseModel):
    filename: str
    mode: Literal['nstep', 'gae', 'mc'] = 'gae'
    lookahead: int = 50
    gamma: float = Field(default = 0.99, ge = 0.0, le = 1.0)
    lam: float = Field(default = 0.95, ge = 0.0, le = 1.0)

class PipelineRunAllRequest(BaseModel):
    mode: Literal['nstep', 'gae', 'mc'] = 'nstep'
    lookahead: int = 50
    gamma: float = Field(default = 0.99, ge = 0.0, le = 1.0)
    lam: float = Field(default = 0.95, ge = 0.0, le = 1.0)

class InvalidateRequest(BaseModel):
    filename: str
    cutoff: float = 0.0

# recap workflow

class RecapPretrainRequest(BaseModel):
    config: str = 'nano'
    epochs: int = Field(default = 2, ge = 1, le = 200)
    batch_size: int = Field(default = 8, ge = 1, le = 512)
    lr: float = Field(default = 3e-4, gt = 0.0)
    use_value_expert: bool = False

class RecapTaskRequest(BaseModel):
    task_name: str
    config: str = 'nano'
    epochs: int = Field(default = 2, ge = 1, le = 200)
    batch_size: int = Field(default = 8, ge = 1, le = 512)
    lr: float = Field(default = 3e-4, gt = 0.0)

class RecapIterRequest(BaseModel):
    task_name: str
    iter_id: int = Field(default = 0, ge = 0)
    num_episodes: int = Field(default = 2, ge = 1, le = 100)
    env_id: str | None = None
    policy_mode: Literal['auto', 'checkpoint', 'heuristic', 'random'] = 'auto'
    advantage_quantile: float | None = Field(default = None, ge = 0.0, le = 1.0)
    cond_scale: float | None = Field(default = None, ge = 0.0)
    qgf_scale: float | None = Field(default = None, ge = 0.0)
    max_steps: int | None = Field(default = None, ge = 1)
    auto_label: bool = False
    mode: Literal['promote', 'full_recap'] = 'promote'
    config: str = 'nano'
    epochs: int = Field(default = 2, ge = 1, le = 200)
    batch_size: int = Field(default = 8, ge = 1, le = 512)
    lr: float = Field(default = 3e-4, gt = 0.0)
    use_value_expert: bool = False

class LoadDataRequest(BaseModel):
    task_name: str | None = None
    iter_id: int | None = Field(default = None, ge = 0)
    data_id: str | None = None
    is_pretrained: bool = False

# training

class ValueTrainRequest(BaseModel):
    config: str = 'small'
    epochs: int | None = Field(default = None, ge = 1, le = 500)
    batch_size: int = Field(default = 16, ge = 1, le = 1024)
    lr: float = Field(default = 3e-4, gt = 0.0)
    weight_decay: float = Field(default = 1e-2, ge = 0.0)
    val_fraction: float = Field(default = 0.1, ge = 0.0, le = 0.5)
    data_scope: Literal['current', 'task_all', 'workspace_all'] = 'current'
    task_name: str | None = None
    resume_from: str | None = None
    exclude_invalidated: bool = True
    optimizer: Literal['adamw', 'adam_atan2', 'adam'] = 'adamw'

class PolicyTrainRequest(BaseModel):
    config: str = 'mock'
    epochs: int | None = Field(default = None, ge = 1, le = 500)
    batch_size: int = Field(default = 4, ge = 1, le = 1024)
    lr: float = Field(default = 1e-4, gt = 0.0)
    weight_decay: float = Field(default = 1e-2, ge = 0.0)
    advantage_dropout_prob: float = Field(default = 0.3, ge = 0.0, le = 1.0)
    val_fraction: float = Field(default = 0.1, ge = 0.0, le = 0.5)
    data_scope: Literal['current', 'task_all', 'workspace_all'] = 'current'
    task_name: str | None = None
    resume_from: str | None = None
    use_value_expert: bool = False
    exclude_invalidated: bool = True
    fixed_advantage_quantile: float | None = Field(default = None, ge = 0.0, le = 1.0)
    optimizer: Literal['adamw', 'adam_atan2', 'adam'] = 'adamw'
