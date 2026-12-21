from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pi_zero_pytorch.recap.engine import RecapProject
from pi_zero_pytorch.recap.schema import TaskSpec, TrainHyperparams, exists

from .errors import ApiError
from .state import AppState
from .storage import safe_child_path

logger = logging.getLogger(__name__)

# helpers

def _project(state: AppState) -> RecapProject:
    if not exists(state.recap_workspace):
        raise ApiError('RECAP workspace not configured', status_code = 409)

    proj = RecapProject(
        state.recap_workspace,
        device = state.device,
        recap = state.recap,
        env = state.env
    )

    if state.recap_config:
        proj.config = proj.config.from_raw_dict(state.recap_config)

    return proj

def _sync_state(state: AppState, proj: RecapProject):
    if exists(proj.recap):
        state.recap = proj.recap
        state.value_network = proj.recap.unwrapped_critic
        state.active_value_network_name = 'PiZeroSix critic'

    if exists(proj.model_spec):
        state.recap_model_spec = proj.model_spec

    state.recap_config = proj.config.to_raw_dict()

def _validate_task(state: AppState, task_name: str) -> Path:
    if not task_name:
        raise ApiError('Missing task_name')

    if not exists(state.recap_workspace):
        raise ApiError('RECAP workspace not configured', status_code = 409)

    return safe_child_path(state.recap_workspace, task_name)

def _build_hp(
    state: AppState,
    config: str,
    epochs: int,
    batch_size: int,
    lr: float,
    use_value_expert: bool = False
) -> TrainHyperparams:
    return TrainHyperparams(
        config = 'mock' if state.fast_mock else config,
        epochs = 1 if state.fast_mock else epochs,
        batch_size = batch_size,
        lr = lr,
        use_value_expert = use_value_expert
    )

# queries & task CRUD

def get_recap_state(state: AppState) -> dict[str, Any]:
    if not exists(state.recap_workspace) or not state.recap_workspace.exists():
        return dict(enabled = False)
    return _project(state).get_state()

def get_task_metrics(state: AppState, task_name: str) -> dict[str, Any]:
    _validate_task(state, task_name)
    return _project(state).get_task_history(task_name)

def create_or_update_task(state: AppState, req_dict: dict[str, Any]) -> dict[str, Any]:
    raw_name = req_dict.get('name', '')
    clean = raw_name.strip().lower().replace(' ', '_')

    if not clean or any(s in clean for s in ('/', '\\', '..')):
        raise ApiError(f'Invalid task name: {raw_name!r}', status_code = 400)

    spec = TaskSpec(
        max_episode_length = int(req_dict.get('max_episode_length', 200)),
        instruction = str(req_dict.get('instruction') or clean.replace('_', ' ')),
        fail_penalty = req_dict.get('fail_penalty'),
        reward_mode = req_dict.get('reward_mode', 'sparse_time'),
        env_id = req_dict.get('env_id') or None,
        env_kwargs = req_dict.get('env_kwargs') or {},
        inference_advantage_quantile = float(req_dict.get('inference_advantage_quantile', 0.9)),
        cond_scale = float(req_dict.get('cond_scale', 1.)),
        qgf_scale = float(req_dict.get('qgf_scale', 0.)),
        finetune = dict(
            mode = req_dict.get('advantage_mode', 'nstep'),
            advantage_lookahead = int(req_dict.get('advantage_lookahead', 50)),
            gamma = float(req_dict.get('gamma', 0.99)),
            lam = float(req_dict.get('lam', 0.95)),
            positive_data_fraction = 0.40,
            percentile_cutoff = 60
        )
    )

    dumped = spec.model_dump(mode = 'json', exclude_none = True)

    if exists(state.recap_workspace):
        proj = _project(state)
        proj.upsert_task(clean, spec)
        state.recap_config = proj.config.to_raw_dict()
    else:
        state.recap_config.setdefault('tasks', {})[clean] = dumped

    return dict(status = 'ok', task_id = clean, task = dumped)

def delete_task(state: AppState, task_name: str) -> dict[str, Any]:
    if exists(state.recap_workspace):
        proj = _project(state)
        removed = proj.delete_task(task_name)
        state.recap_config = proj.config.to_raw_dict()
    else:
        removed = exists(state.recap_config.get('tasks', {}).pop(task_name, None))

    if not removed:
        raise ApiError(f'Task {task_name!r} not found', status_code = 404)

    return dict(status = 'ok', deleted = task_name)

@contextmanager
def _exclusive_job(state: AppState, op: str, label: str):
    if not state.recap_lock.acquire(blocking = False):
        active = state.active_job or {}
        busy_label = active.get('label', 'another RECAP operation')
        raise ApiError(f'Another operation is already running ({busy_label})', status_code = 409)

    job = dict(
        op = op,
        label = label,
        started_at = time.time(),
        status = 'running'
    )
    state.active_job = job
    state.broadcast_event('job_update', job = dict(job))

    try:
        yield
        job['status'] = 'done'
    except Exception as exc:
        job['status'] = 'error'
        job['error'] = str(exc)
        raise
    finally:
        job['finished_at'] = time.time()
        state.active_job = None
        state.broadcast_event('job_update', job = dict(job))
        state.recap_lock.release()

# RECAP lifecycle operations

def recap_pretrain(
    state: AppState,
    config: str = 'nano',
    epochs: int = 2,
    batch_size: int = 8,
    lr: float = 3e-4,
    use_value_expert: bool = False
) -> dict[str, Any]:
    with _exclusive_job(state, 'pretrain', 'Pretraining Base Model'):
        proj = _project(state)
        if proj.pretrained_actor_path.exists():
            raise ApiError('Already pretrained', status_code = 409)

        hp = _build_hp(state, config, epochs, batch_size, lr, use_value_expert = use_value_expert)

        try:
            res = proj.pretrain(hp)
            _sync_state(state, proj)
            return res
        except ApiError:
            raise
        except Exception as exc:
            logger.exception('recap_pretrain failed')
            raise ApiError(str(exc), status_code = 500)

def recap_specialize(
    state: AppState,
    task_name: str,
    config: str = 'nano',
    epochs: int = 2,
    batch_size: int = 8,
    lr: float = 3e-4
) -> dict[str, Any]:
    _validate_task(state, task_name)

    with _exclusive_job(state, 'specialize', f'SFT · {task_name}'):
        proj = _project(state)

        if not proj.has_pretrained_model:
            raise ApiError('Must pretrain generalist first or provide a pretrained checkpoint', status_code = 409)

        hp = _build_hp(state, config, epochs, batch_size, lr)

        try:
            res = proj.specialize(task_name, hp)
            _sync_state(state, proj)
            return res
        except ApiError:
            raise
        except KeyError as exc:
            raise ApiError(str(exc), status_code = 404)
        except Exception as exc:
            logger.exception('recap_specialize failed for %s', task_name)
            raise ApiError(str(exc), status_code = 500)

def recap_collect(
    state: AppState,
    task_name: str,
    iter_id: int,
    num_episodes: int = 2,
    env_id: str | None = None,
    policy_mode: str = 'auto',
    advantage_quantile: float | None = None,
    cond_scale: float | None = None,
    qgf_scale: float | None = None,
    max_steps: int | None = None,
    auto_label: bool = False
) -> dict[str, Any]:
    _validate_task(state, task_name)

    with _exclusive_job(state, 'collect', f'Collecting · {task_name} I{iter_id}'):
        proj = _project(state)

        try:
            res = proj.collect(
                task_name = task_name,
                iter_id = iter_id,
                num_episodes = num_episodes,
                env_id = env_id,
                policy_mode = policy_mode,
                advantage_quantile = advantage_quantile,
                cond_scale = cond_scale,
                qgf_scale = qgf_scale,
                max_steps = max_steps,
                auto_label = auto_label,
                batch_prefix = 'data'
            )
            _sync_state(state, proj)
            return res
        except FileNotFoundError as exc:
            raise ApiError(str(exc), status_code = 404)
        except Exception as exc:
            logger.exception('recap_collect failed for %s iter %d', task_name, iter_id)
            raise ApiError(f'Trajectory collection failed: {exc}', status_code = 500)

def simulate_collection(
    state: AppState,
    task_name: str,
    iter_id: int,
    num_episodes: int = 2,
    env_id: str | None = None,
    auto_label: bool = False
) -> dict[str, Any]:
    _validate_task(state, task_name)

    with _exclusive_job(state, 'simulate', f'Simulating · {task_name} I{iter_id}'):
        proj = _project(state)

        try:
            res = proj.collect(
                task_name = task_name,
                iter_id = iter_id,
                num_episodes = num_episodes,
                env_id = env_id,
                policy_mode = 'auto',
                auto_label = auto_label,
                batch_prefix = 'batch'
            )
            _sync_state(state, proj)
            return res
        except FileNotFoundError as exc:
            raise ApiError(str(exc), status_code = 404)
        except Exception as exc:
            logger.exception('simulate_collection failed for %s iter %d', task_name, iter_id)
            raise ApiError(f'Trajectory simulation failed: {exc}', status_code = 500)

def recap_iterate(
    state: AppState,
    task_name: str,
    iter_id: int,
    mode: str = 'promote',
    config: str = 'nano',
    epochs: int = 2,
    batch_size: int = 8,
    lr: float = 3e-4,
    use_value_expert: bool = False
) -> dict[str, Any]:
    _validate_task(state, task_name)
    label = f'RECAP → I{iter_id + 1} · {task_name}'

    with _exclusive_job(state, 'iterate', label):
        proj = _project(state)
        hp = _build_hp(state, config, epochs, batch_size, lr, use_value_expert = use_value_expert)

        try:
            res = proj.iterate(task_name, iter_id, mode = mode, hyperparams = hp)
            _sync_state(state, proj)
            return res
        except FileNotFoundError as exc:
            raise ApiError(str(exc), status_code = 404)
        except ValueError as exc:
            raise ApiError(str(exc), status_code = 409)
        except Exception as exc:
            logger.exception('recap_iterate failed for %s iter %d', task_name, iter_id)
            raise ApiError(str(exc), status_code = 500)
