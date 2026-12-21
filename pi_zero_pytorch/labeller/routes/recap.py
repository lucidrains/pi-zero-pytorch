from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, Body, Depends

from pi_zero_pytorch.recap.engine import RecapProject
from pi_zero_pytorch.recap.schema import exists

from ..deps import get_state
from ..errors import ApiError
from ..models import (
    DatasetImportRequest,
    LoadDataRequest,
    RecapIterRequest,
    RecapPretrainRequest,
    RecapTaskRequest
)
from ..recap import (
    get_recap_state,
    get_task_metrics,
    recap_collect,
    recap_iterate,
    recap_pretrain,
    recap_specialize,
    simulate_collection
)
from ..state import AppState
from ..storage import safe_child_path, start_buffer_hydration

router = APIRouter()

@router.get('/api/recap/state')
async def recap_state(state: AppState = Depends(get_state)):
    return await asyncio.to_thread(get_recap_state, state)

@router.get('/api/recap/metrics/{task_name}')
async def recap_task_metrics(task_name: str, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(get_task_metrics, state, task_name)

@router.post('/api/recap/pretrain')
async def recap_pretrain_route(
    req: RecapPretrainRequest | None = Body(default = None),
    state: AppState = Depends(get_state)
):
    body = req or RecapPretrainRequest()
    return await asyncio.to_thread(
        recap_pretrain,
        state,
        body.config,
        body.epochs,
        body.batch_size,
        body.lr,
        body.use_value_expert
    )

@router.post('/api/recap/specialize')
async def recap_specialize_route(req: RecapTaskRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(
        recap_specialize,
        state,
        req.task_name,
        req.config,
        req.epochs,
        req.batch_size,
        req.lr
    )

@router.post('/api/recap/collect')
async def recap_collect_route(req: RecapIterRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(
        recap_collect,
        state,
        req.task_name,
        req.iter_id,
        req.num_episodes,
        req.env_id,
        req.policy_mode,
        req.advantage_quantile,
        req.cond_scale,
        req.qgf_scale,
        req.max_steps,
        req.auto_label
    )

@router.post('/api/recap/iterate')
async def recap_iterate_route(req: RecapIterRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(
        recap_iterate,
        state,
        req.task_name,
        req.iter_id,
        req.mode,
        req.config,
        req.epochs,
        req.batch_size,
        req.lr,
        req.use_value_expert
    )

@router.post('/api/recap/simulate_collection')
async def simulate_collection_route(req: RecapIterRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(
        simulate_collection,
        state,
        req.task_name,
        req.iter_id,
        req.num_episodes,
        req.env_id,
        req.auto_label
    )

@router.post('/api/datasets/import')
async def import_dataset_route(req: DatasetImportRequest, state: AppState = Depends(get_state)):
    if not exists(state.recap_workspace):
        raise ApiError('RECAP workspace not configured', status_code = 409)

    proj = RecapProject(
        state.recap_workspace,
        device = state.device,
        recap = state.recap,
        env = state.env
    )

    try:
        dest = await asyncio.to_thread(
            proj.import_dataset,
            req.source_path,
            req.target,
            req.task_name,
            req.iter_id,
            req.copy_files
        )
        return dict(status = 'ok', imported_to = str(dest))
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code = 404)
    except ValueError as exc:
        raise ApiError(str(exc), status_code = 400)

@router.post('/api/recap/load_data')
async def recap_load_data(req: LoadDataRequest, state: AppState = Depends(get_state)):
    if not exists(state.recap_workspace):
        raise ApiError('RECAP workspace not configured', status_code = 409)

    if req.is_pretrained:
        target_dir = safe_child_path(state.recap_workspace, 'pretrained_data')
        if not target_dir.exists() and exists(state.recap) and exists(state.recap.pretrain_data):
            if hasattr(state.recap.pretrain_data, 'folder'):
                ext = Path(state.recap.pretrain_data.folder)
                if ext.exists():
                    target_dir = ext

        state.active_recap_context = dict(is_pretrained = True)
    else:
        if not req.task_name or not exists(req.iter_id) or not req.data_id:
            raise ApiError('Missing required parameters')

        target_dir = safe_child_path(state.recap_workspace, req.task_name, str(req.iter_id), req.data_id)
        state.active_recap_context = dict(
            is_pretrained = False,
            task_name = req.task_name,
            iter_id = req.iter_id,
            data_id = req.data_id
        )

    if not target_dir.is_dir():
        raise ApiError(f'Data directory {target_dir} does not exist', status_code = 404)

    start_buffer_hydration(state, [target_dir])
    return dict(status = 'ok', video_dir = str(target_dir))
