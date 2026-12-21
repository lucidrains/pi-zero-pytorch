from __future__ import annotations

import time
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse

from pi_zero_pytorch.recap.env import env_registry
from pi_zero_pytorch.recap.schema import exists

from ..deps import get_state
from ..errors import ApiError
from ..models import DatasetMountRequest
from ..networks import describe_configs
from ..state import AppState
from ..storage import start_buffer_hydration

router = APIRouter()
WEB_UI_DIR = Path(__file__).parent.parent / 'web_ui'

@router.get('/', response_class = HTMLResponse)
async def get_index():
    html = (WEB_UI_DIR / 'index.html').read_text(encoding = 'utf-8')
    return HTMLResponse(
        content = html,
        status_code = 200,
        headers = {'Cache-Control': 'no-cache'}
    )

@router.get('/api/health')
async def get_health(state: AppState = Depends(get_state)):
    has_workspace = exists(state.recap_workspace) and state.recap_workspace.exists()
    return dict(
        status = 'ok',
        uptime_s = round(max(0., time.monotonic() - state.started_at), 2),
        mode = 'recap' if has_workspace else 'standalone',
        device = str(state.device),
        is_converting = bool(state.conversion_status.get('is_converting')),
        is_training = bool(state.training_state.get('is_training')),
        active_job = state.active_job,
        ws_clients = len(state.manager.active_connections)
    )

@router.get('/api/status')
async def get_status(state: AppState = Depends(get_state)):
    return state.conversion_status

@router.get('/api/training/status')
async def get_training_status(state: AppState = Depends(get_state)):
    return state.training_state

@router.get('/api/training/configs')
async def get_training_configs():
    return describe_configs()

@router.get('/api/envs')
async def list_environments():
    return dict(envs = env_registry.list_envs())

@router.get('/api/schema')
async def get_schema(state: AppState = Depends(get_state)):
    return state.schema.model_dump(mode = 'json')

@router.post('/api/datasets/mount')
async def mount_dataset(req: DatasetMountRequest, state: AppState = Depends(get_state)):
    raw_paths = list(req.paths or [])
    if req.path:
        raw_paths.append(req.path)

    if not raw_paths:
        raise ApiError('Provide a dataset path to mount', status_code = 400)

    resolved = []
    for raw in raw_paths:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            raise ApiError(f'Dataset path does not exist: {p}', status_code = 404)
        resolved.append(p)

    state.active_recap_context = {}
    start_buffer_hydration(state, resolved)
    return dict(status = 'ok', mounted = [str(p) for p in resolved])

@router.get('/api/system/info')
async def get_system_info(state: AppState = Depends(get_state)):
    has_workspace = exists(state.recap_workspace) and state.recap_workspace.exists()

    return dict(
        mode = 'recap' if has_workspace else 'standalone',
        engine = 'PiZeroSix',
        attached_pizero_six = exists(state.recap),
        has_attached_env = exists(state.env),
        device = str(state.device),
        video_dirs = [str(p) for p in state.video_dirs],
        num_views = int(state.num_views),
        active_value_network = state.active_value_network_name,
        has_value_network = exists(state.value_network),
        active_job = state.active_job,
        default_penalty = float(state.recap_config.get('task_fail_penalty', -10.)),
        schema = state.schema.model_dump(mode = 'json'),
        can_undo = bool(state.undo_stack),
        can_redo = bool(state.redo_stack)
    )
