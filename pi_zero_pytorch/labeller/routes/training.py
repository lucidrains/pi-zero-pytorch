from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any

import torch
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from pi_zero_pytorch.recap.models import load_value_checkpoint
from pi_zero_pytorch.recap.schema import exists, read_json

from ..deps import get_state, get_store
from ..errors import ApiError
from ..models import FilenameRequest, PolicyTrainRequest, ValueTrainRequest
from ..state import AppState, default_training_state
from ..storage import safe_child_path
from ..store import EpisodeStore
from ..training import train_policy_network_thread, train_value_network_thread

logger = logging.getLogger(__name__)
router = APIRouter()

def _start_training_thread(
    state: AppState,
    store: EpisodeStore,
    target,
    mode: str,
    params: dict[str, Any]
):
    scope = params.get('data_scope', 'current')

    if scope == 'current' and not store.has_data:
        raise ApiError('ReplayBuffer not initialized', status_code = 409)

    if scope != 'current' and not exists(state.recap_workspace):
        raise ApiError('RECAP workspace required for multi-iteration data scope', status_code = 409)

    with state.training_lock:
        if state.training_state['is_training']:
            raise ApiError('Training already in progress', status_code = 409)

        state.training_cancel_event.clear()
        state.training_state.update(
            default_training_state(
                is_training = True,
                mode = mode,
                config_name = params.get('config', 'small')
            )
        )

    threading.Thread(
        target = target,
        args = (state, params, asyncio.get_running_loop()),
        daemon = True
    ).start()

@router.post('/api/value/train')
async def start_value_training(
    req: ValueTrainRequest,
    state: AppState = Depends(get_state),
    store: EpisodeStore = Depends(get_store)
):
    _start_training_thread(state, store, train_value_network_thread, 'value', req.model_dump())
    return dict(status = 'ok')

@router.post('/api/recap/finetune')
async def start_policy_finetune(
    req: PolicyTrainRequest,
    state: AppState = Depends(get_state),
    store: EpisodeStore = Depends(get_store)
):
    _start_training_thread(state, store, train_policy_network_thread, 'policy', req.model_dump())
    return dict(status = 'ok')

@router.post('/api/training/cancel')
async def cancel_training(state: AppState = Depends(get_state)):
    running = bool(state.training_state.get('is_training'))
    if running:
        state.training_cancel_event.set()
    return dict(status = 'ok', was_running = running)

@router.websocket('/ws/training')
async def training_websocket(websocket: WebSocket):
    state: AppState = websocket.app.state.labeller
    if not exists(state.event_loop):
        state.event_loop = asyncio.get_running_loop()

    await state.manager.connect(websocket)

    try:
        snapshot = dict(
            type = 'snapshot',
            training_state = dict(state.training_state),
            active_job = dict(state.active_job) if exists(state.active_job) else None,
            conversion_status = dict(state.conversion_status)
        )
        await websocket.send_text(json.dumps(snapshot))

        while True:
            raw = await websocket.receive_text()
            if raw == 'ping' or '"ping"' in raw:
                await websocket.send_text('{"type":"pong"}')
    except WebSocketDisconnect:
        state.manager.disconnect(websocket)
    except Exception:
        state.manager.disconnect(websocket)

def _read_value_meta(ckpt_path) -> dict | None:
    meta_path = ckpt_path.with_name(f'{ckpt_path.stem}.meta.json')
    meta = read_json(meta_path)
    if isinstance(meta, dict):
        return meta

    ckpt = torch.load(str(ckpt_path), map_location = 'cpu', weights_only = False)
    if not isinstance(ckpt, dict):
        return None

    meta = dict(
        config_name = ckpt.get('config_name', 'unknown'),
        epochs = ckpt.get('epochs', 0),
        final_loss = float(ckpt.get('final_loss', 0.)),
        val_loss = ckpt.get('val_loss'),
        timestamp = ckpt.get('timestamp', '')
    )
    try:
        meta_path.write_text(json.dumps(meta, indent = 2), encoding = 'utf-8')
    except OSError:
        pass
    return meta

def _list_value_networks_sync(state: AppState) -> list[dict]:
    if not exists(state.recap_workspace):
        return []

    networks_dir = state.recap_workspace / 'value_networks'
    if not networks_dir.exists():
        return []

    networks = []

    for f in networks_dir.glob('*.pt'):
        try:
            meta = _read_value_meta(f)
            if not exists(meta):
                continue

            networks.append(dict(
                filename = f.name,
                config_name = meta.get('config_name', 'unknown'),
                epochs = meta.get('epochs', 0),
                final_loss = float(meta.get('final_loss', 0.)),
                val_loss = meta.get('val_loss'),
                timestamp = meta.get('timestamp', ''),
                active = (f.name == state.active_value_network_name)
            ))
        except Exception:
            logger.exception('failed to read checkpoint %s', f)

    return sorted(networks, key = lambda x: (x['timestamp'], x['filename']), reverse = True)

@router.get('/api/value/networks/list')
async def list_value_networks(state: AppState = Depends(get_state)):
    return await asyncio.to_thread(_list_value_networks_sync, state)

def _load_value_network_sync(state: AppState, filename: str) -> dict:
    if not exists(state.recap_workspace):
        raise ApiError('RECAP workspace not set', status_code = 409)

    model_path = safe_child_path(state.recap_workspace / 'value_networks', filename)
    if not model_path.is_file():
        raise ApiError('Model file not found', status_code = 404)

    try:
        model, ckpt = load_value_checkpoint(model_path, device = state.device)
        state.value_network = model
        state.active_value_network_name = filename
        return dict(
            status = 'ok',
            config_name = ckpt.get('config_name'),
            filename = filename
        )
    except ApiError:
        raise
    except Exception as exc:
        logger.exception('failed to load value network %s', filename)
        raise ApiError(str(exc), status_code = 500)

@router.post('/api/value/networks/load')
async def load_value_network(req: FilenameRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(_load_value_network_sync, state, req.filename)
