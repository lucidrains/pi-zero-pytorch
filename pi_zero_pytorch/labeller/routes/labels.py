from __future__ import annotations

import asyncio
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from pi_zero_pytorch.recap.adapters import export_to_pizero_six_buffer

from ..deps import get_state, get_store
from ..errors import ApiError
from ..models import (
    ActionUpdateRequest,
    ExportBufferRequest,
    FilenameRequest,
    InstructionRequest,
    InterventionRequest,
    InterventionSegmentRequest,
    LabelRequest,
    TaskAssignRequest,
    TaskCreateRequest
)
from ..recap import create_or_update_task, delete_task
from ..state import AppState
from ..store import EpisodeStore

router = APIRouter()

@router.get('/api/tasks')
async def get_tasks(state: AppState = Depends(get_state)):
    if not state.recap_config:
        return []

    default_penalty = state.recap_config.get('task_fail_penalty', -10.)
    default_env = state.recap_config.get('default_env_id', 'reacher2d')

    return [
        dict(
            id = name,
            name = name.replace('_', ' ').title(),
            instruction = cfg.get('instruction') or name.replace('_', ' '),
            max_duration = cfg.get('max_episode_length', 0),
            fail_penalty = cfg.get('fail_penalty', default_penalty),
            reward_mode = cfg.get('reward_mode', 'sparse_time'),
            env_id = cfg.get('env_id') or default_env,
            pretrain = cfg.get('pretrain', {}),
            finetune = cfg.get('finetune', {})
        )
        for name, cfg in state.recap_config.get('tasks', {}).items()
    ]

@router.post('/api/tasks')
async def create_task_route(req: TaskCreateRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(create_or_update_task, state, req.model_dump())

@router.delete('/api/tasks/{task_id}')
async def delete_task_route(task_id: str, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(delete_task, state, task_id)

@router.get('/api/labels')
async def get_all_labels(store: EpisodeStore = Depends(get_store)):
    return await asyncio.to_thread(store.all_labels)

@router.post('/api/label')
async def label_video(req: LabelRequest, store: EpisodeStore = Depends(get_store)):
    def _run():
        episode_id = store.resolve(req.filename)
        returns = store.label(
            episode_id,
            req.timestep,
            req.success,
            req.penalty,
            reward_mode = req.reward_mode
        )
        return dict(status = 'ok', returns = returns)

    return await asyncio.to_thread(_run)

@router.post('/api/label/reset')
async def reset_label(req: FilenameRequest, store: EpisodeStore = Depends(get_store)):
    await asyncio.to_thread(lambda: store.reset(store.resolve(req.filename)))
    return dict(status = 'ok')

@router.post('/api/label/undo')
async def undo_label(store: EpisodeStore = Depends(get_store)):
    return await asyncio.to_thread(store.undo)

@router.post('/api/label/redo')
async def redo_label(store: EpisodeStore = Depends(get_store)):
    return await asyncio.to_thread(store.redo)

@router.post('/api/label/intervention')
async def label_intervention(req: InterventionRequest, store: EpisodeStore = Depends(get_store)):
    def _run():
        episode_id = store.resolve(req.filename)
        res = store.mark_intervention(episode_id, req.timestep, start_timestep = req.start_timestep)
        return dict(status = 'ok', **res)

    return await asyncio.to_thread(_run)

@router.post('/api/label/intervention/segment')
async def label_intervention_segment(req: InterventionSegmentRequest, store: EpisodeStore = Depends(get_store)):
    def _run():
        episode_id = store.resolve(req.filename)
        res = store.set_intervention_segment(
            episode_id,
            req.start_timestep,
            req.end_timestep,
            value = req.value
        )
        return dict(status = 'ok', **res)

    return await asyncio.to_thread(_run)

@router.post('/api/label/intervention/clear')
async def clear_intervention(req: FilenameRequest, store: EpisodeStore = Depends(get_store)):
    def _run():
        res = store.clear_intervention(store.resolve(req.filename))
        return dict(status = 'ok', is_expert_intervention = False, **res)

    return await asyncio.to_thread(_run)

@router.post('/api/episode/task')
async def assign_task(req: TaskAssignRequest, store: EpisodeStore = Depends(get_store)):
    await asyncio.to_thread(lambda: store.assign_task(store.resolve(req.filename), req.task_id))
    return dict(status = 'ok')

@router.post('/api/episode/instruction')
async def set_episode_instruction(req: InstructionRequest, store: EpisodeStore = Depends(get_store)):
    instruction = await asyncio.to_thread(lambda: store.set_instruction(store.resolve(req.filename), req.instruction))
    return dict(status = 'ok', instruction = instruction)

@router.get('/api/video/{filename}/action/{timestep}')
async def get_action(
    filename: str,
    timestep: int,
    chunk_offset: int = 0,
    state: AppState = Depends(get_state),
    store: EpisodeStore = Depends(get_store)
):
    eid = store.resolve(filename)
    return dict(
        action = store.get_action(eid, timestep, chunk_offset = chunk_offset),
        chunk = store.get_action_chunk(eid, timestep),
        horizon = store.ACTION_HORIZON,
        dim = store.ACTION_DIM,
        dim_names = state.schema.resolved_action_names()[: store.ACTION_DIM],
        chunk_offset = chunk_offset
    )

@router.post('/api/video/{filename}/action/{timestep}')
async def update_action(
    filename: str,
    timestep: int,
    req: ActionUpdateRequest,
    store: EpisodeStore = Depends(get_store)
):
    await asyncio.to_thread(
        lambda: store.set_action(store.resolve(filename), timestep, req.action, chunk_offset = req.chunk_offset)
    )
    return dict(status = 'ok', action = req.action)

def _build_export_zip(state: AppState, store: EpisodeStore, timestamp: int) -> io.BytesIO:
    data_dict, meta_dict = store.export_arrays()
    metadata = dict(
        video_to_index = state.video_to_episode,
        instructions = state.video_to_instruction,
        schema = state.schema.model_dump(mode = 'json'),
        config = state.recap_config,
        timestamp = timestamp
    )

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        for arc_name, arrays in (('data.npz', data_dict), ('meta_data.npz', meta_dict)):
            npz_buf = io.BytesIO()
            np.savez(npz_buf, **arrays)
            zf.writestr(arc_name, npz_buf.getvalue())

        zf.writestr('metadata.json', json.dumps(metadata, indent = 2))

    zip_buf.seek(0)
    return zip_buf

@router.get('/api/export')
async def export_labels(state: AppState = Depends(get_state), store: EpisodeStore = Depends(get_store)):
    _ = store.buffer
    ts = int(time.time())
    zip_buf = await asyncio.to_thread(_build_export_zip, state, store, ts)

    return StreamingResponse(
        zip_buf,
        media_type = 'application/zip',
        headers = {'Content-Disposition': f'attachment; filename="labels_export_{ts}.zip"'}
    )

@router.post('/api/export/replay_buffer')
async def export_pizero_replay_buffer(
    req: ExportBufferRequest,
    state: AppState = Depends(get_state),
    store: EpisodeStore = Depends(get_store)
):
    buf = store.buffer
    dest = Path(req.dest_path).expanduser()

    if not dest.is_absolute():
        dest = ((state.recap_workspace or Path.cwd()) / dest).resolve()

    try:
        summary = await asyncio.to_thread(
            export_to_pizero_six_buffer,
            buf,
            dest,
            state.schema,
            req.exclude_invalidated
        )
        return dict(status = 'ok', **summary)
    except ValueError as exc:
        raise ApiError(str(exc), status_code = 409)
    except Exception as exc:
        raise ApiError(str(exc), status_code = 500)
