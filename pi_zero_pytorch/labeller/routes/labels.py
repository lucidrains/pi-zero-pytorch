import asyncio
import io
import json
import time
import zipfile

import numpy as np
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from ..deps import get_state, get_store
from ..models import (
    ActionUpdateRequest,
    FilenameRequest,
    InterventionRequest,
    LabelRequest,
    TaskAssignRequest,
)
from ..state import AppState
from ..store import EpisodeStore

router = APIRouter()


@router.get("/api/tasks")
async def get_tasks(state: AppState = Depends(get_state)):
    if not state.recap_config:
        return []

    return [
        {
            "id": task_name,
            "name": task_name.replace("_", " ").title(),
            "max_duration": config.get("max_episode_length", 0),
            "pretrain": config.get("pretrain", {}),
            "finetune": config.get("finetune", {}),
        }
        for task_name, config in state.recap_config.get("tasks", {}).items()
    ]


@router.get("/api/labels")
async def get_all_labels(store: EpisodeStore = Depends(get_store)):
    return store.all_labels()


@router.post("/api/label")
async def label_video(req: LabelRequest, store: EpisodeStore = Depends(get_store)):
    episode_id = store.resolve(req.filename)
    returns = store.label(episode_id, req.timestep, req.success, req.penalty)
    return {"status": "ok", "returns": returns}


@router.post("/api/label/reset")
async def reset_label(req: FilenameRequest, store: EpisodeStore = Depends(get_store)):
    store.reset(store.resolve(req.filename))
    return {"status": "ok"}


@router.post("/api/label/intervention")
async def label_intervention(req: InterventionRequest, store: EpisodeStore = Depends(get_store)):
    episode_id = store.resolve(req.filename)
    result = store.mark_intervention(episode_id, req.timestep)
    return {"status": "ok", "is_expert_intervention": True, **result}


@router.post("/api/label/intervention/clear")
async def clear_intervention(req: FilenameRequest, store: EpisodeStore = Depends(get_store)):
    episode_id = store.resolve(req.filename)
    result = store.clear_intervention(episode_id)
    return {"status": "ok", "is_expert_intervention": False, **result}


@router.post("/api/episode/task")
async def assign_task(req: TaskAssignRequest, store: EpisodeStore = Depends(get_store)):
    store.assign_task(store.resolve(req.filename), req.task_id)
    return {"status": "ok"}


@router.get("/api/video/{filename}/action/{timestep}")
async def get_action(filename: str, timestep: int, store: EpisodeStore = Depends(get_store)):
    episode_id = store.resolve(filename)
    return {
        "action": store.get_action(episode_id, timestep),
        "horizon": store.ACTION_HORIZON,
        "dim": store.ACTION_DIM,
    }


@router.post("/api/video/{filename}/action/{timestep}")
async def update_action(
    filename: str,
    timestep: int,
    req: ActionUpdateRequest,
    store: EpisodeStore = Depends(get_store),
):
    episode_id = store.resolve(filename)
    store.set_action(episode_id, timestep, req.action)
    return {"status": "ok", "action": req.action}


def _build_export_zip(state: AppState, store: EpisodeStore, timestamp: int) -> io.BytesIO:
    data_dict, meta_data_dict = store.export_arrays()
    metadata = {
        "video_to_index": state.video_to_episode,
        "config": state.recap_config,
        "timestamp": timestamp,
    }
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for arc_name, arrays in (("data.npz", data_dict), ("meta_data.npz", meta_data_dict)):
            npz_buffer = io.BytesIO()
            np.savez(npz_buffer, **arrays)
            zip_file.writestr(arc_name, npz_buffer.getvalue())
        zip_file.writestr("metadata.json", json.dumps(metadata, indent=2))
    zip_buffer.seek(0)
    return zip_buffer


@router.get("/api/export")
async def export_labels(
    state: AppState = Depends(get_state),
    store: EpisodeStore = Depends(get_store),
):
    # Ensure buffer exists before streaming
    _ = store.buffer
    timestamp = int(time.time())
    zip_filename = f"labels_export_{timestamp}.zip"
    zip_buffer = await asyncio.to_thread(_build_export_zip, state, store, timestamp)
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{zip_filename}"'},
    )
