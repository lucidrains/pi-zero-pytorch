import asyncio
import threading

from fastapi import APIRouter, Depends

from ..deps import get_state
from ..errors import ApiError
from ..models import LoadDataRequest, RecapIterRequest, RecapTaskRequest
from ..recap import (
    get_recap_state,
    recap_collect,
    recap_iterate,
    recap_pretrain,
    recap_specialize,
    simulate_collection,
)
from ..state import AppState
from ..storage import init_replay_buffer, safe_child_path

router = APIRouter()


@router.get("/api/recap/state")
async def recap_state(state: AppState = Depends(get_state)):
    return get_recap_state(state)


@router.post("/api/recap/pretrain")
async def recap_pretrain_route(state: AppState = Depends(get_state)):
    return await asyncio.to_thread(recap_pretrain, state)


@router.post("/api/recap/specialize")
async def recap_specialize_route(req: RecapTaskRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(recap_specialize, state, req.task_name)


@router.post("/api/recap/collect")
async def recap_collect_route(req: RecapIterRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(recap_collect, state, req.task_name, req.iter_id)


@router.post("/api/recap/iterate")
async def recap_iterate_route(req: RecapIterRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(recap_iterate, state, req.task_name, req.iter_id)


@router.post("/api/recap/simulate_collection")
async def simulate_collection_route(req: RecapIterRequest, state: AppState = Depends(get_state)):
    """Simulate collecting a new batch of rollouts for a task/iteration."""
    return await asyncio.to_thread(simulate_collection, state, req.task_name, req.iter_id)


@router.post("/api/recap/load_data")
async def recap_load_data(req: LoadDataRequest, state: AppState = Depends(get_state)):
    """Mount a workspace data folder into the labeller's replay buffer."""
    if not state.recap_workspace:
        raise ApiError("RECAP workspace not configured", status_code=409)

    if req.is_pretrained:
        target_dir = safe_child_path(state.recap_workspace, "pretrained_data")
    else:
        if not req.task_name or req.iter_id is None or not req.data_id:
            raise ApiError("Missing required parameters")
        target_dir = safe_child_path(state.recap_workspace, req.task_name, str(req.iter_id), req.data_id)

    if not target_dir.exists() or not target_dir.is_dir():
        raise ApiError(f"Data directory {target_dir} does not exist", status_code=404)

    next_gen = state.conversion_status.get("generation", 0) + 1
    state.video_dirs = [target_dir]
    state.conversion_status.update({
        "is_converting": True,
        "progress": 0,
        "total": 0,
        "current_video": "",
        "error": None,
        "generation": next_gen,
    })

    threading.Thread(
        target=init_replay_buffer,
        args=(state, [target_dir], next_gen),
        daemon=True,
    ).start()

    return {"status": "ok", "video_dir": str(target_dir)}
