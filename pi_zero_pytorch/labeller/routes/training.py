import asyncio
import logging
import threading

import torch
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from ..deps import get_state, get_store
from ..errors import ApiError
from ..models import FilenameRequest, PolicyTrainRequest, ValueTrainRequest
from ..networks import SmallValueNetwork
from ..state import AppState
from ..storage import safe_child_path
from ..store import EpisodeStore
from ..training import train_policy_network_thread, train_value_network_thread

logger = logging.getLogger(__name__)

router = APIRouter()


def _start_training_thread(state: AppState, store: EpisodeStore, target, mode: str, config_name: str):
    if not store.has_data:
        raise ApiError("ReplayBuffer not initialized", status_code=409)

    with state.training_lock:
        if state.training_state["is_training"]:
            raise ApiError("Training already in progress", status_code=409)
        state.training_state.update({
            "is_training": True,
            "mode": mode,
            "config_name": config_name,
            "current_epoch": 0,
            "total_epochs": 0,
            "current_step": 0,
            "total_steps": 0,
            "last_loss": 0.0,
            "loss_history": [],
            "completed": False,
            "error": None,
        })

    loop = asyncio.get_running_loop()
    threading.Thread(target=target, args=(state, config_name, loop), daemon=True).start()


@router.post("/api/value/train")
async def start_value_training(
    req: ValueTrainRequest,
    state: AppState = Depends(get_state),
    store: EpisodeStore = Depends(get_store),
):
    _start_training_thread(state, store, train_value_network_thread, "value", req.config)
    return {"status": "ok"}


@router.post("/api/recap/finetune")
async def start_policy_finetune(
    req: PolicyTrainRequest,
    state: AppState = Depends(get_state),
    store: EpisodeStore = Depends(get_store),
):
    _start_training_thread(state, store, train_policy_network_thread, "policy", req.config)
    return {"status": "ok"}


@router.websocket("/ws/training")
async def training_websocket(websocket: WebSocket):
    state: AppState = websocket.app.state.labeller
    await state.manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        state.manager.disconnect(websocket)


def _list_value_networks_sync(state: AppState) -> list[dict]:
    if not state.recap_workspace:
        return []

    networks_dir = state.recap_workspace / "value_networks"
    if not networks_dir.exists():
        return []

    networks = []
    for f in networks_dir.glob("*.pt"):
        try:
            checkpoint = torch.load(str(f), map_location="cpu", weights_only=False)
            networks.append({
                "filename": f.name,
                "config_name": checkpoint.get("config_name", "unknown"),
                "epochs": checkpoint.get("epochs", 0),
                "final_loss": float(checkpoint.get("final_loss", 0.0)),
                "timestamp": checkpoint.get("timestamp", ""),
                "active": f.name == state.active_value_network_name,
            })
        except Exception:
            logger.exception("failed to read checkpoint %s", f)

    networks.sort(key=lambda x: (x["timestamp"], x["filename"]), reverse=True)
    return networks


@router.get("/api/value/networks/list")
async def list_value_networks(state: AppState = Depends(get_state)):
    return await asyncio.to_thread(_list_value_networks_sync, state)


def _load_value_network_sync(state: AppState, filename: str) -> dict:
    if not state.recap_workspace:
        raise ApiError("RECAP workspace not set", status_code=409)

    networks_dir = state.recap_workspace / "value_networks"
    model_path = safe_child_path(networks_dir, filename)
    if not model_path.exists() or not model_path.is_file():
        raise ApiError("Model file not found", status_code=404)

    try:
        checkpoint = torch.load(str(model_path), map_location=state.device, weights_only=False)
        model = SmallValueNetwork(**checkpoint["config"]).to(state.device)
        model.load_state_dict(checkpoint["state_dict"])
        state.value_network = model
        state.active_value_network_name = filename
        return {"status": "ok", "config_name": checkpoint.get("config_name"), "filename": filename}
    except ApiError:
        raise
    except Exception as exc:
        logger.exception("failed to load value network %s", filename)
        raise ApiError(str(exc), status_code=500)


@router.post("/api/value/networks/load")
async def load_value_network(req: FilenameRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(_load_value_network_sync, state, req.filename)
