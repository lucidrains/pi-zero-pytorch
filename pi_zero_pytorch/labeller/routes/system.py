from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse

from ..deps import get_state
from ..networks import describe_configs
from ..state import AppState

router = APIRouter()

WEB_UI_DIR = Path(__file__).parent.parent / "web_ui"


@router.get("/", response_class=HTMLResponse)
async def get_index():
    return HTMLResponse(content=(WEB_UI_DIR / "index.html").read_text(encoding="utf-8"), status_code=200)


@router.get("/api/status")
async def get_status(state: AppState = Depends(get_state)):
    return state.conversion_status


@router.get("/api/training/status")
async def get_training_status(state: AppState = Depends(get_state)):
    return state.training_state


@router.get("/api/training/configs")
async def get_training_configs():
    return describe_configs()


@router.get("/api/system/info")
async def get_system_info(state: AppState = Depends(get_state)):
    return {
        "mode": "recap" if (state.recap_workspace and state.recap_workspace.exists()) else "standalone",
        "device": str(state.device),
        "video_dirs": [str(p) for p in state.video_dirs],
        "num_views": int(state.num_views),
        "active_value_network": state.active_value_network_name,
        "has_value_network": state.value_network is not None,
        "default_penalty": float(state.recap_config.get("task_fail_penalty", -50.0)),
    }
