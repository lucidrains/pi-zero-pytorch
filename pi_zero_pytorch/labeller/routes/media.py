import asyncio
import json
import logging
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from ..deps import get_state, get_store
from ..errors import ApiError
from ..state import AppState
from ..storage import VIDEO_EXTENSIONS, extract_frames, frame_cache_key, get_video_path
from ..store import EpisodeStore

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/api/videos")
async def list_videos(store: EpisodeStore = Depends(get_store)):
    return store.video_infos()


@router.get("/api/viewpoints")
async def get_viewpoints(state: AppState = Depends(get_state)):
    search_dirs = list(state.video_dirs)
    if state.recap_workspace and state.recap_workspace.exists():
        search_dirs.append(state.recap_workspace)

    for vdir in search_dirs:
        vp_json = vdir / "viewpoints.json"
        if vp_json.exists() and vp_json.is_file():
            try:
                with open(vp_json, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                logger.exception("failed to parse %s", vp_json)
    return {"viewpoints": {}}


@router.get("/videos/{filename}/view/{view_idx}")
async def serve_video_view(filename: str, view_idx: int, state: AppState = Depends(get_state)):
    views = state.video_to_views.get(filename)
    if views and 0 <= view_idx < len(views) and views[view_idx].exists():
        return FileResponse(views[view_idx])
    raise ApiError(f"View {view_idx} for video {filename} not found", status_code=404)


@router.get("/videos/{filename}")
async def serve_video(filename: str, state: AppState = Depends(get_state)):
    if not state.video_dirs and not state.video_to_path and not state.video_to_views:
        raise ApiError("Video directories not set", status_code=409)

    views = state.video_to_views.get(filename)
    if views and views[0].exists():
        return FileResponse(views[0])

    candidates = [filename] + [f"{filename}.0{ext}" for ext in VIDEO_EXTENSIONS]
    for candidate in candidates:
        video_path = get_video_path(state, candidate)
        if video_path and video_path.exists():
            return FileResponse(video_path)

    raise ApiError(f"Video {filename} not found", status_code=404)


def _resolve_views(state: AppState, filename: str) -> List[Path]:
    """Return all view files for an episode base name, in view order."""
    registered = state.video_to_views.get(filename)
    if registered:
        existing = [p for p in registered if p.exists()]
        if existing:
            return existing

    views = []
    view_idx = 0
    while True:
        found = None
        for ext in VIDEO_EXTENSIONS:
            v_path = get_video_path(state, f"{filename}.{view_idx}{ext}")
            if v_path and v_path.exists():
                found = v_path
                break
        if found is None:
            break
        views.append(found)
        view_idx += 1

    if views:
        return views

    for ext in VIDEO_EXTENSIONS:
        single_path = get_video_path(state, f"{filename}{ext}")
        if single_path and single_path.exists():
            return [single_path]

    direct_path = get_video_path(state, filename)
    if direct_path and direct_path.exists():
        return [direct_path]

    return []


@router.get("/api/video/{filename}/frames")
async def get_video_frames(filename: str, state: AppState = Depends(get_state)):
    views = _resolve_views(state, filename)
    if not views:
        logger.warning("frames requested for unknown video %s", filename)
        raise ApiError(f"Video {filename} not found", status_code=404)

    all_frames = []
    for v_path in views:
        cache_key = frame_cache_key(v_path)
        cache_path = state.cache_dir / cache_key
        await asyncio.to_thread(extract_frames, v_path, cache_path)
        frames = sorted(f.name for f in cache_path.glob("*.jpg"))
        all_frames.append([f"/cache/{cache_key}/{f}" for f in frames])

    max_f = max((len(frames) for frames in all_frames), default=0)
    result = [
        [view[t] if t < len(view) else None for view in all_frames]
        for t in range(max_f)
    ]
    return {"frames": result}


@router.get("/api/video/{filename}/proprio")
async def get_video_proprio(filename: str, state: AppState = Depends(get_state)):
    """Proprioception data for an episode, always as a 2D [T, D] list."""
    proprio = state.video_to_proprio.get(filename)
    if proprio is None:
        return {"proprio": None, "dim_names": [], "num_dims": 0}

    if isinstance(proprio, list) and len(proprio) > 0:
        if not isinstance(proprio[0], list):
            proprio = [[v] for v in proprio]
        num_dims = len(proprio[0])
    else:
        num_dims = 0

    return {
        "proprio": proprio,
        "dim_names": [f"Joint {i}" for i in range(num_dims)],
        "num_dims": num_dims,
    }
