from __future__ import annotations

import asyncio
import logging
import mimetypes
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from pi_zero_pytorch.recap.adapters import VIDEO_EXTENSIONS
from pi_zero_pytorch.recap.schema import exists, read_json

from ..deps import get_state, get_store
from ..errors import ApiError
from ..state import AppState
from ..storage import extract_frames, frame_cache_key, get_video_path
from ..store import EpisodeStore

logger = logging.getLogger(__name__)
router = APIRouter()

@router.get('/api/videos')
async def list_videos(store: EpisodeStore = Depends(get_store)):
    return store.video_infos()

@router.get('/api/viewpoints')
async def get_viewpoints(state: AppState = Depends(get_state)):
    if state.viewpoints:
        return dict(viewpoints = state.viewpoints)

    dirs = list(state.video_dirs)
    if exists(state.recap_workspace) and state.recap_workspace.exists():
        dirs.append(state.recap_workspace)

    for d in dirs:
        data = read_json(d / 'viewpoints.json')
        if isinstance(data, dict):
            return data

    return dict(viewpoints = {})

def _video_response(path: Path) -> FileResponse:
    media_type = mimetypes.guess_type(str(path))[0] or 'video/mp4'
    return FileResponse(
        path,
        media_type = media_type,
        headers = {
            'Accept-Ranges': 'bytes',
            'Cache-Control': 'private, max-age=3600'
        }
    )

@router.get('/videos/{filename}/view/{view_idx}')
async def serve_video_view(filename: str, view_idx: int, state: AppState = Depends(get_state)):
    views = state.video_to_views.get(filename)
    if views and 0 <= view_idx < len(views) and views[view_idx].exists():
        return _video_response(views[view_idx])

    raise ApiError(f'View {view_idx} for video {filename} not found', status_code = 404)

@router.get('/videos/{filename}')
async def serve_video(filename: str, state: AppState = Depends(get_state)):
    if not (state.video_dirs or state.video_to_path or state.video_to_views):
        raise ApiError('Video directories not set', status_code = 409)

    views = state.video_to_views.get(filename)
    if views and views[0].exists():
        return _video_response(views[0])

    candidates = (filename, *(f'{filename}.0{ext}' for ext in VIDEO_EXTENSIONS))
    for cand in candidates:
        vp = get_video_path(state, cand)
        if exists(vp) and vp.exists():
            return _video_response(vp)

    raise ApiError(f'Video {filename} not found', status_code = 404)

def _resolve_views(state: AppState, filename: str) -> list[Path]:
    registered = [p for p in state.video_to_views.get(filename, []) if p.exists()]
    if registered:
        return registered

    views = []
    idx = 0

    while True:
        found = None
        for ext in VIDEO_EXTENSIONS:
            cand = get_video_path(state, f'{filename}.{idx}{ext}')
            if exists(cand) and cand.exists():
                found = cand
                break

        if not exists(found):
            break

        views.append(found)
        idx += 1

    if views:
        return views

    for cand in (*(f'{filename}{ext}' for ext in VIDEO_EXTENSIONS), filename):
        vp = get_video_path(state, cand)
        if exists(vp) and vp.exists():
            return [vp]

    return []

@router.get('/api/video/{filename}/frames')
async def get_video_frames(filename: str, state: AppState = Depends(get_state)):
    views = _resolve_views(state, filename)
    if not views:
        raise ApiError(f'Video {filename} not found', status_code = 404)

    async def extract_view(vp: Path) -> list[str]:
        key = frame_cache_key(vp)
        cpath = state.cache_dir / key
        lock = state.get_extract_lock(key)
        await asyncio.to_thread(extract_frames, vp, cpath, lock)
        return [f'/cache/{key}/{f.name}' for f in sorted(cpath.glob('*.jpg'))]

    all_frames = list(await asyncio.gather(*(extract_view(vp) for vp in views)))

    max_f = max((len(f) for f in all_frames), default = 0)
    frames = [
        [view[t] if t < len(view) else None for view in all_frames]
        for t in range(max_f)
    ]
    return dict(frames = frames)

@router.get('/api/video/{filename}/proprio')
async def get_video_proprio(filename: str, state: AppState = Depends(get_state)):
    proprio = state.video_to_proprio.get(filename)
    if not exists(proprio):
        return dict(proprio = None, dim_names = [], num_dims = 0)

    if isinstance(proprio, list) and proprio:
        if not isinstance(proprio[0], list):
            proprio = [[v] for v in proprio]
        num_dims = len(proprio[0])
    else:
        num_dims = 0

    dim_names = state.schema.resolved_proprio_names()
    if len(dim_names) < num_dims:
        dim_names = [f'Joint {i}' for i in range(num_dims)]

    return dict(
        proprio = proprio,
        dim_names = dim_names[:num_dims],
        num_dims = num_dims
    )
