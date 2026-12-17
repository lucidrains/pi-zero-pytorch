from fastapi import APIRouter, Depends

from ..deps import get_state, get_store
from ..models import (
    AdvantageCalcRequest,
    FilenameRequest,
    InvalidateRequest,
)
from ..state import AppState
from ..store import EpisodeStore
from ..training import calculate_episode_advantage, calculate_episode_value

router = APIRouter()


@router.post("/api/returns/calculate")
async def calculate_returns(req: FilenameRequest, store: EpisodeStore = Depends(get_store)):
    returns = store.recalculate_returns(store.resolve(req.filename))
    return {"status": "ok", "returns": returns}


@router.post("/api/episode/value/calculate")
async def episode_value_calculate(req: FilenameRequest, state: AppState = Depends(get_state)):
    return await calculate_episode_value(state, req.filename)


@router.post("/api/episode/advantage/calculate")
async def episode_advantage_calculate(req: AdvantageCalcRequest, state: AppState = Depends(get_state)):
    return await calculate_episode_advantage(state, req.filename, req.gamma, req.lam)


@router.post("/api/advantage/quantiles")
async def calculate_advantage_quantiles(store: EpisodeStore = Depends(get_store)):
    count = store.compute_advantage_quantiles()
    return {"status": "ok", "count": count}


@router.post("/api/episode/invalidate")
async def invalidate_episode_timesteps(req: InvalidateRequest, store: EpisodeStore = Depends(get_store)):
    is_invalid = store.invalidate(store.resolve(req.filename), req.cutoff)
    return {"status": "ok", "invalidated": is_invalid}
