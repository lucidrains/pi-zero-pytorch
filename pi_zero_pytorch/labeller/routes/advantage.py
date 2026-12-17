from fastapi import APIRouter

from ..models import (
    AdvantageCalcRequest,
    FilenameRequest,
    InvalidateRequest,
)
from ..state import app_state
from ..store import store
from ..training import calculate_episode_advantage, calculate_episode_value

router = APIRouter()


@router.post("/api/returns/calculate")
async def calculate_returns(req: FilenameRequest):
    returns = store.recalculate_returns(store.resolve(req.filename))
    return {"status": "ok", "returns": returns}


@router.post("/api/episode/value/calculate")
async def episode_value_calculate(req: FilenameRequest):
    return await calculate_episode_value(app_state, req.filename)


@router.post("/api/episode/advantage/calculate")
async def episode_advantage_calculate(req: AdvantageCalcRequest):
    return await calculate_episode_advantage(app_state, req.filename, req.gamma, req.lam)


@router.post("/api/advantage/quantiles")
async def calculate_advantage_quantiles():
    count = store.compute_advantage_quantiles()
    return {"status": "ok", "count": count}


@router.post("/api/episode/invalidate")
async def invalidate_episode_timesteps(req: InvalidateRequest):
    is_invalid = store.invalidate(store.resolve(req.filename), req.cutoff)
    return {"status": "ok", "invalidated": is_invalid}
