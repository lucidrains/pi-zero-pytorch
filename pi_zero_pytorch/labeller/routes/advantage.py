from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends

from ..deps import get_state, get_store
from ..models import (
    AdvantageCalcRequest,
    FilenameRequest,
    InvalidateRequest,
    PipelineRunAllRequest
)
from ..state import AppState
from ..store import EpisodeStore
from ..training import (
    calculate_episode_advantage,
    calculate_episode_value,
    run_full_pipeline_sync
)

router = APIRouter()

@router.post('/api/returns/calculate')
async def calculate_returns(req: FilenameRequest, store: EpisodeStore = Depends(get_store)):
    returns = await asyncio.to_thread(lambda: store.recalculate_returns(store.resolve(req.filename)))
    return dict(status = 'ok', returns = returns)

@router.post('/api/episode/value/calculate')
async def episode_value_calculate(req: FilenameRequest, state: AppState = Depends(get_state)):
    return await calculate_episode_value(state, req.filename)

@router.post('/api/episode/advantage/calculate')
async def episode_advantage_calculate(req: AdvantageCalcRequest, state: AppState = Depends(get_state)):
    return await calculate_episode_advantage(
        state,
        req.filename,
        gamma = req.gamma,
        lam = req.lam,
        mode = req.mode,
        lookahead = req.lookahead
    )

@router.post('/api/advantage/quantiles')
async def calculate_advantage_quantiles(store: EpisodeStore = Depends(get_store)):
    def _run():
        return dict(
            status = 'ok',
            count = store.compute_advantage_quantiles(),
            stats = store.advantage_stats(quantile = 0.5)
        )

    return await asyncio.to_thread(_run)

@router.get('/api/advantage/stats')
async def get_advantage_stats(quantile: float = 0.5, store: EpisodeStore = Depends(get_store)):
    return await asyncio.to_thread(store.advantage_stats, quantile)

@router.post('/api/pipeline/run_all')
async def run_pipeline_all(req: PipelineRunAllRequest, state: AppState = Depends(get_state)):
    return await asyncio.to_thread(
        run_full_pipeline_sync,
        state,
        req.mode,
        req.lookahead,
        req.gamma,
        req.lam
    )

@router.post('/api/episode/invalidate')
async def invalidate_episode_timesteps(req: InvalidateRequest, store: EpisodeStore = Depends(get_store)):
    invalidated = await asyncio.to_thread(lambda: store.invalidate(store.resolve(req.filename), req.cutoff))
    return dict(status = 'ok', invalidated = invalidated)
