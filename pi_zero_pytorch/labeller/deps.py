from fastapi import Depends, Request

from .state import AppState
from .store import EpisodeStore


def get_state(request: Request) -> AppState:
    return request.app.state.labeller


def get_store(state: AppState = Depends(get_state)) -> EpisodeStore:
    return EpisodeStore(state)
