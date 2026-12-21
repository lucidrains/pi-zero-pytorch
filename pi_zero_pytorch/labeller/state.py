from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from fastapi import WebSocket

from pi_zero_pytorch.recap.schema import DataSchema, exists

# websocket manager

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        stale = []

        for conn in list(self.active_connections):
            try:
                await conn.send_text(message)
            except Exception:
                stale.append(conn)

        for conn in stale:
            self.disconnect(conn)

    async def close_all(self):
        for conn in list(self.active_connections):
            try:
                await conn.close()
            except Exception:
                pass
        self.active_connections.clear()

# state defaults

def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def default_conversion_status(**overrides) -> dict[str, Any]:
    state = dict(
        is_converting = False,
        progress = 0,
        total = 0,
        current_video = '',
        error = None,
        generation = 0
    )
    state.update(overrides)
    return state

def default_training_state(**overrides) -> dict[str, Any]:
    state = dict(
        is_training = False,
        mode = None,
        config_name = None,
        current_epoch = 0,
        total_epochs = 0,
        current_step = 0,
        total_steps = 0,
        last_loss = 0.,
        val_loss = None,
        loss_history = [],
        val_loss_history = [],
        completed = False,
        cancelled = False,
        error = None
    )
    state.update(overrides)
    return state

# app state

@dataclass
class AppState:
    video_dirs: list[Path] = field(default_factory = list)
    cache_dir: Path = field(default_factory = lambda: Path('.cache/frames'))
    buffer_dir: Path = field(default_factory = lambda: Path('tmp/replay_buffer'))
    data_dir: Path = field(default_factory = lambda: Path('data'))

    replay_buffer: Any = None
    schema: DataSchema = field(default_factory = DataSchema)

    video_to_episode: dict[str, int] = field(default_factory = dict)
    video_to_path: dict[str, Path] = field(default_factory = dict)
    video_to_views: dict[str, list[Path]] = field(default_factory = dict)
    video_to_proprio: dict[str, Any] = field(default_factory = dict)
    video_to_source_dir: dict[str, Path] = field(default_factory = dict)
    video_to_local_name: dict[str, str] = field(default_factory = dict)
    video_to_instruction: dict[str, str] = field(default_factory = dict)
    video_to_reward_mode: dict[str, str] = field(default_factory = dict)
    video_to_uncertainty: dict[str, float] = field(default_factory = dict)
    viewpoints: dict[str, str] = field(default_factory = dict)
    num_views: int = 1

    value_network: Any = None
    active_value_network_name: str | None = None

    recap: Any = None
    recap_user_attached: bool = False
    recap_model_spec: dict[str, Any] | None = None
    env: Any = None
    recap_workspace: Path | None = None
    recap_config: dict[str, Any] = field(default_factory = dict)
    active_recap_context: dict[str, Any] = field(default_factory = dict)

    device: torch.device = field(default_factory = default_device)
    fast_mock: bool = field(default_factory = lambda: os.getenv('FAST_MOCK', 'false').lower() == 'true')

    conversion_status: dict[str, Any] = field(default_factory = default_conversion_status)
    training_state: dict[str, Any] = field(default_factory = default_training_state)
    training_cancel_event: threading.Event = field(default_factory = threading.Event)
    active_job: dict[str, Any] | None = None

    undo_stack: list[dict[str, Any]] = field(default_factory = list)
    redo_stack: list[dict[str, Any]] = field(default_factory = list)

    started_at: float = field(default_factory = time.monotonic)
    event_loop: asyncio.AbstractEventLoop | None = None

    manager: ConnectionManager = field(default_factory = ConnectionManager)
    store_lock: threading.RLock = field(default_factory = threading.RLock)
    conversion_lock: threading.Lock = field(default_factory = threading.Lock)
    training_lock: threading.Lock = field(default_factory = threading.Lock)
    recap_lock: threading.Lock = field(default_factory = threading.Lock)
    extract_locks: dict[str, threading.Lock] = field(default_factory = dict)
    extract_locks_guard: threading.Lock = field(default_factory = threading.Lock)

    def get_extract_lock(self, key: str) -> threading.Lock:
        with self.extract_locks_guard:
            lock = self.extract_locks.get(key)
            if not exists(lock):
                lock = threading.Lock()
                self.extract_locks[key] = lock
            return lock

    def broadcast_event(
        self,
        event_type: str,
        loop: asyncio.AbstractEventLoop | None = None,
        **payload
    ):
        target_loop = loop if exists(loop) else self.event_loop
        if not exists(target_loop) or target_loop.is_closed() or not target_loop.is_running():
            return

        if not self.manager.active_connections:
            return

        try:
            message = json.dumps(dict(type = event_type, **payload))
            asyncio.run_coroutine_threadsafe(self.manager.broadcast(message), target_loop)
        except RuntimeError:
            pass

app_state = AppState()
