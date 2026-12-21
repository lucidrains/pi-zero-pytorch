from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from pi_zero_pytorch.recap.engine import RecapProject
from pi_zero_pytorch.recap.schema import exists

from .errors import ApiError
from .routes import router
from .state import AppState, app_state

def bind_pizero_six(
    state: AppState,
    recap,
    env = None
) -> AppState:
    state.recap = recap
    state.recap_user_attached = True

    if exists(env):
        state.env = env

    workspace = Path(recap.workspace_folder)
    workspace.mkdir(parents = True, exist_ok = True)
    state.recap_workspace = workspace

    device = recap.unwrapped_actor.device
    proj = RecapProject(
        workspace,
        device = device,
        recap = recap,
        env = state.env
    )

    state.recap_config = proj.config.to_raw_dict()
    state.device = device
    state.value_network = recap.unwrapped_critic
    state.active_value_network_name = 'PiZeroSix critic'
    return state

def create_app(
    state: AppState | None = None,
    recap = None,
    env = None,
    cache_dir: str | Path | None = None,
    buffer_dir: str | Path | None = None
) -> FastAPI:
    if not exists(state):
        state = AppState() if exists(recap) else app_state

    if exists(cache_dir):
        state.cache_dir = Path(cache_dir)

    if exists(buffer_dir):
        state.buffer_dir = Path(buffer_dir)

    if exists(recap):
        bind_pizero_six(state, recap = recap, env = env)
    elif exists(env):
        state.env = env

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.event_loop = asyncio.get_running_loop()
        try:
            yield
        finally:
            state.training_cancel_event.set()
            await state.manager.close_all()
            state.event_loop = None

    app = FastAPI(
        title = 'π₀ RECAP Studio & Trajectory Labeller',
        lifespan = lifespan
    )
    app.state.labeller = state
    app.add_middleware(GZipMiddleware, minimum_size = 1024)

    @app.middleware('http')
    async def studio_http_middleware(request: Request, call_next):
        req_id = uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        t0 = time.perf_counter()

        response = await call_next(request)

        elapsed_ms = (time.perf_counter() - t0) * 1000.
        response.headers['X-Request-Id'] = req_id
        response.headers['X-Process-Time-Ms'] = f'{elapsed_ms:.2f}'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'

        path = request.url.path
        if 'Cache-Control' not in response.headers:
            if path.startswith('/cache/'):
                response.headers['Cache-Control'] = 'public, max-age=31536000, immutable'
            elif path.startswith('/ui/'):
                response.headers['Cache-Control'] = 'no-cache'

        return response

    app.include_router(router)

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        req_id = getattr(request.state, 'request_id', None)
        payload = dict(error = exc.message)
        if exists(req_id):
            payload['request_id'] = req_id
        return JSONResponse(payload, status_code = exc.status_code)

    state.cache_dir.mkdir(parents = True, exist_ok = True)

    ui_dir = Path(__file__).parent / 'web_ui'
    app.mount('/cache', StaticFiles(directory = str(state.cache_dir)), name = 'cache')
    app.mount('/ui', StaticFiles(directory = str(ui_dir)), name = 'ui')
    return app
