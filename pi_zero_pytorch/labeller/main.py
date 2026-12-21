from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import click
import uvicorn

from pi_zero_pytorch.recap.schema import exists

from .app import bind_pizero_six, create_app
from .config import load_recap_config
from .networks import VALUE_NETWORK_CONFIGS, SmallValueNetwork
from .state import AppState, app_state
from .storage import start_buffer_hydration

logger = logging.getLogger(__name__)

def launch_server(
    host: str = '0.0.0.0',
    port: int = 8000,
    folders: Sequence[str] = (),
    recap_workspace: str | None = None,
    config_path: str | None = None,
    cache_dir: str | None = None,
    buffer_dir: str | None = None,
    recap = None,
    env = None
):
    logging.basicConfig(level = logging.INFO, format = '%(levelname)s %(name)s: %(message)s')
    state = AppState() if exists(recap) else app_state

    if cache_dir:
        state.cache_dir = Path(cache_dir)

    if buffer_dir:
        state.buffer_dir = Path(buffer_dir)

    if exists(recap):
        bind_pizero_six(state, recap = recap, env = env)
    else:
        if exists(env):
            state.env = env

        state.recap_workspace = Path(recap_workspace) if recap_workspace else None
        if exists(state.recap_workspace):
            state.recap_workspace.mkdir(parents = True, exist_ok = True)

        state.recap_config = load_recap_config(
            workspace = state.recap_workspace,
            config_path = Path(config_path) if config_path else None
        )

    valid_dirs = [Path(f) for f in folders if Path(f).exists()] if folders else []
    if folders and not valid_dirs:
        logger.error('no valid dataset folders provided')
        return

    if not folders and exists(recap) and exists(recap.pretrain_data) and hasattr(recap.pretrain_data, 'folder'):
        pre = Path(recap.pretrain_data.folder)
        if pre.exists():
            valid_dirs = [pre]

    if valid_dirs:
        start_buffer_hydration(state, valid_dirs)
    else:
        state.conversion_status.update(
            is_converting = False,
            progress = 0,
            total = 0,
            current_video = '',
            error = None
        )

    if not exists(state.value_network):
        state.value_network = SmallValueNetwork(**VALUE_NETWORK_CONFIGS['small']).to(state.device)
        state.active_value_network_name = 'default (small)'

    logger.info('starting π₀ RECAP Studio at http://localhost:%d', port)
    uvicorn.run(create_app(state), host = host, port = port)

@click.command()
@click.option('--host', default = '0.0.0.0', show_default = True)
@click.option('--port', default = 8000, show_default = True, type = int)
@click.option('--folder', '--dataset', 'folders', multiple = True)
@click.option('--recap-workspace', '--workspace', default = None)
@click.option('--config', 'config_path', default = None)
@click.option('--cache-dir', default = None)
@click.option('--buffer-dir', default = None)
def main(
    host,
    port,
    folders,
    recap_workspace,
    config_path,
    cache_dir,
    buffer_dir
):
    launch_server(
        host = host,
        port = port,
        folders = folders,
        recap_workspace = recap_workspace,
        config_path = config_path,
        cache_dir = cache_dir,
        buffer_dir = buffer_dir
    )

if __name__ == '__main__':
    main()
