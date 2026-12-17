import logging
import threading
from pathlib import Path

import click
import uvicorn

from .app import create_app
from .config import load_recap_config
from .networks import VALUE_NETWORK_CONFIGS, SmallValueNetwork
from .state import app_state
from .storage import init_replay_buffer

logger = logging.getLogger(__name__)


@click.command()
@click.option("--host", default="0.0.0.0", show_default=True, help="Host interface to bind.")
@click.option("--port", default=8000, show_default=True, help="Port to run the server on.")
@click.option("--folder", "folders", multiple=True, help="Path to video directory for standalone mode.")
@click.option("--recap-workspace", default=None, help="Path to RECAP algorithm workspace folder.")
@click.option("--config", "config_path", default=None, help="Optional path to custom recap_config.json.")
@click.option("--cache-dir", default=None, help="Directory for extracted preview frames.")
@click.option("--buffer-dir", default=None, help="Directory for the memmap ReplayBuffer.")
def main(host, port, folders, recap_workspace, config_path, cache_dir, buffer_dir):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    state = app_state

    if cache_dir:
        state.cache_dir = Path(cache_dir)
    if buffer_dir:
        state.buffer_dir = Path(buffer_dir)

    if recap_workspace:
        state.recap_workspace = Path(recap_workspace)
        state.recap_workspace.mkdir(parents=True, exist_ok=True)
        logger.info("RECAP workspace enabled: %s", state.recap_workspace)
    else:
        state.recap_workspace = None

    state.recap_config = load_recap_config(
        workspace=state.recap_workspace,
        config_path=Path(config_path) if config_path else None,
    )

    valid_dirs = []
    if folders:
        for vdir in [Path(f) for f in folders]:
            if not vdir.exists():
                logger.warning("folder %s does not exist", vdir)
            else:
                valid_dirs.append(vdir)

        if not valid_dirs:
            logger.error("no valid folders provided")
            return

    state.conversion_status.update({
        "is_converting": bool(valid_dirs),
        "progress": 0,
        "total": 0,
        "current_video": "",
        "error": None,
        "generation": state.conversion_status.get("generation", 0) + 1,
    })

    if valid_dirs:
        state.video_dirs = valid_dirs
        gen = state.conversion_status["generation"]
        logger.info("standalone mode: loading videos from %d folder(s)", len(state.video_dirs))
        threading.Thread(
            target=init_replay_buffer,
            args=(state, state.video_dirs, gen),
            daemon=True,
        ).start()

    default_cfg = VALUE_NETWORK_CONFIGS["small"]
    logger.info("initializing default SmallValueNetwork (%s) on %s", default_cfg, state.device)
    state.value_network = SmallValueNetwork(**default_cfg).to(state.device)
    state.active_value_network_name = "default (small)"

    app = create_app(state)
    logger.info("starting trajectory labeller at http://localhost:%d", port)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
