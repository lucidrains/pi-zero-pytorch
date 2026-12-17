import asyncio
import json
import logging
from datetime import datetime

import numpy as np
import torch
import torchvision.transforms.functional as TF

from pi_zero_pytorch.pi_zero import calc_generalized_advantage_estimate

from .errors import ApiError
from .networks import PI_ZERO_CONFIGS, VALUE_NETWORK_CONFIGS, SmallPiZero, SmallValueNetwork
from .state import AppState
from .store import EpisodeStore, nan_to_none

logger = logging.getLogger(__name__)


# training threads


def _broadcast_training_update(state: AppState, loop: asyncio.AbstractEventLoop):
    if loop is None or loop.is_closed() or not loop.is_running():
        return
    try:
        asyncio.run_coroutine_threadsafe(
            state.manager.broadcast(json.dumps({
                "type": "training_update",
                "state": dict(state.training_state),
            })),
            loop,
        )
    except RuntimeError:
        pass


def _finish_training(state: AppState, loop: asyncio.AbstractEventLoop, completed: bool, error: str | None = None):
    state.training_state["is_training"] = False
    state.training_state["completed"] = completed
    state.training_state["error"] = error
    _broadcast_training_update(state, loop)


def _prepare_images(images: torch.Tensor, device: torch.device, target_size) -> torch.Tensor:
    """uint8 (batch, channels, [views,] height, width) -> normalized float (batch, channels, *target_size), first view."""
    images = images.to(device).float().div_(255.0)
    if images.ndim == 5:
        images = images[:, :, 0, :, :]
    _, _, img_height, img_width = images.shape
    if (img_height, img_width) != tuple(target_size):
        images = TF.resize(images, list(target_size), antialias=True)
    return images


def _run_training(
    state: AppState,
    loop: asyncio.AbstractEventLoop,
    loader,
    mode: str,
    config_name: str,
    num_epochs: int,
    mock: bool,
    broadcast_every: int,
    step_fn,
):
    """Shared epoch/step loop: runs `step_fn` per batch, tracking loss history and broadcasting progress."""
    max_steps = 1 if mock else len(loader) * num_epochs
    state.training_state.update({
        "is_training": True,
        "mode": mode,
        "config_name": config_name,
        "current_epoch": 0,
        "total_epochs": 1 if mock else num_epochs,
        "current_step": 0,
        "total_steps": max_steps,
        "last_loss": 0.0,
        "loss_history": [],
        "completed": False,
        "error": None,
    })
    _broadcast_training_update(state, loop)

    step = 0
    for epoch in range(num_epochs):
        state.training_state["current_epoch"] = epoch + 1
        for batch_idx, batch in enumerate(loader):
            loss = step_fn(batch)
            loss_val = float(loss.item())
            step += 1
            state.training_state["current_step"] = step
            state.training_state["last_loss"] = loss_val
            state.training_state["loss_history"].append(loss_val)

            if step >= max_steps:
                return
            if batch_idx % broadcast_every == 0:
                _broadcast_training_update(state, loop)
        _broadcast_training_update(state, loop)


def train_value_network_thread(state: AppState, config_name: str, loop: asyncio.AbstractEventLoop):
    mock = config_name == "mock"
    completed = False
    error_msg = None

    try:
        if mock:
            dataset = torch.utils.data.TensorDataset(
                torch.randint(0, 256, (1, 3, 32, 32), dtype=torch.uint8),
                torch.tensor([-0.5], dtype=torch.float32),
            )
        else:
            if state.replay_buffer is None:
                raise RuntimeError("ReplayBuffer not initialized")

            all_images, all_returns = [], []
            for ep_idx in range(len(state.replay_buffer)):
                returns = state.replay_buffer.data["returns"][ep_idx]
                valid_mask = ~np.isnan(returns)
                if valid_mask.any():
                    all_images.append(torch.from_numpy(state.replay_buffer.data["images"][ep_idx][valid_mask]))
                    all_returns.append(torch.from_numpy(returns[valid_mask]).float())

            if not all_images:
                raise RuntimeError("No labelled returns available — label at least one episode before training")

            dataset = torch.utils.data.TensorDataset(torch.cat(all_images), torch.cat(all_returns))

        loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)

        config = VALUE_NETWORK_CONFIGS.get(config_name, VALUE_NETWORK_CONFIGS["small"])
        model = SmallValueNetwork(**config).to(state.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        model.train()

        image_size = config.get("image_size", 224)
        target_size = (image_size, image_size)

        def step_fn(batch):
            images, returns = batch
            images = _prepare_images(images, state.device, target_size)
            returns = returns.to(state.device)

            _, logits = model(images, return_value_and_logits=True)
            loss = model.to_value.loss_fn(logits, returns).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            return loss

        num_epochs = 10
        _run_training(
            state=state,
            loop=loop,
            loader=loader,
            mode="value",
            config_name=config_name,
            num_epochs=num_epochs,
            mock=mock,
            broadcast_every=2,
            step_fn=step_fn,
        )

        state.value_network = model
        saved_name = _save_value_checkpoint(state, model, config, config_name, 1 if mock else num_epochs)
        if saved_name:
            state.active_value_network_name = saved_name
        else:
            state.active_value_network_name = f"in-memory ({config_name})"
        completed = True
    except Exception as exc:
        error_msg = str(exc)
        logger.exception("value network training failed")
    finally:
        _finish_training(state, loop, completed=completed, error=error_msg)


def _save_value_checkpoint(state: AppState, model, config, config_name: str, num_epochs: int) -> str | None:
    if not state.recap_workspace:
        return None

    networks_dir = state.recap_workspace / "value_networks"
    networks_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{config_name}_{timestamp}.pt"
    model_path = networks_dir / filename
    counter = 1
    while model_path.exists():
        filename = f"{config_name}_{timestamp}_{counter}.pt"
        model_path = networks_dir / filename
        counter += 1

    torch.save({
        "state_dict": model.state_dict(),
        "config": config,
        "config_name": config_name,
        "epochs": num_epochs,
        "final_loss": state.training_state["last_loss"],
        "timestamp": timestamp,
    }, str(model_path))
    logger.info("value network saved to %s", model_path)
    return filename


def train_policy_network_thread(state: AppState, config_name: str, loop: asyncio.AbstractEventLoop):
    """Finetune policy on replay-buffer continuous advantage quantiles."""
    mock = config_name == "mock"
    completed = False
    error_msg = None

    try:
        has_proprio = (state.replay_buffer is not None) and ("proprio" in state.replay_buffer.data)
        proprio_dim = None

        if mock:
            dataset = torch.utils.data.TensorDataset(
                torch.randint(0, 256, (1, 3, 32, 32), dtype=torch.uint8),
                torch.zeros(1, 32, dtype=torch.long),
                torch.randn(1, 32),
                torch.randn(1, 16, 6),
                torch.rand(1),
            )
        else:
            if state.replay_buffer is None:
                raise RuntimeError("ReplayBuffer not initialized")

            EpisodeStore(state).compute_advantage_quantiles(require_advantages=False)

            field_names = ["images", "text", "internal", "actions", "advantage_quantiles"]
            if has_proprio:
                field_names.append("proprio")

            columns = {name: [] for name in field_names}
            for ep_idx in range(len(state.replay_buffer)):
                valid_mask = ~np.isnan(state.replay_buffer.data["advantage_quantiles"][ep_idx])
                if not valid_mask.any():
                    continue
                for name in field_names:
                    columns[name].append(torch.from_numpy(state.replay_buffer.data[name][ep_idx][valid_mask]))

            if not columns["images"]:
                raise RuntimeError("No advantage quantiles available — compute advantages or mark interventions first")

            tensors = [torch.cat(columns[name]) for name in field_names]
            dataset = torch.utils.data.TensorDataset(*tensors)
            if has_proprio:
                _, proprio_dim = tensors[-1].shape

        loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)

        config = PI_ZERO_CONFIGS.get(config_name, PI_ZERO_CONFIGS["small"]).copy()
        if proprio_dim is not None:
            config["dim_joint_state"] = proprio_dim
            logger.info("policy dim_joint_state set from proprio data: %d", proprio_dim)

        model = SmallPiZero(**config).to(state.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        model.train()

        image_size = config.get("image_size", 32)
        target_size = (image_size, image_size)

        def step_fn(batch):
            if len(batch) == 6:
                images, text, internal, actions, adv_quantiles, joint_state = batch
            else:
                images, text, internal, actions, adv_quantiles = batch
                joint_state = internal

            images = _prepare_images(images, state.device, target_size)
            text = text.to(state.device)
            joint_state = joint_state.to(state.device)
            actions = actions.to(state.device)
            adv_quantiles = adv_quantiles.to(state.device)

            output = model(images, text, joint_state, actions, advantage_quantiles=adv_quantiles)
            loss = output[0] if isinstance(output, tuple) else output

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            return loss

        _run_training(
            state=state,
            loop=loop,
            loader=loader,
            mode="policy",
            config_name=config_name,
            num_epochs=1,
            mock=mock,
            broadcast_every=1,
            step_fn=step_fn,
        )

        if state.recap_workspace:
            policy_dir = state.recap_workspace / "policy_finetuned"
            policy_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.pizero.state_dict(), str(policy_dir / "actor.pt"))
            logger.info("finetuned policy saved to %s", policy_dir / "actor.pt")

        completed = True
    except Exception as exc:
        error_msg = str(exc)
        logger.exception("policy finetuning failed")
    finally:
        _finish_training(state, loop, completed=completed, error=error_msg)


# value / advantage estimation


def _calculate_episode_value_sync(state: AppState, episode_id: int, max_t: int | None = None) -> list[float]:
    if state.value_network is None:
        raise ApiError("Value network not initialized", status_code=409)

    ep_store = EpisodeStore(state)
    ep_len = ep_store.episode_length(episode_id)
    if ep_len <= 0:
        raise ApiError("Episode has no stored frames", status_code=409)

    calc_to_t = ep_len if max_t is None else min(ep_len, max_t)
    images = state.replay_buffer.data["images"][episode_id]

    model = state.value_network
    model.eval()
    target_size = (model.image_size, model.image_size)

    values: list[float] = []
    batch_size = 8
    with torch.no_grad():
        for start_idx in range(0, calc_to_t, batch_size):
            end_idx = min(start_idx + batch_size, calc_to_t)
            batch_images = torch.from_numpy(images[start_idx:end_idx])
            batch_images = _prepare_images(batch_images, state.device, target_size)
            preds = model(batch_images)
            values.extend(float(v) for v in preds.detach().cpu().reshape(-1).tolist())

    max_timesteps = len(images)
    final_values = torch.full((max_timesteps,), float("nan"))
    final_values[:len(values)] = torch.tensor(values, dtype=torch.float32)
    state.replay_buffer.data["value"][episode_id] = final_values.numpy()
    state.replay_buffer.store_meta_datapoint(episode_id, "invalidated", False)
    state.replay_buffer.flush()
    return values


async def calculate_episode_value(state: AppState, filename: str, max_t: int | None = None) -> dict:
    ep_store = EpisodeStore(state)
    episode_id = ep_store.resolve(filename)

    if state.value_network is None:
        raise ApiError("Value network not initialized", status_code=409)

    marked_timestep = int(state.replay_buffer.meta_data["marked_timestep"][episode_id].item())
    if marked_timestep != -1:
        max_t = marked_timestep + 1

    try:
        values = await asyncio.to_thread(_calculate_episode_value_sync, state, episode_id, max_t)
    except ApiError:
        raise
    except Exception as exc:
        logger.exception("value calculation failed for %s", filename)
        raise ApiError(str(exc), status_code=500)

    return {"status": "ok", "value": values}


def _calculate_episode_advantage_sync(state: AppState, episode_id: int, filename: str, gamma: float, lam: float) -> dict:
    ep_store = EpisodeStore(state)
    num_frames = ep_store.episode_length(episode_id)
    if num_frames <= 0:
        raise ApiError("Episode has no stored frames", status_code=409)

    marked_timestep = int(state.replay_buffer.meta_data["marked_timestep"][episode_id].item())
    if marked_timestep != -1:
        num_frames = min(num_frames, marked_timestep + 1)

    values_np = state.replay_buffer.data["value"][episode_id]
    if np.isnan(values_np[:num_frames]).any():
        logger.info("values missing for %s, calculating first", filename)
        _calculate_episode_value_sync(state, episode_id, max_t=num_frames)
        values_np = state.replay_buffer.data["value"][episode_id]

    rewards = torch.from_numpy(state.replay_buffer.data["reward"][episode_id][:num_frames]).float()
    values = torch.from_numpy(values_np[:num_frames]).float()
    masks = torch.ones_like(rewards)

    gae_return = calc_generalized_advantage_estimate(
        rewards=rewards,
        values=values,
        masks=masks,
        gamma=gamma,
        lam=lam,
    )
    advantages = [float(a) for a in gae_return.advantages.tolist()]

    _, max_timesteps = state.replay_buffer.data["advantages"].shape
    final_advantages = torch.full((max_timesteps,), float("nan"))
    final_advantages[:len(advantages)] = torch.tensor(advantages, dtype=torch.float32)
    state.replay_buffer.data["advantages"][episode_id] = final_advantages.numpy()

    ep_store.compute_advantage_quantiles(require_advantages=False)
    state.replay_buffer.store_meta_datapoint(episode_id, "invalidated", False)
    state.replay_buffer.flush()

    adv_quantiles = nan_to_none(state.replay_buffer.data["advantage_quantiles"][episode_id].tolist())
    logger.info("calculated %d advantages for %s (episode %d)", len(advantages), filename, episode_id)
    return {
        "status": "ok",
        "advantages": advantages,
        "value": [float(v) for v in values.tolist()],
        "advantage_quantiles": adv_quantiles,
    }


async def calculate_episode_advantage(state: AppState, filename: str, gamma: float, lam: float) -> dict:
    ep_store = EpisodeStore(state)
    episode_id = ep_store.resolve(filename)

    try:
        return await asyncio.to_thread(_calculate_episode_advantage_sync, state, episode_id, filename, gamma, lam)
    except ApiError:
        raise
    except Exception as exc:
        logger.exception("advantage calculation failed for %s", filename)
        raise ApiError(str(exc), status_code=500)
