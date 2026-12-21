from __future__ import annotations

import asyncio
import json
import logging
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, from_numpy
from memmap_replay_buffer import ReplayBuffer

from pi_zero_pytorch.pi_zero import PiZero, PiZeroSix, RecapConfig
from pi_zero_pytorch.recap.adapters import build_pizero_replay_buffer
from pi_zero_pytorch.recap.engine import RecapProject, project_config_to_pizero
from pi_zero_pytorch.recap.models import (
    PI_ZERO_CONFIGS,
    VALUE_NETWORK_CONFIGS,
    create_pizero_six,
    infer_dims_from_buffer,
    save_critic_checkpoint
)
from pi_zero_pytorch.recap.ops import compute_advantages
from pi_zero_pytorch.recap.schema import RecapProjectConfig, TrainHyperparams, default, exists

from .errors import ApiError
from .state import AppState, default_training_state
from .store import EpisodeStore, nan_to_none

logger = logging.getLogger(__name__)

# websocket telemetry

def _broadcast(state: AppState, loop: asyncio.AbstractEventLoop):
    state.broadcast_event('training_update', loop = loop, state = dict(state.training_state))

def _begin_training(
    state: AppState,
    loop: asyncio.AbstractEventLoop,
    mode: str,
    config_name: str,
    total_epochs: int,
    total_steps: int
):
    state.training_state.update(
        default_training_state(
            is_training = True,
            mode = mode,
            config_name = config_name,
            total_epochs = total_epochs,
            total_steps = total_steps
        )
    )
    _broadcast(state, loop)

def _finish_training(
    state: AppState,
    loop: asyncio.AbstractEventLoop,
    completed: bool,
    cancelled: bool = False,
    error: str | None = None
):
    state.training_state.update(
        is_training = False,
        completed = completed,
        cancelled = cancelled,
        error = error
    )
    _broadcast(state, loop)

def _make_step_cb(
    state: AppState,
    loop: asyncio.AbstractEventLoop,
    total_epochs: int,
    steps_per_epoch: int,
    broadcast_every: int = 1
):
    def on_step(info: dict[str, Any]):
        step = int(info['step'])
        total = int(info['total_steps'])
        loss = float(info['loss'])
        epoch = min(total_epochs, max(1, ((step - 1) // max(1, steps_per_epoch)) + 1))

        state.training_state.update(
            current_epoch = epoch,
            total_epochs = total_epochs,
            current_step = step,
            total_steps = total,
            last_loss = loss
        )
        state.training_state['loss_history'].append(loss)

        if step == 1 or step % broadcast_every == 0 or step >= total:
            _broadcast(state, loop)

    return on_step

def _normalize_hp(
    spec: str | TrainHyperparams | dict[str, Any],
    epochs: int,
    batch_size: int,
    lr: float
) -> TrainHyperparams:
    if isinstance(spec, TrainHyperparams):
        return spec

    if isinstance(spec, str):
        return TrainHyperparams(
            config = spec,
            epochs = 1 if spec == 'mock' else epochs,
            batch_size = batch_size,
            lr = lr
        )

    data = dict(spec)
    if not exists(data.get('epochs')):
        data['epochs'] = 1 if data.get('config', 'small') == 'mock' else epochs

    return TrainHyperparams(**data)

# PiZeroSix resolution & buffer helpers

def _pizero_config(state: AppState) -> RecapConfig:
    if exists(state.recap) and exists(state.recap.config):
        return state.recap.config

    if state.recap_config:
        return project_config_to_pizero(RecapProjectConfig.from_raw_dict(state.recap_config))

    return RecapConfig(tasks = {}, task_fail_penalty = -10.)

def _recap_matches_buffer(
    recap: PiZeroSix,
    buf: ReplayBuffer,
    require_value_expert: bool = False
) -> bool:
    actor = recap.unwrapped_actor
    dim_act, dim_joint, num_tokens = infer_dims_from_buffer(buf)

    return (
        actor.dim_action_input == dim_act
        and actor.dim_joint_state == dim_joint
        and actor.num_tokens >= num_tokens
        and (not require_value_expert or actor.has_value_expert)
    )

def _resolve_recap(
    state: AppState,
    buf: ReplayBuffer,
    preset: str,
    use_value_expert: bool = False,
    advantage_dropout_prob: float = 0.3
) -> tuple[PiZeroSix, dict[str, Any]]:
    can_reuse = (
        exists(state.recap)
        and state.recap_user_attached
        and preset != 'mock'
        and _recap_matches_buffer(state.recap, buf, use_value_expert)
    )
    if can_reuse:
        actor = state.recap.unwrapped_actor
        spec = {
            **dict(state.recap_model_spec or {}),
            'preset': preset,
            'dim': int(actor.dim),
            'dim_action_input': int(actor.dim_action_input),
            'dim_joint_state': int(actor.dim_joint_state),
            'num_tokens': int(actor.num_tokens)
        }
        return state.recap, spec

    ws_dir = state.recap_workspace or (state.buffer_dir.parent / '.pizero_standalone_ws')

    if preset in PI_ZERO_CONFIGS:
        effective_preset = preset
    elif preset == 'large':
        effective_preset = 'medium'
    else:
        effective_preset = 'nano'

    common = dict(
        workspace = ws_dir,
        config = _pizero_config(state),
        schema = state.schema,
        preset = effective_preset,
        use_value_expert = use_value_expert,
        value_min = float(state.recap_config.get('value_min', -1.)),
        value_max = float(state.recap_config.get('value_max', 0.)),
        value_num_bins = int(state.recap_config.get('value_num_bins', 201)),
        advantage_dropout_prob = advantage_dropout_prob,
        device = state.device,
        respect_saved_spec = False
    )

    recap, spec = create_pizero_six(pretrain_data = None, **common)
    if not _recap_matches_buffer(recap, buf, use_value_expert):
        recap, spec = create_pizero_six(pretrain_data = buf, **common)

    return recap, spec

def _make_mock_buffer(
    tmp_dir: Path,
    image_size: int = 32,
    action_dim: int = 6,
    joint_dim: int = 32
) -> ReplayBuffer:
    buf = ReplayBuffer(
        str(tmp_dir),
        max_episodes = 1,
        max_timesteps = 2,
        overwrite = True,
        meta_fields = dict(
            task_id = ('int', (), -1),
            invalidated_episode = 'bool'
        ),
        fields = dict(
            images = ('uint8', (3, 1, image_size, image_size)),
            text = ('int', (16,)),
            internal = ('float', (joint_dim,)),
            actions = ('float', (4, action_dim)),
            actions_last_step = ('float', (4, action_dim)),
            reward = 'float',
            returns = 'float',
            advantage_quantiles = 'float',
            terminated = 'bool'
        )
    )

    with buf.one_episode(task_id = -1, invalidated_episode = False):
        for i in range(2):
            buf.store(
                images = torch.randint(0, 256, (3, 1, image_size, image_size), dtype = torch.uint8),
                text = torch.zeros(16, dtype = torch.long),
                internal = torch.randn(joint_dim),
                actions = torch.randn(4, action_dim),
                actions_last_step = torch.zeros(4, action_dim),
                reward = -0.25,
                returns = -0.5 + 0.25 * i,
                advantage_quantiles = 0.75,
                terminated = (i == 1)
            )

    buf.flush()
    return buf

def _collect_scope_buffer(
    state: AppState,
    data_scope: str,
    task_name: str | None,
    image_size: int,
    exclude_invalidated: bool,
    tmp_dir: Path
) -> ReplayBuffer:
    proj = RecapProject(
        state.recap_workspace,
        device = state.device,
        recap = state.recap,
        env = state.env
    )

    task_filter = None
    if data_scope == 'task_all':
        task_filter = task_name or state.active_recap_context.get('task_name')

    data_dirs = []
    if proj.pretrained_data_dir.exists() and any(proj.pretrained_data_dir.iterdir()):
        data_dirs.append(proj.pretrained_data_dir)

    target_tasks = [task_filter] if task_filter else list(proj.config.tasks)
    for tname in target_tasks:
        troot = proj.root / tname
        if troot.exists():
            data_dirs.extend(sorted(d for d in troot.glob('*/data.*') if d.is_dir()))

    if not data_dirs:
        raise RuntimeError('No workspace data folders found for the selected data scope.')

    buf, _ = build_pizero_replay_buffer(
        data_dirs = data_dirs,
        dest_dir = tmp_dir,
        task_names = list(proj.config.tasks),
        task_configs = {k: v.model_dump(mode = 'json') for k, v in proj.config.tasks.items()},
        image_size = image_size,
        exclude_invalidated = exclude_invalidated
    )
    return buf

def _count_finite(buf: ReplayBuffer, field: str, exclude_invalidated: bool) -> int:
    total = 0

    for ep_idx in range(len(buf)):
        if exclude_invalidated and 'invalidated' in buf.meta_data:
            if bool(buf.meta_data['invalidated'][ep_idx].item()):
                continue

        ep_len = int(buf.meta_data['episode_lens'][ep_idx].item())
        if ep_len > 0:
            total += int(np.isfinite(buf.data[field][ep_idx, :ep_len]).sum())

    return total

def _warm_start_actor(state: AppState, recap: PiZeroSix, hp: TrainHyperparams):
    candidates = []

    if hp.resume_from:
        candidates.extend([Path(hp.resume_from), state.recap_workspace / hp.resume_from])
    else:
        ctx_task = hp.task_name or state.active_recap_context.get('task_name')
        ctx_iter = state.active_recap_context.get('iter_id')

        if exists(ctx_task) and exists(ctx_iter):
            candidates.append(state.recap_workspace / str(ctx_task) / str(ctx_iter) / 'actor.pt')

        candidates.append(state.recap_workspace / 'pretrained-actor.pt')

    for cand in candidates:
        if not cand.exists():
            continue

        try:
            sd = torch.load(str(cand), map_location = recap.unwrapped_actor.device, weights_only = True)
            if isinstance(sd, dict):
                recap.unwrapped_actor.load_state_dict(sd, strict = False)
                return
        except Exception:
            continue

# value network training (canonical PiZeroSix.train_value_network)

def train_value_network_thread(
    state: AppState,
    config_or_params: str | TrainHyperparams | dict[str, Any],
    loop: asyncio.AbstractEventLoop
):
    hp = _normalize_hp(config_or_params, epochs = 10, batch_size = 16, lr = 3e-4)
    mock = hp.config == 'mock'
    completed = False
    cancelled = False
    error_msg = None
    temp_dir = None

    state.training_cancel_event.clear()

    try:
        cfg = VALUE_NETWORK_CONFIGS.get(hp.config, VALUE_NETWORK_CONFIGS['small'])

        if mock:
            temp_dir = Path(tempfile.mkdtemp(prefix = 'pizero_mock_val_'))
            train_buf = _make_mock_buffer(temp_dir, image_size = cfg['image_size'])
            num_valid = 2
        elif hp.data_scope in ('task_all', 'workspace_all') and exists(state.recap_workspace):
            temp_dir = Path(tempfile.mkdtemp(prefix = 'pizero_scope_val_'))
            train_buf = _collect_scope_buffer(
                state,
                hp.data_scope,
                hp.task_name,
                cfg['image_size'],
                hp.exclude_invalidated,
                temp_dir
            )
            num_valid = int(np.isfinite(train_buf.data['returns'][: train_buf.num_episodes]).sum())
        else:
            if not exists(state.replay_buffer):
                raise RuntimeError('ReplayBuffer not initialized')

            train_buf = state.replay_buffer
            num_valid = _count_finite(train_buf, 'returns', hp.exclude_invalidated)
            if num_valid <= 0:
                raise RuntimeError('No labelled returns available — label at least one episode before training')

        recap, spec = _resolve_recap(state, train_buf, preset = hp.config)

        if hp.resume_from and exists(state.recap_workspace):
            cand = state.recap_workspace / 'value_networks' / hp.resume_from
            if cand.exists():
                try:
                    ckpt = torch.load(str(cand), map_location = recap.unwrapped_critic.device, weights_only = False)
                    if isinstance(ckpt, dict) and isinstance(ckpt.get('state_dict'), dict):
                        recap.unwrapped_critic.load_state_dict(ckpt['state_dict'], strict = False)
                except Exception:
                    logger.warning('could not warm-start critic from %s', cand)

        eff_batch = max(1, min(hp.batch_size, num_valid))
        steps_per_epoch = max(1, num_valid // eff_batch)
        total_epochs = 1 if mock else hp.epochs
        total_steps = 1 if mock else default(hp.max_steps, min(total_epochs * steps_per_epoch, total_epochs * 32))

        _begin_training(state, loop, 'value', hp.config, total_epochs, total_steps)

        res = recap.train_value_network(
            train_buf,
            num_train_steps = total_steps,
            batch_size = eff_batch,
            lr = hp.lr,
            weight_decay = hp.weight_decay,
            max_grad_norm = hp.max_grad_norm,
            dl_kwargs = dict(shuffle = True),
            on_step = _make_step_cb(state, loop, total_epochs, steps_per_epoch, broadcast_every = 1 if mock else 2),
            cancel_event = state.training_cancel_event
        )

        cancelled = bool(res['cancelled'])
        critic = recap.unwrapped_critic
        critic.eval()

        state.value_network = critic
        state.recap_model_spec = spec

        saved_name = _save_value_checkpoint(state, critic, hp.config, spec, total_epochs, float(res['loss']))
        state.active_value_network_name = saved_name or f'PiZeroSix critic ({hp.config})'
        completed = not cancelled
    except Exception as exc:
        error_msg = str(exc)
        logger.exception('value network training failed')
    finally:
        if exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors = True)
        _finish_training(state, loop, completed = completed, cancelled = cancelled, error = error_msg)

def _save_value_checkpoint(
    state: AppState,
    model: torch.nn.Module,
    config_name: str,
    spec: dict[str, Any] | None,
    num_epochs: int,
    final_loss: float
) -> str | None:
    if not exists(state.recap_workspace):
        return None

    networks_dir = state.recap_workspace / 'value_networks'
    networks_dir.mkdir(parents = True, exist_ok = True)

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'{config_name}_{ts}.pt'
    counter = 1

    while (networks_dir / filename).exists():
        filename = f'{config_name}_{ts}_{counter}.pt'
        counter += 1

    metrics = dict(
        config_name = config_name,
        epochs = num_epochs,
        final_loss = float(final_loss),
        val_loss = None,
        timestamp = ts
    )
    save_critic_checkpoint(
        networks_dir / filename,
        model,
        config_name = config_name,
        spec = spec,
        metrics = metrics
    )
    (networks_dir / f'{Path(filename).stem}.meta.json').write_text(
        json.dumps(metrics, indent = 2),
        encoding = 'utf-8'
    )
    return filename

# policy finetuning (canonical PiZeroSix.train_policy_network)

def train_policy_network_thread(
    state: AppState,
    config_or_params: str | TrainHyperparams | dict[str, Any],
    loop: asyncio.AbstractEventLoop
):
    hp = _normalize_hp(config_or_params, epochs = 2, batch_size = 4, lr = 1e-4)
    mock = hp.config == 'mock'
    completed = False
    cancelled = False
    error_msg = None
    temp_dir = None

    state.training_cancel_event.clear()

    try:
        cfg = PI_ZERO_CONFIGS.get(hp.config, PI_ZERO_CONFIGS['small'])

        if mock:
            temp_dir = Path(tempfile.mkdtemp(prefix = 'pizero_mock_pol_'))
            j_dim = state.schema.proprio_dim if state.schema.proprio_dim > 0 else 32
            train_buf = _make_mock_buffer(
                temp_dir,
                image_size = cfg['image_size'],
                action_dim = state.schema.action_dim,
                joint_dim = j_dim
            )
            num_valid = 2
        elif hp.data_scope in ('task_all', 'workspace_all') and exists(state.recap_workspace):
            temp_dir = Path(tempfile.mkdtemp(prefix = 'pizero_scope_pol_'))
            train_buf = _collect_scope_buffer(
                state,
                hp.data_scope,
                hp.task_name,
                cfg['image_size'],
                hp.exclude_invalidated,
                temp_dir
            )
            num_valid = max(1, int(train_buf.episode_lens[: train_buf.num_episodes].sum()))
        else:
            if not exists(state.replay_buffer):
                raise RuntimeError('ReplayBuffer not initialized')

            EpisodeStore(state).compute_advantage_quantiles(require_advantages = False)
            train_buf = state.replay_buffer
            num_valid = _count_finite(train_buf, 'advantage_quantiles', hp.exclude_invalidated)

            if num_valid <= 0 and not exists(hp.fixed_advantage_quantile):
                raise RuntimeError('No advantage quantiles available — compute advantages or mark interventions first')

            num_valid = max(num_valid, 1)

        recap, spec = _resolve_recap(
            state,
            train_buf,
            preset = hp.config,
            use_value_expert = hp.use_value_expert,
            advantage_dropout_prob = hp.advantage_dropout_prob
        )

        if exists(state.recap_workspace) and not mock and not state.recap_user_attached:
            _warm_start_actor(state, recap, hp)

        eff_batch = max(1, min(hp.batch_size, num_valid))
        steps_per_epoch = max(1, num_valid // eff_batch)
        total_epochs = 1 if mock else hp.epochs
        total_steps = 1 if mock else default(hp.max_steps, min(total_epochs * steps_per_epoch, total_epochs * 32))

        _begin_training(state, loop, 'policy', hp.config, total_epochs, total_steps)

        adv_q = hp.fixed_advantage_quantile
        if hp.data_scope in ('task_all', 'workspace_all') and not exists(adv_q):
            if not np.isfinite(train_buf.data['advantage_quantiles'][: train_buf.num_episodes]).any():
                adv_q = 1.

        res = recap.train_policy_network(
            train_buf,
            num_train_steps = total_steps,
            advantage_quantile = adv_q,
            batch_size = eff_batch,
            lr = hp.lr,
            weight_decay = hp.weight_decay,
            max_grad_norm = hp.max_grad_norm,
            dl_kwargs = dict(shuffle = True),
            on_step = _make_step_cb(state, loop, total_epochs, steps_per_epoch),
            cancel_event = state.training_cancel_event
        )

        cancelled = bool(res['cancelled'])

        if exists(state.recap_workspace) and not cancelled:
            policy_dir = state.recap_workspace / 'policy_finetuned'
            policy_dir.mkdir(parents = True, exist_ok = True)

            torch.save(recap.unwrapped_actor.state_dict(), str(policy_dir / 'actor.pt'))

            metrics_payload = dict(
                engine = 'PiZeroSix',
                config = hp.config,
                steps = int(res['steps']),
                final_loss = float(res['loss']),
                use_value_expert = bool(recap.unwrapped_actor.has_value_expert),
                spec = spec,
                timestamp = datetime.now().isoformat()
            )
            (policy_dir / 'metrics.json').write_text(json.dumps(metrics_payload, indent = 2), encoding = 'utf-8')

        completed = not cancelled
    except Exception as exc:
        error_msg = str(exc)
        logger.exception('policy finetuning failed')
    finally:
        if exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors = True)
        _finish_training(state, loop, completed = completed, cancelled = cancelled, error = error_msg)

# value, uncertainty & advantage scoring

def _align_last_dim(arr: Tensor, target_dim: int) -> Tensor:
    if arr.shape[-1] == target_dim:
        return arr

    aligned = torch.zeros((*arr.shape[:-1], target_dim), device = arr.device, dtype = arr.dtype)
    copy_d = min(target_dim, arr.shape[-1])
    aligned[..., :copy_d] = arr[..., :copy_d]
    return aligned

def _score_pizero_critic_episode(
    critic: PiZero,
    buf: ReplayBuffer,
    episode_id: int,
    calc_to_t: int,
    batch_size: int = 8
) -> tuple[list[float], list[float]]:
    device = critic.device
    critic.eval()

    images = buf.data['images'][episode_id]
    text_arr = buf.data['text'][episode_id] if 'text' in buf.data else None

    joint_arr = None
    if 'internal' in buf.data:
        joint_arr = buf.data['internal'][episode_id]
    elif 'proprio' in buf.data:
        joint_arr = buf.data['proprio'][episode_id]

    act_arr = None
    if 'actions_last_step' in buf.data:
        act_arr = buf.data['actions_last_step'][episode_id]
    elif 'actions' in buf.data:
        act_arr = buf.data['actions'][episode_id]

    values = []
    stds = []

    with torch.no_grad():
        for start in range(0, calc_to_t, batch_size):
            end = min(start + batch_size, calc_to_t)
            cur_bs = end - start

            imgs = from_numpy(images[start:end]).to(device)
            if imgs.dtype == torch.uint8:
                imgs = imgs.float().div_(255.)

            if exists(text_arr):
                tokens = from_numpy(text_arr[start:end]).long().clamp(0, critic.num_tokens - 1).to(device)
            else:
                tokens = torch.zeros((cur_bs, 16), dtype = torch.long, device = device)

            if exists(joint_arr):
                joint = _align_last_dim(from_numpy(joint_arr[start:end]).float().to(device), critic.dim_joint_state)
            else:
                joint = torch.zeros((cur_bs, critic.dim_joint_state), device = device)

            if exists(act_arr):
                actions = _align_last_dim(from_numpy(act_arr[start:end]).float().to(device), critic.dim_action_input)
            else:
                actions = torch.zeros((cur_bs, 16, critic.dim_action_input), device = device)

            pred_val, logits = critic(
                images = imgs,
                token_ids = tokens,
                joint_state = joint,
                actions = actions,
                times = torch.ones((cur_bs,), device = device)
            )
            values.extend(float(v) for v in pred_val.detach().cpu().reshape(-1).tolist())

            if hasattr(critic, 'to_critic_value') and hasattr(critic.to_critic_value, 'bins'):
                probs = logits.softmax(dim = -1)
                bins = critic.to_critic_value.bins.to(probs)
                variance = ((bins.unsqueeze(0) - pred_val.unsqueeze(-1)).square() * probs).sum(dim = -1)
                std = variance.clamp_min(0.).sqrt()
                stds.extend(float(s) for s in std.detach().cpu().reshape(-1).tolist())

    return values, stds

def _calculate_episode_value_sync(
    state: AppState,
    episode_id: int,
    max_t: int | None = None
) -> list[float]:
    if not exists(state.value_network):
        raise ApiError('Value network not initialized', status_code = 409)

    ep_store = EpisodeStore(state)
    ep_len = ep_store.episode_length(episode_id)
    if ep_len <= 0:
        raise ApiError('Episode has no stored frames', status_code = 409)

    calc_to_t = ep_len if not exists(max_t) else min(ep_len, max_t)
    model = state.value_network

    if isinstance(model, PiZero):
        values, stds = _score_pizero_critic_episode(model, state.replay_buffer, episode_id, calc_to_t)
    else:
        images = state.replay_buffer.data['images'][episode_id]
        has_proprio = 'proprio' in state.replay_buffer.data and getattr(model, 'proprio_dim', 0) > 0
        proprio_arr = state.replay_buffer.data['proprio'][episode_id] if has_proprio else None

        model.eval()
        values = []
        stds = []

        with torch.no_grad():
            for start in range(0, calc_to_t, 8):
                end = min(start + 8, calc_to_t)
                batch_imgs = from_numpy(images[start:end]).to(state.device).float().div_(255.)
                batch_prop = from_numpy(proprio_arr[start:end]).float().to(state.device) if exists(proprio_arr) else None

                if hasattr(model, 'predict_with_uncertainty'):
                    preds, pred_std, _ = model.predict_with_uncertainty(batch_imgs, proprio = batch_prop)
                    stds.extend(float(s) for s in pred_std.detach().cpu().reshape(-1).tolist())
                else:
                    preds = model(batch_imgs)

                values.extend(float(v) for v in preds.detach().cpu().reshape(-1).tolist())

    _, max_timesteps = state.replay_buffer.data['value'].shape
    final_values = np.full((max_timesteps,), np.nan, dtype = np.float32)
    final_values[: len(values)] = np.asarray(values, dtype = np.float32)

    state.replay_buffer.data['value'][episode_id] = final_values
    ep_store.set_invalidated_flag(episode_id, False)
    state.replay_buffer.flush()

    fname = ep_store.filename_for(episode_id)
    if fname and stds:
        state.video_to_uncertainty[fname] = float(np.mean(stds))

    return values

async def calculate_episode_value(
    state: AppState,
    filename: str,
    max_t: int | None = None
) -> dict:
    ep_store = EpisodeStore(state)
    episode_id = ep_store.resolve(filename)

    if not exists(state.value_network):
        raise ApiError('Value network not initialized', status_code = 409)

    marked_t = int(state.replay_buffer.meta_data['marked_timestep'][episode_id].item())
    if marked_t != -1:
        max_t = marked_t + 1

    try:
        values = await asyncio.to_thread(_calculate_episode_value_sync, state, episode_id, max_t)
    except ApiError:
        raise
    except Exception as exc:
        logger.exception('value calculation failed for %s', filename)
        raise ApiError(str(exc), status_code = 500)

    return dict(
        status = 'ok',
        value = values,
        uncertainty = state.video_to_uncertainty.get(filename)
    )

def _calculate_episode_advantage_sync(
    state: AppState,
    episode_id: int,
    filename: str,
    gamma: float,
    lam: float,
    mode: str = 'gae',
    lookahead: int = 50,
    recompute_quantiles: bool = True
) -> dict:
    ep_store = EpisodeStore(state)
    num_frames = ep_store.episode_length(episode_id)
    if num_frames <= 0:
        raise ApiError('Episode has no stored frames', status_code = 409)

    marked_t = int(state.replay_buffer.meta_data['marked_timestep'][episode_id].item())
    if marked_t != -1:
        num_frames = min(num_frames, marked_t + 1)

    values_np = state.replay_buffer.data['value'][episode_id]
    if np.isnan(values_np[:num_frames]).any():
        _calculate_episode_value_sync(state, episode_id, max_t = num_frames)
        values_np = state.replay_buffer.data['value'][episode_id]

    rewards = from_numpy(ep_store.effective_rewards(episode_id, num_frames = num_frames)).float()
    values = from_numpy(values_np[:num_frames]).float()
    masks = torch.ones_like(rewards)
    masks[-1] = 0.

    adv_t, _ = compute_advantages(
        rewards,
        values,
        mode = mode,  # type: ignore[arg-type]
        lookahead = lookahead,
        gamma = gamma,
        lam = lam,
        masks = masks
    )
    advantages = [float(a) for a in adv_t.tolist()]

    _, max_timesteps = state.replay_buffer.data['advantages'].shape
    final_adv = np.full((max_timesteps,), np.nan, dtype = np.float32)
    final_adv[: len(advantages)] = np.asarray(advantages, dtype = np.float32)
    state.replay_buffer.data['advantages'][episode_id] = final_adv

    if recompute_quantiles:
        ep_store.compute_advantage_quantiles(require_advantages = False)

    ep_store.set_invalidated_flag(episode_id, False)
    state.replay_buffer.flush()

    return dict(
        status = 'ok',
        mode = mode,
        advantages = advantages,
        value = [float(v) for v in values.tolist()],
        advantage_quantiles = nan_to_none(state.replay_buffer.data['advantage_quantiles'][episode_id].tolist())
    )

async def calculate_episode_advantage(
    state: AppState,
    filename: str,
    gamma: float,
    lam: float,
    mode: str = 'gae',
    lookahead: int = 50
) -> dict:
    episode_id = EpisodeStore(state).resolve(filename)

    try:
        return await asyncio.to_thread(
            _calculate_episode_advantage_sync,
            state,
            episode_id,
            filename,
            gamma,
            lam,
            mode,
            lookahead,
            True
        )
    except ApiError:
        raise
    except Exception as exc:
        logger.exception('advantage calculation failed for %s', filename)
        raise ApiError(str(exc), status_code = 500)

def run_full_pipeline_sync(
    state: AppState,
    mode: str = 'nstep',
    lookahead: int = 50,
    gamma: float = 0.99,
    lam: float = 0.95
) -> dict:
    ep_store = EpisodeStore(state)

    if not ep_store.has_data:
        raise ApiError('ReplayBuffer not initialized', status_code = 409)

    if not exists(state.value_network):
        raise ApiError('Value network not initialized', status_code = 409)

    processed = 0

    for filename, ep_id in list(state.video_to_episode.items()):
        ep_len = ep_store.episode_length(ep_id)
        if ep_len <= 0:
            continue

        marked_t = int(state.replay_buffer.meta_data['marked_timestep'][ep_id].item())
        task_done = int(state.replay_buffer.meta_data['task_completed'][ep_id].item())

        if task_done != -1 and marked_t >= 0:
            ep_store._write_returns(ep_id, marked_t)

        max_t = (marked_t + 1) if marked_t >= 0 else ep_len
        _calculate_episode_value_sync(state, ep_id, max_t = max_t)
        _calculate_episode_advantage_sync(
            state,
            ep_id,
            filename,
            gamma,
            lam,
            mode = mode,
            lookahead = lookahead,
            recompute_quantiles = False
        )
        processed += 1

    count = ep_store.compute_advantage_quantiles(require_advantages = False)

    return dict(
        status = 'ok',
        episodes_processed = processed,
        quantile_count = count,
        stats = ep_store.advantage_stats(quantile = 0.5)
    )
