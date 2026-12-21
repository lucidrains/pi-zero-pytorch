from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from memmap_replay_buffer import ReplayBuffer

from pi_zero_pytorch.pi_zero import PiZeroSix, RecapConfig, TaskConfig, TrainConfig

from .adapters import (
    VIDEO_EXTENSIONS,
    adapter_registry,
    build_pizero_replay_buffer,
    is_replay_buffer_dir,
    parse_episode_and_view,
    sync_annotations_to_buffer
)
from .env import (
    BaseRecapEnv,
    PiZeroEnvWrapper,
    build_rollout_metrics,
    collect_rollout_batch,
    env_registry
)
from .models import (
    PI_ZERO_CONFIGS,
    create_pizero_six,
    load_workspace_model_spec,
    save_workspace_model_spec
)
from .ops import NormStats
from .schema import (
    AnnotationStore,
    RecapProjectConfig,
    TaskSpec,
    TrainHyperparams,
    atomic_write_json,
    default,
    exists,
    read_json
)

logger = logging.getLogger(__name__)

# helpers

def _resolve_device(device: str | torch.device | None) -> torch.device:
    if isinstance(device, torch.device):
        return device

    if not exists(device):
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')

    dev_str = str(device)
    if dev_str == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    if dev_str == 'mps' and not torch.backends.mps.is_available():
        return torch.device('cpu')

    return torch.device(dev_str)

def _is_native_pizero_env(env) -> bool:
    required = ('image_shape', 'num_images', 'max_text_len', 'joint_dim', 'reset', 'step')
    return (
        exists(env)
        and not isinstance(env, BaseRecapEnv)
        and all(hasattr(env, attr) for attr in required)
    )

def _to_pizero_task_config(spec: TaskSpec) -> TaskConfig:
    return TaskConfig(
        max_episode_length = int(spec.max_episode_length),
        pretrain = TrainConfig(
            advantage_lookahead = int(spec.pretrain.advantage_lookahead),
            positive_data_fraction = float(spec.pretrain.positive_data_fraction),
            percentile_cutoff = int(spec.pretrain.percentile_cutoff)
        ),
        finetune = TrainConfig(
            advantage_lookahead = int(spec.finetune.advantage_lookahead),
            positive_data_fraction = float(spec.finetune.positive_data_fraction),
            percentile_cutoff = int(spec.finetune.percentile_cutoff)
        )
    )

def project_config_to_pizero(cfg: RecapProjectConfig) -> RecapConfig:
    return RecapConfig(
        tasks = {k: _to_pizero_task_config(v) for k, v in cfg.tasks.items()},
        task_fail_penalty = float(cfg.task_fail_penalty)
    )

def _count_episodes_in_dir(folder: Path) -> int:
    if not folder.is_dir():
        return 0

    if is_replay_buffer_dir(folder):
        try:
            return int(ReplayBuffer.from_folder(folder, read_only = True).num_episodes)
        except Exception:
            pass

    names = {
        parse_episode_and_view(v.name)[0]
        for ext in VIDEO_EXTENSIONS
        for v in folder.glob(f'*{ext}')
    }
    return len(names)

def _default_stage_hp() -> TrainHyperparams:
    return TrainHyperparams(
        config = 'nano',
        epochs = 2,
        batch_size = 8,
        lr = 3e-4
    )

def _stage_metrics(
    stage: str,
    config_name: str,
    res: dict[str, Any],
    **extra
) -> dict[str, Any]:
    return dict(
        stage = stage,
        engine = 'PiZeroSix',
        config = config_name,
        num_episodes = int(res['num_episodes']),
        critic_loss = float(res['critic_loss']),
        policy_loss = float(res['actor_loss']),
        actor_loss = float(res['actor_loss']),
        critic_steps = int(res['critic_steps']),
        actor_steps = int(res['actor_steps']),
        timestamp = time.time(),
        **extra
    )

# workspace orchestrator backed directly by PiZeroSix

class RecapProject:
    def __init__(
        self,
        root: Path | str,
        device: str | torch.device | None = None,
        recap: PiZeroSix | None = None,
        env = None,
        checkpoint: Path | str | None = None,
        tokenizer = None
    ):
        self.root = Path(root)
        self.root.mkdir(parents = True, exist_ok = True)

        self.device = _resolve_device(device)
        self.config_path = self.root / 'recap_config.json'
        self.config = self._load_or_init_config(recap)

        if exists(checkpoint):
            self.config.checkpoint = str(checkpoint)
            self.save_config()

        self.recap = recap
        self.env = env
        self.tokenizer = tokenizer
        self.model_spec = load_workspace_model_spec(self.root)

    @property
    def pretrained_data_dir(self) -> Path:
        return self.root / 'pretrained_data'

    @property
    def pretrain_buffer_cache_dir(self) -> Path:
        return self.root / '.pizero_pretrain_buffer'

    @property
    def pretrained_actor_path(self) -> Path:
        return self.root / 'pretrained-actor.pt'

    @property
    def pretrained_critic_path(self) -> Path:
        return self.root / 'pretrained-critic.pt'

    @property
    def norm_stats_path(self) -> Path:
        return self.root / 'norm_stats.json'

    @property
    def has_pretrained_model(self) -> bool:
        return (
            self.pretrained_actor_path.exists()
            or exists(self.recap)
            or bool(self.config.checkpoint)
        )

    def _effective_tokenizer(self):
        return self.tokenizer if exists(self.tokenizer) else self.config.tokenizer_name

    def _load_norm_stats(self) -> NormStats | None:
        if not self.config.use_norm_stats:
            return None
        return NormStats.load(self.norm_stats_path)

    def _ensure_norm_stats_from_dir(self, data_dir: Path) -> NormStats | None:
        if not self.config.use_norm_stats:
            return None

        existing = NormStats.load(self.norm_stats_path)
        if exists(existing):
            return existing

        bundle = adapter_registry.load_paths([data_dir])
        states = [ep.proprio for ep in bundle.episodes if exists(ep.proprio) and ep.proprio.size > 0]
        actions = [ep.actions for ep in bundle.episodes if exists(ep.actions) and ep.actions.size > 0]

        if not states or not actions:
            return None

        stats = NormStats.from_arrays(
            states = np.concatenate([s.reshape(-1, s.shape[-1]) for s in states], axis = 0),
            actions = np.concatenate([a.reshape(-1, a.shape[-1]) for a in actions], axis = 0)
        )
        stats.save(self.norm_stats_path)
        return stats

    def _load_or_init_config(self, recap: PiZeroSix | None) -> RecapProjectConfig:
        raw = read_json(self.config_path)

        if isinstance(raw, dict):
            cfg = RecapProjectConfig.from_raw_dict(raw)

            if exists(recap) and exists(recap.config):
                for name, tcfg in recap.config.tasks.items():
                    cfg.tasks.setdefault(
                        name,
                        TaskSpec(
                            max_episode_length = int(tcfg.max_episode_length),
                            instruction = name.replace('_', ' ')
                        )
                    )

            return cfg

        if exists(recap) and exists(recap.config):
            tasks = {
                name: TaskSpec(
                    max_episode_length = int(tcfg.max_episode_length),
                    instruction = name.replace('_', ' '),
                    pretrain = tcfg.pretrain.model_dump(),
                    finetune = tcfg.finetune.model_dump()
                )
                for name, tcfg in recap.config.tasks.items()
            }
            cfg = RecapProjectConfig(
                tasks = tasks,
                task_fail_penalty = float(recap.config.task_fail_penalty)
            )
            self.save_config(cfg)
            return cfg

        return RecapProjectConfig.load(workspace = self.root)

    def save_config(self, cfg: RecapProjectConfig | None = None):
        if exists(cfg):
            self.config = cfg
        atomic_write_json(self.config_path, self.config.to_raw_dict())

    def upsert_task(self, name: str, spec: TaskSpec) -> TaskSpec:
        clean = name.strip().lower().replace(' ', '_')
        if not clean or any(ch in clean for ch in ('/', '\\', '..')):
            raise ValueError(f'Invalid task name: {name!r}')

        self.config.tasks[clean] = spec
        (self.root / clean).mkdir(parents = True, exist_ok = True)
        self.save_config()

        if exists(self.recap):
            self.recap.add_task(clean, _to_pizero_task_config(spec))

        return spec

    def delete_task(self, name: str) -> bool:
        if name not in self.config.tasks:
            return False

        del self.config.tasks[name]
        self.save_config()
        return True

    def _task_max_lengths(self) -> dict[str, int]:
        return {k: int(v.max_episode_length) for k, v in self.config.tasks.items()}

    def _task_configs_dict(self) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode = 'json') for k, v in self.config.tasks.items()}

    def ensure_pretrain_buffer(
        self,
        image_size: int | None = None,
        allow_bootstrap: bool = False
    ) -> ReplayBuffer | None:
        task_names = list(self.config.tasks)
        max_lens = self._task_max_lengths()

        if exists(self.recap) and exists(self.recap.pretrain_data):
            buf = self.recap.pretrain_data
            if hasattr(buf, 'folder'):
                sync_annotations_to_buffer(
                    Path(buf.folder),
                    buf,
                    task_names = task_names,
                    task_max_lengths = max_lens
                )
            return buf

        if is_replay_buffer_dir(self.pretrained_data_dir):
            return sync_annotations_to_buffer(
                self.pretrained_data_dir,
                task_names = task_names,
                task_max_lengths = max_lens
            )

        if self.pretrained_data_dir.exists() and adapter_registry.load_paths([self.pretrained_data_dir]).episodes:
            spec = self.model_spec or {}
            norm_stats = self._ensure_norm_stats_from_dir(self.pretrained_data_dir)
            buf, _ = build_pizero_replay_buffer(
                data_dirs = [self.pretrained_data_dir],
                dest_dir = self.pretrain_buffer_cache_dir,
                task_names = task_names,
                task_configs = self._task_configs_dict(),
                image_size = image_size or spec.get('image_size'),
                action_dim = spec.get('dim_action_input'),
                joint_dim = spec.get('dim_joint_state'),
                vocab_size = int(spec.get('num_tokens', 256)),
                tokenizer = self._effective_tokenizer(),
                norm_stats = norm_stats
            )
            return buf

        if allow_bootstrap:
            first_task = task_names[0] if task_names else 'reach_target'
            tspec = self.config.tasks.get(first_task)
            env_id = (tspec.env_id if exists(tspec) else None) or self.config.default_env_id or 'reacher2d'
            env = env_registry.create(env_id)

            try:
                collect_rollout_batch(
                    output_dir = self.pretrained_data_dir,
                    env = env,
                    num_episodes = 2,
                    policy_mode = 'heuristic',
                    task_name = first_task,
                    instruction = tspec.instruction if exists(tspec) else env.instruction,
                    max_steps = min(12, int(tspec.max_episode_length)) if exists(tspec) else 12,
                    auto_label = True,
                    device = self.device
                )
            finally:
                env.close()

            return self.ensure_pretrain_buffer(image_size = image_size, allow_bootstrap = False)

        return None

    def ensure_pizero_six(
        self,
        preset: str = 'nano',
        use_value_expert: bool = False,
        allow_bootstrap: bool = False,
        respect_saved_spec: bool = True
    ) -> PiZeroSix:
        preset_cfg = PI_ZERO_CONFIGS.get(preset, PI_ZERO_CONFIGS['nano'])
        img_size = int(preset_cfg['image_size'])

        if exists(self.recap):
            pretrain_buf = self.ensure_pretrain_buffer(
                image_size = int(getattr(getattr(self.recap.unwrapped_actor, 'vit', None), 'image_size', img_size)),
                allow_bootstrap = allow_bootstrap
            )
            if not exists(self.recap.pretrain_data) and exists(pretrain_buf):
                self.recap.pretrain_data = pretrain_buf

            for name, tspec in self.config.tasks.items():
                if name not in self.recap.task_name_id:
                    self.recap.add_task(name, _to_pizero_task_config(tspec))

            return self.recap

        checkpoint = self.config.checkpoint
        if exists(checkpoint) and not exists(self.model_spec):
            # create model first so buffer matches pretrained model's exact dims & image_size
            recap, spec = create_pizero_six(
                workspace = self.root,
                config = project_config_to_pizero(self.config),
                pretrain_data = None,
                preset = preset,
                checkpoint = checkpoint,
                use_value_expert = use_value_expert,
                value_min = self.config.value_min,
                value_max = self.config.value_max,
                value_num_bins = self.config.value_num_bins,
                mixed_precision = self.config.mixed_precision,
                device = self.device,
                respect_saved_spec = respect_saved_spec
            )
            self.recap = recap
            self.model_spec = spec
            save_workspace_model_spec(self.root, spec)

            pretrain_buf = self.ensure_pretrain_buffer(
                image_size = int(spec.get('image_size', img_size)),
                allow_bootstrap = allow_bootstrap
            )
            if exists(pretrain_buf):
                recap.pretrain_data = pretrain_buf
            return recap

        pretrain_buf = self.ensure_pretrain_buffer(
            image_size = int((self.model_spec or {}).get('image_size', img_size)),
            allow_bootstrap = allow_bootstrap
        )

        recap, spec = create_pizero_six(
            workspace = self.root,
            config = project_config_to_pizero(self.config),
            pretrain_data = pretrain_buf,
            preset = preset,
            checkpoint = checkpoint,
            use_value_expert = use_value_expert,
            value_min = self.config.value_min,
            value_max = self.config.value_max,
            value_num_bins = self.config.value_num_bins,
            mixed_precision = self.config.mixed_precision,
            device = self.device,
            respect_saved_spec = respect_saved_spec
        )

        self.recap = recap
        self.model_spec = spec
        save_workspace_model_spec(self.root, spec)
        return recap

    def _sync_rollout_buffers(self, task_name: str, recap: PiZeroSix) -> list[Path]:
        task_dir = self.root / task_name
        if not task_dir.exists():
            return []

        task_names = list(self.config.tasks)
        max_lens = self._task_max_lengths()
        task_id = recap.task_name_id.get(task_name, 0)
        actor = recap.unwrapped_actor
        img_size = getattr(getattr(actor, 'vit', None), 'image_size', None)
        synced = []

        for data_dir in sorted(d for d in task_dir.glob('*/data.*/') if d.is_dir()):
            if is_replay_buffer_dir(data_dir):
                sync_annotations_to_buffer(
                    data_dir,
                    task_names = task_names,
                    task_max_lengths = max_lens
                )
                synced.append(data_dir)
            elif adapter_registry.load_paths([data_dir]).episodes:
                build_pizero_replay_buffer(
                    data_dirs = [data_dir],
                    dest_dir = data_dir,
                    task_names = task_names,
                    task_configs = self._task_configs_dict(),
                    image_size = img_size,
                    action_dim = int(actor.dim_action_input),
                    joint_dim = int(actor.dim_joint_state),
                    vocab_size = int(actor.num_tokens),
                    default_task_id = task_id,
                    tokenizer = self._effective_tokenizer(),
                    norm_stats = self._load_norm_stats()
                )
                synced.append(data_dir)

        return synced

    def _train_steps(self, hp: TrainHyperparams, num_samples: int) -> int:
        if hp.config == 'mock':
            return 1
        if exists(hp.max_steps):
            return max(1, int(hp.max_steps))

        steps_per_epoch = max(1, num_samples // max(1, hp.batch_size))
        return max(1, min(hp.epochs * steps_per_epoch, hp.epochs * 64))

    def _next_data_dir(self, iter_dir: Path, batch_prefix: str) -> Path:
        if batch_prefix == 'batch':
            data_dir = iter_dir / f'data.batch_{int(time.time() * 1000)}'
        else:
            ids = [
                int(p.name.split('.')[-1])
                for p in iter_dir.glob('data.*')
                if p.is_dir() and p.name.split('.')[-1].isdigit()
            ]
            next_idx = max(ids) + 1 if ids else 0
            data_dir = iter_dir / f'data.{next_idx}'

        data_dir.mkdir(parents = True, exist_ok = True)
        return data_dir

    # stage 1: pretrain

    def pretrain(
        self,
        hyperparams: TrainHyperparams | None = None,
        on_step: Callable | None = None,
        cancel_event = None
    ) -> dict[str, Any]:
        hp = default(hyperparams, _default_stage_hp)
        recap = self.ensure_pizero_six(
            hp.config,
            use_value_expert = hp.use_value_expert,
            allow_bootstrap = True,
            respect_saved_spec = self.pretrained_actor_path.exists()
        )
        assert exists(recap.pretrain_data), 'Pretraining requires data in `pretrained_data/`.'

        total_frames = int(recap.pretrain_data.episode_lens[: recap.pretrain_data.num_episodes].sum())
        steps = self._train_steps(hp, total_frames)

        res = recap.pretrain(
            num_train_steps_actor = steps,
            num_train_steps_critic = steps,
            batch_size = min(hp.batch_size, max(1, total_frames)),
            lr = hp.lr,
            weight_decay = hp.weight_decay,
            max_grad_norm = hp.max_grad_norm,
            grad_accum_steps = hp.grad_accum_steps,
            freeze_vlm = hp.freeze_vlm,
            on_step = on_step,
            cancel_event = cancel_event
        )

        metrics = _stage_metrics(
            stage = 'pretrain',
            config_name = hp.config,
            res = res,
            use_value_expert = bool(recap.unwrapped_actor.has_value_expert),
            num_timesteps = total_frames
        )
        atomic_write_json(self.root / 'pretrained_metrics.json', metrics)
        return dict(status = 'ok', metrics = metrics)

    # stage 2: sft specialization

    def specialize(
        self,
        task_name: str,
        hyperparams: TrainHyperparams | None = None,
        on_step: Callable | None = None,
        cancel_event = None
    ) -> dict[str, Any]:
        if task_name not in self.config.tasks:
            raise KeyError(f'Task {task_name!r} is not defined in recap_config.json.')

        if not self.has_pretrained_model:
            raise FileNotFoundError('Must pretrain generalist first or provide a pretrained `checkpoint`.')

        hp = default(hyperparams, _default_stage_hp)
        recap = self.ensure_pizero_six(
            hp.config,
            use_value_expert = hp.use_value_expert,
            allow_bootstrap = True
        )
        assert exists(recap.pretrain_data)

        total_frames = int(recap.pretrain_data.episode_lens[: recap.pretrain_data.num_episodes].sum())
        steps = self._train_steps(hp, total_frames)

        res = recap.sft(
            task_name,
            num_train_steps_actor = steps,
            num_train_steps_critic = steps,
            batch_size = min(hp.batch_size, max(1, total_frames)),
            lr = hp.lr,
            weight_decay = hp.weight_decay,
            max_grad_norm = hp.max_grad_norm,
            grad_accum_steps = hp.grad_accum_steps,
            freeze_vlm = hp.freeze_vlm,
            overwrite = True,
            on_step = on_step,
            cancel_event = cancel_event
        )

        metrics = _stage_metrics(
            stage = 'sft',
            config_name = hp.config,
            res = res,
            task_name = task_name,
            iter_id = 0
        )
        atomic_write_json(self.root / task_name / '0' / 'metrics.json', metrics)
        return dict(status = 'ok', iter_id = 0, metrics = metrics)

    # stage 2.5: closed-loop rollouts

    def collect(
        self,
        task_name: str,
        iter_id: int,
        num_episodes: int = 2,
        env = None,
        env_id: str | None = None,
        policy_mode: str = 'auto',
        advantage_quantile: float | None = None,
        cond_scale: float | None = None,
        qgf_scale: float | None = None,
        max_steps: int | None = None,
        auto_label: bool = False,
        batch_prefix: str = 'data'
    ) -> dict[str, Any]:
        iter_dir = self.root / task_name / str(iter_id)
        if not iter_dir.exists():
            raise FileNotFoundError(f'Iteration directory {iter_dir} does not exist.')

        tspec = self.config.tasks.get(task_name) or TaskSpec(
            max_episode_length = 48,
            instruction = task_name.replace('_', ' '),
            env_id = self.config.default_env_id
        )

        fail_pen = float(default(tspec.fail_penalty, self.config.task_fail_penalty))
        q_val = default(advantage_quantile, tspec.inference_advantage_quantile)
        cfg_val = default(cond_scale, tspec.cond_scale)
        qgf_val = default(qgf_scale, tspec.qgf_scale)

        active_env = env
        if not exists(active_env) and exists(self.env) and not exists(env_id):
            active_env = self.env

        owned_env = not exists(active_env)
        if owned_env:
            resolved_env_id = env_id or tspec.env_id or self.config.default_env_id or 'reacher2d'
            active_env = env_registry.create(resolved_env_id, **(tspec.env_kwargs or {}))

        try:
            recap = self.ensure_pizero_six()
            actor = recap.unwrapped_actor
            task_id = recap.task_name_id.get(task_name, -1)

            action_horizon = 16
            if exists(recap.pretrain_data) and 'actions' in recap.pretrain_data.data:
                if recap.pretrain_data.data['actions'].ndim == 4:
                    _, _, action_horizon, _ = recap.pretrain_data.data['actions'].shape

            # optional heuristic / random seed collection

            if policy_mode in ('heuristic', 'random') and isinstance(active_env, BaseRecapEnv):
                data_dir = self._next_data_dir(iter_dir, batch_prefix)
                metrics = collect_rollout_batch(
                    output_dir = data_dir,
                    env = active_env,
                    num_episodes = num_episodes,
                    policy_mode = policy_mode,
                    task_name = task_name,
                    instruction = tspec.instruction,
                    max_steps = int(default(max_steps, tspec.max_episode_length)),
                    advantage_quantile = q_val,
                    cond_scale = cfg_val,
                    qgf_scale = qgf_val,
                    auto_label = auto_label,
                    fail_penalty = fail_pen,
                    reward_mode = tspec.reward_mode,
                    device = self.device
                )

                build_pizero_replay_buffer(
                    data_dirs = [data_dir],
                    dest_dir = data_dir,
                    task_names = list(self.config.tasks),
                    task_configs = self._task_configs_dict(),
                    image_size = getattr(getattr(actor, 'vit', None), 'image_size', None),
                    action_dim = int(actor.dim_action_input),
                    action_horizon = int(action_horizon),
                    joint_dim = int(actor.dim_joint_state),
                    vocab_size = int(actor.num_tokens),
                    default_task_id = max(0, task_id),
                    tokenizer = self._effective_tokenizer(),
                    norm_stats = self._load_norm_stats()
                )
                return dict(status = 'ok', data_id = data_dir.name, metrics = metrics)

            # native PiZeroSix closed-loop rollouts

            wrapper = None
            if _is_native_pizero_env(active_env):
                rollout_env = active_env
            elif isinstance(active_env, BaseRecapEnv):
                wrapper = PiZeroEnvWrapper(
                    active_env,
                    image_size = int(getattr(getattr(actor, 'vit', None), 'image_size', 64)),
                    instruction = tspec.instruction,
                    max_text_len = 32,
                    vocab_size = int(actor.num_tokens),
                    joint_dim = int(actor.dim_joint_state),
                    tokenizer = self._effective_tokenizer(),
                    norm_stats = self._load_norm_stats()
                )
                rollout_env = wrapper
            else:
                raise TypeError(f'Unsupported environment type: {type(active_env).__name__}')

            gather_kw: dict[str, Any] = dict(
                num_episodes = num_episodes,
                trajectory_length = int(action_horizon),
                flow_sampling_steps = 4,
                cond_scale = float(cfg_val),
                recap_step = int(iter_id),
                advantage_quantile = float(q_val),
                show_pbar = False
            )
            if qgf_val and qgf_val > 0.:
                gather_kw['qgf_scale'] = float(qgf_val)

            if exists(max_steps) or task_id < 0:
                data_dir = self._next_data_dir(iter_dir, batch_prefix)
                if (iter_dir / 'actor.pt').exists() and (iter_dir / 'critic.pt').exists():
                    recap.load(iter_dir)

                exp_buf = recap.gather_experience_from_env(
                    rollout_env,
                    steps = int(default(max_steps, tspec.max_episode_length)),
                    task_id = -1,
                    experience_store_path = data_dir,
                    **gather_kw
                )

                if task_id >= 0:
                    exp_buf.meta_data['task_id'][: exp_buf.num_episodes] = task_id
                    exp_buf.flush()

                actual_dir = data_dir
            else:
                exp_buf = recap.gather_experience_from_env(
                    rollout_env,
                    task_id = task_id,
                    iter_id = int(iter_id),
                    batch_prefix = batch_prefix,
                    **gather_kw
                )
                actual_dir = Path(exp_buf.folder)

            if exists(wrapper):
                metrics = wrapper.save_recorded_rollouts(
                    actual_dir,
                    experience_buffer = exp_buf,
                    task_name = task_name,
                    auto_label = auto_label,
                    fail_penalty = fail_pen,
                    advantage_quantile = q_val,
                    cond_scale = cfg_val,
                    qgf_scale = qgf_val
                )
            else:
                lens = [int(exp_buf.episode_lens[i]) for i in range(int(exp_buf.num_episodes))]
                rews = [float(exp_buf.data['reward'][i, : lens[i]].sum()) for i in range(len(lens))]
                metrics = build_rollout_metrics(
                    env_id = type(active_env).__name__,
                    task_name = task_name,
                    policy_mode = 'pizero_six',
                    num_episodes = len(lens),
                    success_count = sum(r > 0. for r in rews),
                    rewards = rews,
                    lengths = lens,
                    advantage_quantile = q_val,
                    cond_scale = cfg_val,
                    qgf_scale = qgf_val,
                    auto_labelled = auto_label
                )
                atomic_write_json(actual_dir / 'batch_metrics.json', metrics)

            return dict(status = 'ok', data_id = actual_dir.name, metrics = metrics)
        finally:
            if owned_env and hasattr(active_env, 'close'):
                active_env.close()

    # stage 3: recap iteration k -> k+1

    def iterate(
        self,
        task_name: str,
        iter_id: int,
        mode: str = 'full_recap',
        hyperparams: TrainHyperparams | None = None,
        on_step: Callable | None = None,
        cancel_event = None
    ) -> dict[str, Any]:
        task_dir = self.root / task_name
        curr_dir = task_dir / str(iter_id)

        if not curr_dir.exists():
            raise FileNotFoundError(f'Iteration {iter_id} for task {task_name!r} does not exist.')

        hp = default(hyperparams, _default_stage_hp)

        if mode == 'full_recap':
            recap = self.ensure_pizero_six(hp.config, use_value_expert = hp.use_value_expert)

            if not self._sync_rollout_buffers(task_name, recap):
                raise ValueError(f'No rollout data batches found for task {task_name!r}. Collect rollouts first.')

            if (curr_dir / 'actor.pt').exists() and (curr_dir / 'critic.pt').exists():
                recap.load(curr_dir)

            steps = 1 if hp.config == 'mock' else max(2, hp.epochs * 4)

            res = recap.recap_finetune(
                task_name,
                num_train_steps_actor = steps,
                num_train_steps_critic = steps,
                batch_size = hp.batch_size,
                lr = hp.lr,
                weight_decay = hp.weight_decay,
                max_grad_norm = hp.max_grad_norm,
                grad_accum_steps = hp.grad_accum_steps,
                freeze_vlm = hp.freeze_vlm,
                on_step = on_step,
                cancel_event = cancel_event
            )

            next_id = int(res['iter_id'])
            metrics = _stage_metrics(
                stage = 'recap_iterate',
                config_name = hp.config,
                res = res,
                mode = 'full_recap',
                task_name = task_name,
                iter_id = next_id,
                use_value_expert = bool(recap.unwrapped_actor.has_value_expert)
            )
            atomic_write_json(task_dir / str(next_id) / 'metrics.json', metrics)
            return dict(status = 'ok', new_iteration = next_id, next_iter_id = next_id, metrics = metrics)

        # promote finetuned actor/critic into next iteration folder

        next_id = iter_id + 1
        next_dir = task_dir / str(next_id)
        next_dir.mkdir(parents = True, exist_ok = True)

        ft_actor = self.root / 'policy_finetuned' / 'actor.pt'
        src_actor = next((p for p in (ft_actor, curr_dir / 'actor.pt') if p.exists()), None)

        if exists(src_actor):
            shutil.copy2(src_actor, next_dir / 'actor.pt')
        else:
            self.ensure_pizero_six().save(next_dir, overwrite = True)

        if not (next_dir / 'critic.pt').exists():
            src_critic = next((p for p in (curr_dir / 'critic.pt', self.pretrained_critic_path) if p.exists()), None)
            if exists(src_critic):
                shutil.copy2(src_critic, next_dir / 'critic.pt')
            else:
                torch.save(self.ensure_pizero_six().unwrapped_critic.state_dict(), str(next_dir / 'critic.pt'))

        metrics = dict(
            stage = 'recap_iterate',
            engine = 'PiZeroSix',
            mode = 'promote',
            task_name = task_name,
            iter_id = next_id,
            promoted_from_finetuned = ft_actor.exists(),
            timestamp = time.time()
        )
        atomic_write_json(next_dir / 'metrics.json', metrics)
        return dict(status = 'ok', new_iteration = next_id, next_iter_id = next_id, metrics = metrics)

    # dataset import & workspace state

    def import_dataset(
        self,
        source_path: Path | str,
        target: str = 'pretrained',
        task_name: str | None = None,
        iter_id: int | None = None,
        copy_files: bool = True
    ) -> Path:
        src = Path(source_path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f'Source dataset path does not exist: {src}')

        if target in ('pretrained', 'pretrained_data'):
            dest = self.pretrained_data_dir
            dest.mkdir(parents = True, exist_ok = True)
        elif target in ('rollout', 'iteration'):
            if not task_name:
                raise ValueError('task_name is required when target="rollout"')
            iter_dir = self.root / task_name / str(default(iter_id, 0))
            iter_dir.mkdir(parents = True, exist_ok = True)
            dest = self._next_data_dir(iter_dir, 'data')
        else:
            raise ValueError(f'Unsupported import target: {target!r}')

        if src.is_file():
            shutil.copy2(src, dest / src.name)
        elif copy_files:
            for item in src.iterdir():
                dst = dest / item.name
                if item.is_dir():
                    shutil.copytree(item, dst, dirs_exist_ok = True)
                else:
                    shutil.copy2(item, dst)
        else:
            link = dest / src.name
            if not link.exists():
                link.symlink_to(src)

        return dest

    def get_state(self) -> dict[str, Any]:
        pretrained_data = None

        if self.pretrained_data_dir.exists() and any(self.pretrained_data_dir.iterdir()):
            pretrained_data = dict(
                video_count = _count_episodes_in_dir(self.pretrained_data_dir),
                metrics = read_json(self.pretrained_data_dir / 'batch_metrics.json')
            )
        elif exists(self.recap) and exists(self.recap.pretrain_data):
            pretrained_data = dict(
                video_count = int(self.recap.pretrain_data.num_episodes),
                metrics = None
            )

        tasks_list = []

        for task_name, tspec in self.config.tasks.items():
            task_dir = self.root / task_name
            iterations = []
            latest_sr = None

            if task_dir.is_dir():
                iter_dirs = sorted(
                    (d for d in task_dir.iterdir() if d.is_dir() and d.name.isdigit()),
                    key = lambda p: int(p.name)
                )

                for iter_dir in iter_dirs:
                    iter_id = int(iter_dir.name)
                    batches = []

                    data_dirs = sorted(
                        (d for d in iter_dir.glob('data.*') if d.is_dir()),
                        key = lambda p: (0, int(p.name.split('.')[-1])) if p.name.split('.')[-1].isdigit() else (1, p.name)
                    )

                    for ddir in data_dirs:
                        anns = AnnotationStore(ddir).load_all()
                        batches.append(dict(
                            id = ddir.name,
                            path = str(ddir),
                            video_count = _count_episodes_in_dir(ddir),
                            metrics = read_json(ddir / 'batch_metrics.json'),
                            labelled_count = sum(a.task_completed != -1 for a in anns.values()),
                            expert_count = sum(bool(a.expert_segments) for a in anns.values())
                        ))

                    rates = [
                        b['metrics']['success_rate']
                        for b in batches
                        if isinstance(b['metrics'], dict) and 'success_rate' in b['metrics']
                    ]
                    rets = [
                        b['metrics']['mean_return']
                        for b in batches
                        if isinstance(b['metrics'], dict) and 'mean_return' in b['metrics']
                    ]

                    iter_sr = float(sum(rates) / len(rates)) if rates else None
                    if exists(iter_sr):
                        latest_sr = iter_sr

                    iterations.append(dict(
                        id = iter_id,
                        iter_id = iter_id,
                        actor = (iter_dir / 'actor.pt').exists(),
                        critic = (iter_dir / 'critic.pt').exists(),
                        metrics = read_json(iter_dir / 'metrics.json'),
                        success_rate = iter_sr,
                        mean_return = float(sum(rets) / len(rets)) if rets else None,
                        data = batches
                    ))

            tasks_list.append(dict(
                name = task_name,
                instruction = tspec.instruction,
                env_id = tspec.env_id,
                max_episode_length = int(tspec.max_episode_length),
                has_sft = (task_dir / '0' / 'actor.pt').exists(),
                latest_success_rate = latest_sr,
                spec = tspec.model_dump(mode = 'json'),
                iterations = iterations
            ))

        return dict(
            enabled = True,
            workspace = str(self.root),
            engine = 'PiZeroSix',
            attached_pizero_six = exists(self.recap),
            has_attached_env = exists(self.env),
            pretrained = dict(
                actor = self.has_pretrained_model,
                critic = self.pretrained_critic_path.exists() or exists(self.recap) or bool(self.config.checkpoint),
                checkpoint = self.config.checkpoint,
                has_norm_stats = self.norm_stats_path.exists(),
                metrics = read_json(self.root / 'pretrained_metrics.json')
            ),
            has_finetuned_policy = (self.root / 'policy_finetuned' / 'actor.pt').exists(),
            pretrained_data = pretrained_data,
            tasks = tasks_list,
            config = self.config.to_raw_dict()
        )

    def get_task_history(self, task_name: str) -> dict[str, Any]:
        task_info = next((t for t in self.get_state()['tasks'] if t['name'] == task_name), None)
        if not exists(task_info):
            return dict(task_name = task_name, iterations = [])

        series = []

        for it in task_info['iterations']:
            m = it.get('metrics') or {}
            batches = it.get('data') or []
            pol_loss = m.get('policy_loss', m.get('actor_loss'))

            series.append(dict(
                iter_id = it['id'],
                label = 'Iter 0 (SFT)' if it['id'] == 0 else f"Iter {it['id']} (RECAP)",
                stage = m.get('stage', 'sft' if it['id'] == 0 else 'recap_iterate'),
                episodes = sum(int(b.get('video_count', 0)) for b in batches),
                labelled = sum(int(b.get('labelled_count', 0)) for b in batches),
                success_rate = it.get('success_rate'),
                mean_return = it.get('mean_return'),
                policy_loss = pol_loss,
                actor_loss = m.get('actor_loss', pol_loss),
                critic_loss = m.get('critic_loss'),
                num_batches = len(batches),
                total_expert = sum(int(b.get('expert_count', 0)) for b in batches)
            ))

        return dict(
            task_name = task_name,
            spec = task_info.get('spec'),
            iterations = series
        )

RecapSimEngine = RecapProject
