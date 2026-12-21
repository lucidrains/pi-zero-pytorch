from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import Module
from einops import rearrange
from memmap_replay_buffer import ReplayBuffer

from pi_zero_pytorch.pi_zero import (
    Agent,
    BinnedValueLayer,
    PiZero,
    PiZeroSix,
    RecapConfig,
    SigLIP
)

from .schema import (
    DataSchema,
    atomic_write_json,
    default,
    exists,
    read_json
)

# presets

VALUE_NETWORK_CONFIGS: dict[str, dict[str, Any]] = dict(
    mock   = dict(dim = 8,   depth = 1, heads = 1, image_size = 32,  patch_size = 16),
    nano   = dict(dim = 32,  depth = 2, heads = 4, image_size = 64,  patch_size = 16),
    small  = dict(dim = 64,  depth = 2, heads = 4, image_size = 112, patch_size = 14),
    medium = dict(dim = 128, depth = 4, heads = 8, image_size = 224, patch_size = 14),
    large  = dict(dim = 256, depth = 6, heads = 8, image_size = 224, patch_size = 14)
)

PI_ZERO_CONFIGS: dict[str, dict[str, Any]] = dict(
    mock   = dict(dim = 8,   dim_action = 8,   depth = 1, heads = 1, image_size = 32,  patch_size = 16),
    nano   = dict(dim = 32,  dim_action = 32,  depth = 2, heads = 4, image_size = 32,  patch_size = 8),
    small  = dict(dim = 64,  dim_action = 64,  depth = 2, heads = 4, image_size = 64,  patch_size = 8),
    medium = dict(dim = 128, dim_action = 128, depth = 4, heads = 8, image_size = 112, patch_size = 14)
)

SPEC_ARCH_KEYS = ('dim', 'dim_action', 'depth', 'heads', 'image_size', 'patch_size')

def describe_configs() -> dict[str, Any]:
    def fmt(name, cfg, label):
        return dict(
            id = name,
            label = label,
            dim = cfg['dim'],
            depth = cfg['depth'],
            heads = cfg['heads'],
            image_size = cfg['image_size'],
            patch_size = cfg['patch_size'],
            detail = f"{cfg['dim']}d · {cfg['depth']}L · {cfg['heads']}H · {cfg['image_size']}px"
        )

    value_labels = dict(
        mock = 'Mock (1-step dry run)',
        nano = 'Nano π₀ Critic (fast CPU)',
        small = 'Small π₀ Critic',
        medium = 'Medium π₀ Critic',
        large = 'Large π₀ Critic'
    )

    policy_labels = dict(
        mock = 'Mock (1-step dry run)',
        nano = 'Nano π₀ (fast CPU)',
        small = 'Small π₀',
        medium = 'Medium π₀'
    )

    return dict(
        value = [fmt(k, v, value_labels.get(k, k.title())) for k, v in VALUE_NETWORK_CONFIGS.items()],
        policy = [fmt(k, v, policy_labels.get(k, k.title())) for k, v in PI_ZERO_CONFIGS.items()]
    )

# canonical PiZero & PiZeroSix factories

def create_pizero_model(
    preset: str = 'nano',
    dim_action_input: int = 6,
    dim_joint_state: int = 32,
    num_tokens: int = 256,
    num_tasks: int | None = None,
    use_value_expert: bool = False,
    value_min: float = -1.,
    value_max: float = 0.,
    value_num_bins: int = 201,
    advantage_dropout_prob: float = 0.3,
    lm_loss_weight: float = 0.,
    overrides: dict[str, Any] | None = None
) -> tuple[PiZero, dict[str, Any]]:
    base_cfg = PI_ZERO_CONFIGS.get(preset, PI_ZERO_CONFIGS['nano'])
    cfg = {**base_cfg, **(overrides or {})}

    dim = int(cfg['dim'])
    dim_action = int(cfg.get('dim_action', dim))
    depth = int(cfg['depth'])
    heads = int(cfg['heads'])
    image_size = int(cfg['image_size'])
    patch_size = int(cfg['patch_size'])
    dim_head = max(8, dim // max(1, heads))

    vit = SigLIP(
        image_size = image_size,
        patch_size = patch_size,
        dim = dim,
        depth = depth,
        heads = heads,
        mlp_dim = max(dim * 4, 32)
    )

    value_kwargs = dict(
        min_value = float(value_min),
        max_value = float(value_max),
        num_bins = int(value_num_bins)
    )

    model = PiZero(
        dim = dim,
        num_tokens = int(num_tokens),
        dim_action_input = int(dim_action_input),
        dim_joint_state = int(dim_joint_state),
        dim_action = dim_action,
        depth = depth,
        heads = heads,
        dim_head = dim_head,
        vit = vit,
        vit_dim = dim,
        advantage_cond = True,
        advantage_dropout_prob = float(advantage_dropout_prob),
        critic_use_discrete_bins = True,
        critic_value_kwargs = value_kwargs,
        has_value_expert = bool(use_value_expert),
        value_expert_kwargs = value_kwargs,
        num_tasks = num_tasks,
        lm_loss_weight = float(lm_loss_weight)
    )

    spec = dict(
        preset = preset,
        dim = dim,
        dim_action = dim_action,
        depth = depth,
        heads = heads,
        image_size = image_size,
        patch_size = patch_size,
        dim_action_input = int(dim_action_input),
        dim_joint_state = int(dim_joint_state),
        num_tokens = int(num_tokens),
        num_tasks = num_tasks,
        use_value_expert = bool(use_value_expert),
        value_min = float(value_min),
        value_max = float(value_max),
        value_num_bins = int(value_num_bins),
        advantage_dropout_prob = float(advantage_dropout_prob),
        lm_loss_weight = float(lm_loss_weight)
    )

    return model, spec

def create_pizero_from_spec(
    spec: dict[str, Any],
    preset: str = 'nano',
    value_min: float = -1.,
    value_max: float = 0.,
    value_num_bins: int = 201,
    advantage_dropout_prob: float = 0.3
) -> tuple[PiZero, dict[str, Any]]:
    overrides = {k: spec[k] for k in SPEC_ARCH_KEYS if k in spec}

    return create_pizero_model(
        preset = spec.get('preset', preset),
        dim_action_input = int(spec.get('dim_action_input', 6)),
        dim_joint_state = int(spec.get('dim_joint_state', 32)),
        num_tokens = int(spec.get('num_tokens', 256)),
        num_tasks = spec.get('num_tasks'),
        use_value_expert = bool(spec.get('use_value_expert', False)),
        value_min = float(spec.get('value_min', value_min)),
        value_max = float(spec.get('value_max', value_max)),
        value_num_bins = int(spec.get('value_num_bins', value_num_bins)),
        advantage_dropout_prob = float(spec.get('advantage_dropout_prob', advantage_dropout_prob)),
        lm_loss_weight = float(spec.get('lm_loss_weight', 0.)),
        overrides = overrides
    )

def save_workspace_model_spec(workspace: Path, spec: dict[str, Any]):
    atomic_write_json(Path(workspace) / 'model_config.json', spec)

def load_workspace_model_spec(workspace: Path) -> dict[str, Any] | None:
    return read_json(Path(workspace) / 'model_config.json')

def infer_dims_from_buffer(
    buffer: ReplayBuffer | None,
    schema: DataSchema | None = None
) -> tuple[int, int, int]:
    dim_act = int(schema.action_dim) if exists(schema) else 6
    dim_joint = int(schema.proprio_dim) if (exists(schema) and schema.proprio_dim > 0) else 32
    num_tokens = int(schema.vocab_size) if exists(schema) else 256

    if exists(buffer):
        if 'actions' in buffer.data:
            *_, dim_act = buffer.data['actions'].shape
            dim_act = int(dim_act)

        if 'internal' in buffer.data:
            *_, dim_joint = buffer.data['internal'].shape
            dim_joint = int(dim_joint)
        elif 'proprio' in buffer.data:
            *_, dim_joint = buffer.data['proprio'].shape
            dim_joint = int(dim_joint)

        if 'text' in buffer.data and buffer.num_episodes > 0:
            max_tok = int(buffer.data['text'][: buffer.num_episodes].max()) + 1
            num_tokens = max(num_tokens, max_tok)

    return max(1, dim_act), max(1, dim_joint), max(32, num_tokens)

def load_pretrained_pizero(
    checkpoint: Path | str,
    advantage_cond: bool = True,
    advantage_dropout_prob: float = 0.3,
    use_value_expert: bool = False,
    value_min: float = -1.,
    value_max: float = 0.,
    value_num_bins: int = 201
) -> tuple[PiZero, dict[str, Any]]:
    ckpt_str = str(checkpoint)
    ckpt_path = Path(ckpt_str)

    # local saved PiZero checkpoint (.pt file or workspace folder with model_config.json)

    local_weights = None
    local_spec = None

    if ckpt_path.is_file() and ckpt_path.suffix == '.pt':
        local_weights = ckpt_path
        local_spec = load_workspace_model_spec(ckpt_path.parent) or load_workspace_model_spec(ckpt_path.parent.parent)
    elif ckpt_path.is_dir() and not (ckpt_path / 'config.json').exists():
        for name in ('pretrained-actor.pt', 'actor.pt', 'pizero.pt'):
            cand = ckpt_path / name
            if cand.exists():
                local_weights = cand
                break
        local_spec = load_workspace_model_spec(ckpt_path) or load_workspace_model_spec(ckpt_path.parent)

    if exists(local_weights):
        payload = torch.load(str(local_weights), map_location = 'cpu', weights_only = False)

        if isinstance(payload, dict) and 'state_dict' in payload:
            state_dict = payload['state_dict']
            local_spec = payload.get('spec') or payload.get('pizero_spec') or local_spec
        else:
            state_dict = payload

        if not exists(local_spec):
            raise ValueError(
                f'Cannot infer PiZero architecture for {local_weights}. '
                'Expected `model_config.json` alongside checkpoint or a dict payload with `spec`.'
            )

        merged_spec = {
            **local_spec,
            'use_value_expert': bool(use_value_expert or local_spec.get('use_value_expert', False)),
            'value_min': float(local_spec.get('value_min', value_min)),
            'value_max': float(local_spec.get('value_max', value_max)),
            'value_num_bins': int(local_spec.get('value_num_bins', value_num_bins)),
            'advantage_dropout_prob': float(local_spec.get('advantage_dropout_prob', advantage_dropout_prob))
        }
        model, spec = create_pizero_from_spec(merged_spec)
        model.load_state_dict(state_dict, strict = False)
        spec['checkpoint'] = str(ckpt_path.resolve())
        return model, spec

    # OpenPI / HuggingFace / GCS checkpoint folder or repo id

    value_kwargs = dict(
        min_value = float(value_min),
        max_value = float(value_max),
        num_bins = int(value_num_bins)
    )

    model = PiZero.from_checkpoint(
        ckpt_str,
        advantage_cond = advantage_cond,
        advantage_dropout_prob = float(advantage_dropout_prob),
        critic_use_discrete_bins = True,
        critic_value_kwargs = value_kwargs,
        has_value_expert = bool(use_value_expert),
        value_expert_kwargs = value_kwargs
    )

    spec = dict(
        preset = 'pretrained',
        checkpoint = ckpt_str,
        dim = int(model.dim),
        dim_action = int(model.dim_action),
        dim_action_input = int(model.dim_action_input),
        dim_joint_state = int(model.dim_joint_state),
        num_tokens = int(model.num_tokens),
        image_size = int(getattr(getattr(model, 'vit', None), 'image_size', 224)),
        use_value_expert = bool(model.has_value_expert),
        value_min = float(value_min),
        value_max = float(value_max),
        value_num_bins = int(value_num_bins),
        advantage_dropout_prob = float(advantage_dropout_prob)
    )

    return model, spec

def create_pizero_six(
    workspace: Path | str,
    config: dict | RecapConfig,
    pretrain_data: ReplayBuffer | None = None,
    schema: DataSchema | None = None,
    preset: str = 'nano',
    checkpoint: Path | str | None = None,
    dim_action_input: int | None = None,
    dim_joint_state: int | None = None,
    num_tokens: int | None = None,
    use_value_expert: bool = False,
    value_min: float = -1.,
    value_max: float = 0.,
    value_num_bins: int = 201,
    advantage_dropout_prob: float = 0.3,
    inference_advantage_quantile: float = 0.9,
    mixed_precision: str | None = None,
    cpu: bool | None = None,
    device: torch.device | str | None = None,
    respect_saved_spec: bool = True
) -> tuple[PiZeroSix, dict[str, Any]]:
    workspace_path = Path(workspace)
    workspace_path.mkdir(parents = True, exist_ok = True)

    saved = load_workspace_model_spec(workspace_path) if respect_saved_spec else None

    if exists(checkpoint):
        model, spec = load_pretrained_pizero(
            checkpoint,
            advantage_cond = True,
            advantage_dropout_prob = advantage_dropout_prob,
            use_value_expert = use_value_expert,
            value_min = value_min,
            value_max = value_max,
            value_num_bins = value_num_bins
        )
    elif exists(saved) and saved.get('preset') == 'pretrained' and saved.get('checkpoint'):
        model, spec = load_pretrained_pizero(
            saved['checkpoint'],
            advantage_cond = True,
            advantage_dropout_prob = float(saved.get('advantage_dropout_prob', advantage_dropout_prob)),
            use_value_expert = bool(saved.get('use_value_expert', use_value_expert)),
            value_min = float(saved.get('value_min', value_min)),
            value_max = float(saved.get('value_max', value_max)),
            value_num_bins = int(saved.get('value_num_bins', value_num_bins))
        )
    elif exists(saved):
        model, spec = create_pizero_from_spec(
            saved,
            preset = preset,
            value_min = value_min,
            value_max = value_max,
            value_num_bins = value_num_bins,
            advantage_dropout_prob = advantage_dropout_prob
        )
    else:
        inferred_act, inferred_joint, inferred_tokens = infer_dims_from_buffer(pretrain_data, schema)
        model, spec = create_pizero_model(
            preset = preset,
            dim_action_input = default(dim_action_input, inferred_act),
            dim_joint_state = default(dim_joint_state, inferred_joint),
            num_tokens = default(num_tokens, inferred_tokens),
            use_value_expert = use_value_expert,
            value_min = value_min,
            value_max = value_max,
            value_num_bins = value_num_bins,
            advantage_dropout_prob = advantage_dropout_prob
        )

    if not exists(cpu):
        if exists(device):
            cpu = str(device).startswith('cpu')
        else:
            cpu = not (torch.cuda.is_available() or torch.backends.mps.is_available())

    accelerate_kwargs = {}
    if exists(mixed_precision) and mixed_precision != 'no' and not cpu:
        accelerate_kwargs['mixed_precision'] = mixed_precision

    agent = Agent(model, critic_use_discrete_bins = True)

    recap = PiZeroSix(
        agent,
        pretrain_data = pretrain_data,
        config = config,
        cpu = bool(cpu),
        workspace_folder = str(workspace_path),
        inference_advantage_quantile = float(inference_advantage_quantile),
        accelerate_kwargs = accelerate_kwargs
    )

    return recap, spec

# lightweight standalone critic (fallback when no PiZeroSix is attached)

class MultiViewValueNetwork(Module):
    def __init__(
        self,
        image_size: int = 112,
        patch_size: int = 14,
        dim: int = 64,
        depth: int = 2,
        heads: int = 4,
        min_value: float = -1.,
        max_value: float = 0.,
        num_bins: int = 201,
        max_views: int = 8,
        proprio_dim: int = 0
    ):
        super().__init__()

        self._cfg = dict(
            image_size = int(image_size),
            patch_size = int(patch_size),
            dim = int(dim),
            depth = int(depth),
            heads = int(heads),
            min_value = float(min_value),
            max_value = float(max_value),
            num_bins = int(num_bins),
            max_views = int(max_views),
            proprio_dim = int(proprio_dim)
        )

        self.image_size = int(image_size)
        self.dim = int(dim)
        self.num_bins = int(num_bins)
        self.max_views = int(max_views)
        self.proprio_dim = int(proprio_dim)

        self.siglip = SigLIP(
            image_size = self.image_size,
            patch_size = int(patch_size),
            dim = self.dim,
            depth = int(depth),
            heads = int(heads),
            mlp_dim = max(self.dim * 4, 32)
        )

        self.view_embed = nn.Parameter(torch.randn(self.max_views, self.dim) * 0.02)

        self.proprio_proj = None
        if self.proprio_dim > 0:
            self.proprio_proj = nn.Sequential(
                nn.Linear(self.proprio_dim, self.dim),
                nn.SiLU(),
                nn.Linear(self.dim, self.dim)
            )

        self.norm = nn.LayerNorm(self.dim)
        self.to_value = BinnedValueLayer(
            dim = self.dim,
            min_value = float(min_value),
            max_value = float(max_value),
            num_bins = self.num_bins
        )

    def get_config(self) -> dict[str, Any]:
        return dict(self._cfg)

    def forward(
        self,
        images: Tensor,
        proprio: Tensor | None = None,
        return_value_and_logits: bool = False
    ):
        if images.ndim == 5:
            batch_size, _, num_views, _, _ = images.shape
            flat = rearrange(images, 'b c v h w -> (b v) c h w')
            view_pooled = self.siglip(flat).mean(dim = 1)
            view_pooled = rearrange(view_pooled, '(b v) d -> b v d', b = batch_size)

            view_idx = torch.arange(num_views, device = images.device).clamp(max = self.max_views - 1)
            pooled = (view_pooled + self.view_embed[view_idx]).mean(dim = 1)
        elif images.ndim == 4:
            pooled = self.siglip(images).mean(dim = 1) + self.view_embed[0]
        else:
            raise ValueError(f'Expected 4D or 5D images tensor, got shape {tuple(images.shape)}')

        if exists(self.proprio_proj) and exists(proprio) and proprio.shape[-1] == self.proprio_dim:
            pooled = pooled + self.proprio_proj(proprio.to(pooled))

        return self.to_value(self.norm(pooled), return_value_and_logits = return_value_and_logits)

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        images: Tensor,
        proprio: Tensor | None = None
    ):
        values, logits = self.forward(images, proprio = proprio, return_value_and_logits = True)
        probs = logits.softmax(dim = -1)
        bins = self.to_value.bins.to(probs)

        variance = ((bins.unsqueeze(0) - values.unsqueeze(-1)).square() * probs).sum(dim = -1)
        std = variance.clamp_min(0.).sqrt()

        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim = -1)
        norm_entropy = entropy / max(math.log(self.num_bins), 1e-6)
        return values, std, norm_entropy

SmallValueNetwork = MultiViewValueNetwork

# critic checkpoints

def save_critic_checkpoint(
    path: Path,
    model: Module,
    config_name: str,
    spec: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None
):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)

    reserved = {'format', 'state_dict', 'config', 'config_name', 'pizero_spec'}
    extra = {k: v for k, v in (metrics or {}).items() if k not in reserved}

    if isinstance(model, PiZero):
        payload = {
            **extra,
            'format': 'pizero_critic_v1',
            'state_dict': model.state_dict(),
            'pizero_spec': spec or {},
            'config_name': config_name
        }
    else:
        payload = {
            **extra,
            'format': 'recap_value_v2',
            'state_dict': model.state_dict(),
            'config': model.get_config() if hasattr(model, 'get_config') else {},
            'config_name': config_name
        }

    torch.save(payload, str(path))

def load_critic_checkpoint(
    path: Path,
    device: torch.device = torch.device('cpu')
) -> tuple[Module, dict[str, Any]]:
    ckpt = torch.load(str(path), map_location = device, weights_only = False)

    if not isinstance(ckpt, dict) or 'state_dict' not in ckpt:
        raise ValueError(f'Unrecognized value checkpoint format at {path}')

    if ckpt.get('format') == 'pizero_critic_v1':
        spec = dict(ckpt.get('pizero_spec') or {})
        base, _ = create_pizero_from_spec(spec)
        model = base.create_critic(critic_use_discrete_bins = True).to(device)
    else:
        model = MultiViewValueNetwork(**dict(ckpt.get('config') or {})).to(device)

    model.load_state_dict(ckpt['state_dict'], strict = False)
    model.eval()
    return model, ckpt

save_value_checkpoint = save_critic_checkpoint
load_value_checkpoint = load_critic_checkpoint
