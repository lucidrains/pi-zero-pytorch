from __future__ import annotations

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import math
import bisect
from random import random, randrange
from shutil import rmtree
from pathlib import Path

from beartype import beartype
from beartype.door import is_bearable
from beartype.typing import Callable, Literal

from inspect import signature
from copy import deepcopy
from contextlib import contextmanager, nullcontext
from functools import partial, wraps
from collections import namedtuple
from itertools import count

import numpy as np
from numpy import ndarray

import torch
import torch.nn.functional as F
from torch import pi, nn, arange, cat, stack, tensor, as_tensor, Tensor, broadcast_tensors, is_tensor, full, from_numpy
from torch.autograd import grad as torch_grad
from torch.nn import Module, ModuleList
from torch.distributions.beta import Beta
from mean_conc_beta import Beta as MeanConcBeta, TransformedBeta

from torch.utils._pytree import tree_map, tree_flatten, tree_unflatten

from torch.utils.data import TensorDataset, ConcatDataset, DataLoader, Dataset

from torchdiffeq import odeint

from ema_pytorch import EMA

from adam_atan2_pytorch import AdamAtan2

import einx
from einops.layers.torch import Rearrange
from einops import rearrange, repeat, reduce, einsum, pack, unpack

from hl_gauss_pytorch import HLGaussLayer

from assoc_scan import AssocScan

from evolutionary_policy_optimization import LatentGenePool

from x_evolution import EvoStrategy

from x_mlps_pytorch import MLP

import tqdm

from memmap_replay_buffer import ReplayBuffer

from accelerate import Accelerator

from pydantic import BaseModel, Field, model_validator

import json

from torch_einops_utils import (
    maybe,
    cast_tensor,
    clamp,
    directed_clamp,
    device_dtype,
    exclusive_cumsum,
    frozen,
    trainable_parameters,
    pad_right_ndim,
    pad_right_ndim_to,
    pad_at_dim,
    pad_left_at_dim,
    pad_right_at_dim,
    pack_with_inverse,
    pad_sequence,
    slice_left_at_dim,
    slice_right_at_dim,
    tree_map_detach,
    uniform_like,
    and_masks,
    lens_to_mask,
    masked_mean
)

from torch_einops_utils.shape import (
    shape,
    size,
    is_shape,
    assert_shape
)

from pi_zero_pytorch.attend import (
    create_pizero_flex_attn_fn,
    flex_attention,
    max_neg_value,
    pizero_attend
)

# ein notation

# b - batch
# n - sequence
# na - seq of actions
# nt - seq of text tokens
# nv - seq of visual tokens
# ns - seq of additional internal state tokens
# nm - seq of memory tokens
# nfa - seq of frozen actions
# d - dimension
# da - action dimension
# djs - joint state dimension
# c - image channels
# h - image height
# w - image width
# f - image frames
# s - residual streams (hyper connections paper)
# e - episodes
# t - time steps

# token layout for transformer
# vision and language tokens are autoregressive causal mask, actions, interal states + joint bidirectional amongst own tokens, but still autoregressive with respect to other tokens

# [state token groups] [action token groups] -> [autoregressive masking] [bidirectional]
# [external state] [visual tokens] [language tokens] [maybe reward / condition token] [action registers] [joint state + internal state] [actions]

# for an attempt to introduce recurrence, all tokens above can be flanked by read and write memory tokens
# [read memory tokens] [...] [write memory tokens]

# constants

LinearNoBias = partial(nn.Linear, bias = False)

# helper functions

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def identity(t):
    return t

def divisible_by(num, den):
    return (num % den) == 0

def sample(prob):
    return random() < prob

def xnor(x, y):
    return not (x ^ y)

def save_args_kwargs(fn):
    @wraps(fn)
    def decorated(self, *args, **kwargs):
        self._init_args_kwargs = (args, kwargs)
        return fn(self, *args, **kwargs)

    return decorated

def tree_map_tensor(t, fn):
    return tree_map(lambda el: fn(el) if is_tensor(el) else el, t)

def to_device(t, device):
    return tree_map_tensor(t, lambda el: el.to(device))

def move_input_tensors_to_device(fn):

    @wraps(fn)
    def decorated_fn(self, *args, **kwargs):
        args, kwargs = to_device((args, kwargs), self.device)
        return fn(self, *args, **kwargs)

    return decorated_fn

def temp_batch_dim(fn):

    @wraps(fn)
    def inner(*args, **kwargs):
        args, kwargs = tree_map(lambda t: rearrange(t, '... -> 1 ...') if is_tensor(t) else t, (args, kwargs))

        out = fn(*args, **kwargs)

        out = tree_map(lambda t: rearrange(t, '1 ... -> ...') if is_tensor(t) else t, out)
        return out

    return inner

def cycle(it):
    while True:
        for batch in it:
            yield batch

# tensor helpers

def is_tensor_empty(t):
    return t.numel() == 0

def log(t, eps = 1e-20):
    return t.clamp(min = eps).log()

def l2norm(t, dim = -1, eps = 1e-6):
    return F.normalize(t, dim = dim, eps = eps)

def straight_through(src, tgt):
    return src + (tgt - src).detach()

def tree_flatten_with_inverse(input):
    out, tree_spec = tree_flatten(input)

    def inverse(output):
        return tree_unflatten(output, tree_spec)

    return out, inverse

def project(x, y):
    x, inverse = pack_with_inverse(x, 'b *')
    y, _ = pack_with_inverse(y, 'b *')

    dtype = x.dtype
    high_prec = torch.float32 if x.device.type == 'mps' else torch.float64
    x, y = x.to(high_prec), y.to(high_prec)
    unit = l2norm(y, dim = -1)

    parallel = (x * unit).sum(dim = -1, keepdim = True) * unit
    orthogonal = x - parallel

    return inverse(parallel).to(dtype), inverse(orthogonal).to(dtype)

# flow related

def log_snr_to_alpha_sigma(log_snr):
    alpha = log_snr.sigmoid().sqrt()
    sigma = (-log_snr).sigmoid().sqrt()
    return alpha, sigma

def sample_antithetic_noise(t, num_samples, antithetic = True):
    # antithetic noise pairing (+z, -z) - Jia et al. https://arxiv.org/abs/2506.06185

    batch_size, *dims = t.shape
    num_draws = math.ceil(num_samples / 2) if antithetic else num_samples

    noise = torch.randn((batch_size, num_draws, *dims), device = t.device, dtype = t.dtype)
    return cat((noise, -noise), dim = 1)[:, :num_samples] if antithetic and num_samples > 1 else noise

def sample_antithetic_times(t, num_samples, max_time = 1., antithetic = True):
    batch_size = t.shape[0]
    num_draws = math.ceil(num_samples / 2) if antithetic else num_samples

    times = torch.rand((batch_size, num_draws), device = t.device, dtype = t.dtype) * max_time
    return cat((times, times), dim = 1)[:, :num_samples] if antithetic and num_samples > 1 else times

# rotary embedding

class RotaryEmbedding(Module):
    def __init__(self, dim, theta = 10000):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, t, device = None):
        if isinstance(t, int):
            t = torch.arange(t, device = device)

        t = t.type_as(self.inv_freq)
        freqs = torch.einsum('... i , j -> ... i j', t, self.inv_freq)
        freqs = torch.cat((freqs, freqs), dim = -1)

        return freqs

def rotate_half(x):
    x1, x2 = x.chunk(2, dim = -1)
    return torch.cat((-x2, x1), dim = -1)

def apply_rotary_pos_emb(pos, t):
    return (t * pos.cos()) + (rotate_half(t) * pos.sin())

# gemma rms norm

class RMSNorm(Module):
    def __init__(self, dim, eps = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        x_float = x.float()
        output = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + self.eps)
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

# siglip encoder

class SimpleAttention(Module):
    def __init__(self, dim, heads = 16, dim_head = 72, norm_eps = 1e-6, norm_klass = nn.LayerNorm):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = norm_klass(dim, eps = norm_eps)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = True)
        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        sim = einsum(q, k, 'b h i d, b h j d -> b h i j') * self.scale
        attn = sim.softmax(dim = -1, dtype = torch.float32).to(sim.dtype)

        out = einsum(attn, v, 'b h i j, b h j d -> b h i d')
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class FeedForward(Module):
    def __init__(
        self,
        dim,
        dim_inner = None,
        expand_factor = 4.,
        glu = False,
        bias = False,
        rmsnorm = False,
        norm_klass = None,
        norm_eps = 1e-6,
        norm_all = False,
        activation = None
    ):
        super().__init__()
        activation = default(activation, 'silu' if glu else 'gelu_tanh')

        if isinstance(activation, str):
            if activation == 'silu':
                activation = nn.SiLU()
            elif activation in ('gelu', 'gelu_pytorch_tanh', 'gelu_new', 'gelu_tanh', 'gelu_fast'):
                activation = nn.GELU(approximate = 'tanh' if activation != 'gelu' else 'none')
            else:
                 raise ValueError(f'unknown activation {activation}')

        self.activation = activation
        dim_inner = default(dim_inner, int(dim * expand_factor * (2 / 3 if glu else 1)))

        norm_klass = default(norm_klass, (RMSNorm if rmsnorm else nn.LayerNorm))
        self.norm = norm_klass(dim, eps = norm_eps) if norm_klass != nn.Identity else nn.Identity()

        self.glu = glu

        self.proj_in = nn.Linear(dim, dim_inner * (2 if glu else 1), bias = bias)
        self.proj_out = nn.Linear(dim_inner, dim, bias = bias)

        self.post_proj_in_norm = RMSNorm(dim_inner, eps = norm_eps) if norm_all else nn.Identity()
        self.post_proj_out_norm = RMSNorm(dim, eps = norm_eps) if norm_all else nn.Identity()

    def forward(self, x):
        x = self.norm(x)
        x = self.proj_in(x)

        if self.glu:
            gate, x = x.chunk(2, dim = -1)
            x = self.activation(gate) * x
        else:
            x = self.activation(x)

        x = self.post_proj_in_norm(x)
        out = self.proj_out(x)
        return self.post_proj_out_norm(out)

class SigLIP(Module):
    def __init__(
        self,
        image_size = 224,
        patch_size = 14,
        dim = 1152,
        depth = 27,
        heads = 16,
        mlp_dim = 4304,
        norm_eps = 1e-6,
        norm_klass = nn.LayerNorm,
        activation = 'gelu_tanh'
    ):
        super().__init__()
        num_patches = (image_size // patch_size) ** 2
        dim_head = dim // heads

        self.image_size = image_size
        self.patch_size = patch_size

        self.to_patch_embed = nn.Sequential(
            nn.Conv2d(3, dim, kernel_size = patch_size, stride = patch_size),
            Rearrange('b c h w -> b (h w) c')
        )

        self.pos_embed = nn.Parameter(torch.randn(num_patches, dim))

        self.layers = ModuleList([])
        for _ in range(depth):
            self.layers.append(ModuleList([
                SimpleAttention(dim, heads, dim_head, norm_eps = norm_eps, norm_klass = norm_klass),
                FeedForward(dim = dim, dim_inner = mlp_dim, bias = True, norm_eps = norm_eps, norm_klass = norm_klass, activation = activation)
            ]))

        self.norm = norm_klass(dim, eps = norm_eps)

    def forward(self, x):
        _, _, img_height, img_width = x.shape
        if (img_height, img_width) != (self.image_size, self.image_size):
            x = F.interpolate(x, size = (self.image_size, self.image_size), mode = 'bilinear', align_corners = False)

        x = self.to_patch_embed(x)
        num_patches = size(x, 'b [n] ...')

        x = x + self.pos_embed[:num_patches]

        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        out = self.norm(x)
        if isinstance(out, tuple):
            out = out[0]
        return out

# classes

def mps_compatible(fn):
    @wraps(fn)
    def inner(*args, **kwargs):
        device = kwargs.get('device')
        use_mps = exists(device) and torch.device(device).type == 'mps'

        if use_mps:
            kwargs.update(device = 'cpu')

        out = fn(*args, **kwargs)

        if use_mps:
            out = out.to(device)

        return out

    return inner

@mps_compatible  # aten::_sample_dirichlet has no MPS kernel
def default_sample_times(
    shape,
    s = 0.999,
    alpha = 1.5,
    beta = 1,
    device = None
):
    """ they propose to sample times from Beta distribution - last part of appendix part B """

    alpha = full(shape, alpha, device = device)
    beta = full(shape, beta, device = device)
    sampled = Beta(alpha, beta).sample()
    return (1. - sampled) * s


# inpainting softmask, for real-time action chunking
# https://arxiv.org/abs/2506.07339 - eq (5)

def create_soft_inpaint_mask(
    chunk_len,
    condition_len,  # 'd' in the equation, action that is frozen
    generate_len,   # 's' in the equation, action being generated
    device = None
):
    transition_len = chunk_len - condition_len - generate_len
    assert transition_len >= 0, 'invalid lens, chunk length must be greater than the sum of the condition and generation lengths'

    # use same notation as paper

    H, s, d = chunk_len, generate_len, condition_len

    i = torch.arange(chunk_len, device = device)

    # transition exponential decay equation from frozen to generate section

    c = (H - s - i) / (H - s - d + 1)
    mask = c * (c.exp() - 1) / (math.exp(1) - 1)

    # inplace for 1 and 0 on left and right

    mask[:condition_len] = 1.
    mask[(H - s):] = 0.

    return mask

class SoftMaskInpainter(Module):
    def __init__(
        self,
        condition_len,
        transition_len,
        generate_len
    ):
        super().__init__()
        assert condition_len > 0 and generate_len > 0 and transition_len >= 0

        self.trajectory_length = condition_len + transition_len + generate_len

        soft_mask = create_soft_inpaint_mask(self.trajectory_length, condition_len, generate_len)
        soft_mask = rearrange(soft_mask, 'na -> 1 na 1')

        self.register_buffer('soft_mask', soft_mask, persistent = False)

    def pad_frozen(
        self,
        frozen_actions: Tensor # float[b nfa d]
    ):
        traj_len = self.trajectory_length
        frozen_len = size(frozen_actions, 'b [nfa] ...')

        if frozen_len >= traj_len:
            return frozen_actions[:, -traj_len:]

        return pad_at_dim(frozen_actions, (0, traj_len - frozen_len), dim = 1)

    def forward(
        self,
        frozen_actions: Tensor, # float[b nfa d]
        new_actions: Tensor     # float[b na d]
    ):
        frozen_actions = self.pad_frozen(frozen_actions)

        if self.soft_mask.device != new_actions.device:
            self.soft_mask = self.soft_mask.to(new_actions.device)

        return new_actions.lerp(frozen_actions, self.soft_mask)

# action guidance related

class RTCGuidance(Module):
    def __init__(
        self,
        guidance_weight_beta = 5.
    ):
        super().__init__()
        self.register_buffer('beta', tensor(guidance_weight_beta), persistent = False)

    def with_model_and_frozen_actions(
        self,
        model: Module,
        frozen_actions: Tensor, # float[b na d]
        soft_mask: tuple[int, int, int] | Tensor, # float[na] | float[1 na 1]
        input_time_arg_name = 'times',
        input_noised_actions_arg_name = 'actions',
        add_guidance_to_flow = True,
        flow_fn_name = 'forward',
        eps = 1e-4
    ):

        flow_fn = getattr(model, flow_fn_name, None)
        assert exists(flow_fn)

        sig = signature(flow_fn)

        if isinstance(soft_mask, tuple):
            soft_mask = SoftMaskInpainter(*soft_mask).soft_mask

        param_names = set(sig.parameters.keys())
        assert input_time_arg_name in param_names and input_noised_actions_arg_name in param_names

        def fn(*args, **kwargs):
            bound_args = sig.bind(*args, **kwargs).arguments

            # extract the time and noise actions from the flow function being invoked on pi-zero

            times = bound_args[input_time_arg_name]
            noise_actions = bound_args[input_noised_actions_arg_name]

            # make sure the input into the flow function has requires_grad turned on

            noise_actions.requires_grad_()

            # the actual forward

            output = flow_fn(*args, **kwargs)

            # assume predicted flow is first tensor

            (pred_flow, *rest), inverse_flatten = tree_flatten_with_inverse(output)

            # invoke the proposal

            guidance = self.forward(noise_actions, pred_flow, frozen_actions, times, soft_mask, eps)

            if add_guidance_to_flow:
                pred_flow = pred_flow + guidance

            # constitute output

            output = inverse_flatten((pred_flow, *rest))

            if add_guidance_to_flow:
                return output

            return output, guidance

        return fn

    def forward(
        self,
        noise_actions: Tensor,  # float[b na d]
        pred_actions: Tensor,   # float[b na d]
        frozen_actions: Tensor, # float[b na d]
        times: Tensor,          # float[] | float[b]
        soft_mask: Tensor,      # float[na] | float[1 na 1]
        eps = 1e-4
    ):

        assert noise_actions.requires_grad, 'the input noised actions must have had grad enabled'

        # handle variables

        beta = self.beta

        if soft_mask.ndim == 1:
            soft_mask = rearrange(soft_mask, 'nfa -> 1 nfa 1')

        # take care of the weight, which decays over time, clamped at beta at time = 0

        r_tau_squared = (1 - times).square() / (times.square() + (1 - times).square())

        guidance_weight = torch.minimum(beta, (1 - times) / (times * r_tau_squared).clamp_min(eps))

        if guidance_weight.ndim == 1:
            guidance_weight = rearrange(guidance_weight, 'b -> b 1 1')

        # now carry out equation 2 for vjp

        error = soft_mask * (frozen_actions - pred_actions)
        vjp_scalar = (error.detach() * pred_actions).sum()

        gradient = torch.autograd.grad(vjp_scalar, noise_actions)[0]

        return gradient * guidance_weight

# the layer that projects from the embedding to a prediction of binned values (from -1. to 0.) in pi0.6
# alternative is the HL gauss layer proposed from deepmind

class BinnedValueLayer(Module):
    def __init__(
        self,
        dim,
        min_value = -1.,
        max_value = 0.,
        num_bins = 201,
        hard_discrete_targets = True
    ):
        super().__init__()
        self.num_bins = num_bins

        # params

        self.to_pred = LinearNoBias(dim, num_bins)

        self.hard_discrete_targets = hard_discrete_targets

        # bins

        bins = torch.linspace(min_value, max_value, num_bins)
        self.register_buffer('bins', bins, persistent = False)

    def value_to_prob(
        self,
        value: Tensor, # float[...]
        temperature = 0.1,
        hard = False
    ) -> Tensor: # float[... bins]
        distance = einx.subtract('..., bins -> ... bins', value, self.bins).abs()

        if hard and not value.requires_grad:
            return F.one_hot(distance.argmin(dim = -1), num_classes = self.num_bins).float()

        prob = (-distance / temperature).softmax(dim = -1)

        if not hard:
            return prob

        one_hot = F.one_hot(distance.argmin(dim = -1), num_classes = self.num_bins).float()

        return straight_through(prob, one_hot)

    def loss_fn(
        self,
        pred,
        target,
        reduction = 'none',
        hard_discretized_target: bool | None = None
    ):
        if pred.ndim == 1:
            pred = log(self.value_to_prob(pred))

        if target.ndim == 1:
            hard = default(hard_discretized_target, self.hard_discrete_targets)
            target = self.value_to_prob(target, hard = hard)

        return F.cross_entropy(pred, target, reduction = reduction)

    def project_distribution(
        self,
        rewards: Tensor,                  # float[...]
        next_probs: Tensor | None = None, # float[... bins]
        dones: Tensor | None = None,      # bool[...] | float[...]
        gamma: float = 0.99
    ) -> Tensor: # float[... bins]
        # c51 bellman projection onto bins

        batch_shape = shape(rewards, '...')
        num_bins, device = self.num_bins, rewards.device
        dtype = next_probs.dtype if exists(next_probs) else (rewards.dtype if rewards.is_floating_point() else self.bins.dtype)
        bins = self.bins.to(device = device, dtype = dtype)

        if num_bins == 1:
            return torch.ones((*batch_shape, 1), **device_dtype(bins))

        v_min, v_max = bins[0], bins[-1]
        delta = (v_max - v_min) / (num_bins - 1)
        rewards = rearrange(rewards.to(dtype), '... -> ... 1')

        if exists(next_probs):
            not_done = rearrange((~dones.bool()).to(dtype), '... -> ... 1') if exists(dones) else 1.
            atoms = rewards + gamma * not_done * bins
            probs = next_probs
        else:
            atoms = rewards
            probs = torch.ones_like(rewards)

        pos = clamp((clamp(atoms, v_min, v_max) - v_min) / delta, 0., num_bins - 1)
        lower = pos.floor().long()
        upper = clamp(lower + 1, hi = num_bins - 1)

        weight_upper = pos - lower.to(dtype)
        weight_lower = 1. - weight_upper

        projected = torch.zeros((*batch_shape, num_bins), **device_dtype(bins))
        projected.scatter_add_(-1, lower, probs * weight_lower)
        projected.scatter_add_(-1, upper, probs * weight_upper)
        return projected

    def cdf(
        self,
        logits_or_probs: Tensor, # float[... bins]
        values: Tensor,          # float[...]
        is_logits: bool = True
    ) -> Tensor: # float[...] in [0, 1]
        # piecewise-linear cdf

        probs = logits_or_probs.softmax(dim = -1) if is_logits else logits_or_probs

        if self.num_bins == 1:
            return torch.ones_like(values, dtype = probs.dtype)

        bins = self.bins.to(probs)
        delta = (bins[-1] - bins[0]) / (self.num_bins - 1)

        pos = clamp((values.to(probs.dtype) - (bins[0] - delta)) / delta, 0., self.num_bins)
        bin_idx = clamp(pos.floor().long(), hi = self.num_bins - 1)
        frac = clamp(pos - bin_idx.to(probs.dtype), 0., 1.)

        cdf_left = exclusive_cumsum(probs, dim = -1)
        prob_at_bin = einx.get_at('... [bins], ... -> ...', probs, bin_idx)
        cdf_at_bin = einx.get_at('... [bins], ... -> ...', cdf_left, bin_idx)

        return clamp(cdf_at_bin + frac * prob_at_bin, 0., 1.)

    def forward(
        self,
        embed,
        return_value_and_logits = False
    ):

        logits = self.to_pred(embed)
        prob = logits.softmax(dim = -1)

        values = reduce(prob * self.bins, '... bins -> ...', 'sum')

        if not return_value_and_logits:
            return values

        return values, logits

# continuous quantile advantage conditioning

ValueReturn = namedtuple('ValueReturn', ('v', 'v_logits', 'q', 'q_logits', 'quantile'))

# value expert one-way segment rules (0: prefix, 1: joint, 2: action, 3: v, 4: q)

VALUE_ATTN_RULES = (
    (True,  False, False, False, False), # prefix -> prefix
    (True,  True,  False, False, False), # joint  -> prefix, joint
    (True,  True,  True,  False, False), # action -> prefix, joint, action
    (True,  True,  False, True,  False), # v      -> prefix, joint, v
    (True,  True,  True,  False, True),  # q      -> prefix, joint, action, q
)

def to_quantiles(q, batch_size, device):
    if not exists(q):
        return torch.zeros((batch_size,), device = device)

    q = cast_tensor(q, dtype = torch.float, device = device)
    q = repeat(q, '-> b', b = batch_size) if q.ndim == 0 else q
    assert_shape(q, 'b', b = batch_size)
    return clamp(q, 0., 1.)

def sample_advantage_quantile(
    quantiles: Tensor, # float[b] in [0, 1]
    dropout_prob: float = 0.
) -> tuple[Tensor, Tensor]:
    # sample upper-tail quantile in [0, p] with weight 2p

    quantiles = clamp(quantiles, 0., 1.)
    sampled = uniform_like(quantiles, 0., quantiles)
    weights = 2. * quantiles

    if dropout_prob > 0.:
        drop = torch.rand_like(quantiles) < dropout_prob
        sampled = sampled.masked_fill(drop, 0.)
        weights = weights.masked_fill(drop, 1.)

    return sampled, weights

# attention

class JointAttention(Module):
    @beartype
    def __init__(
        self,
        dim,
        dim_action = None,       # separate dimension for action tokens (input/output)
        dim_value = None,
        dim_head = 64,
        heads = 8,
        kv_heads = None,
        dropout = 0.,
        accept_memories = False,
        accept_value = False,
        actions_norm_all = False,
        learned_value_action_residual_mix = False,
        norm_eps = 1e-6,
        rotary_emb: RotaryEmbedding | None = None,
        attn_value_gating = False  # whether to apply gating to attention values
    ):
        super().__init__()
        self.scale = dim_head ** -0.5

        self.heads = heads
        self.dim_head = dim_head

        kv_heads = default(kv_heads, heads)
        self.kv_heads = kv_heads

        assert divisible_by(heads, kv_heads)
        self.query_groups = heads // kv_heads

        dim_inner = dim_head * heads
        dim_kv_inner = dim_head * kv_heads

        self.q_kv_split = (dim_inner, dim_kv_inner, dim_kv_inner)
        self.actions_qkvg_split = (dim_inner, dim_kv_inner, dim_kv_inner, dim_inner)

        # action input/output dimension defaults to state dimension for backwards compatibility
        dim_action = default(dim_action, dim)
        self.dim_action = dim_action

        self.rotary_emb = rotary_emb

        self.split_heads = Rearrange('b n (h d) -> b h n d', d = dim_head)

        self.merge_heads = Rearrange('b h n d -> b n (h d)')

        self.rmsnorm = RMSNorm(dim, eps = norm_eps)

        # state parameters

        self.to_qkv = nn.Linear(dim, (heads + 2 * kv_heads) * dim_head, bias = False)
        self.to_out = LinearNoBias(dim_inner, dim)

        # maybe memory parameters

        self.accept_memories = accept_memories

        self.mem_rmsnorm = RMSNorm(dim, eps = norm_eps) if accept_memories else None
        self.to_mem_qkv = LinearNoBias(dim, (heads + 2 * kv_heads) * dim_head) if accept_memories else None
        self.to_mem_out = LinearNoBias(dim_inner, dim) if accept_memories else None

        # value expert

        self.accept_value = accept_value

        dim_value = default(dim_value, dim_action)
        self.dim_value = dim_value

        self.value_rmsnorm = RMSNorm(dim_value, eps = norm_eps) if accept_value else None
        self.to_value_qkv = LinearNoBias(dim_value, (heads + 2 * kv_heads) * dim_head) if accept_value else None
        self.to_value_out = LinearNoBias(dim_inner, dim_value) if accept_value else None

        # action parameters - use dim_action for input/output but same heads
        # split QKV from gate projection for cleaner control
        self.attn_value_gating = attn_value_gating
        
        self.to_actions_qkv = LinearNoBias(dim_action, (heads + 2 * kv_heads) * dim_head)
        self.actions_qkv_split = (dim_inner, dim_kv_inner, dim_kv_inner)
        
        # separate gate projection, only created if gating is enabled
        if attn_value_gating:
            self.to_actions_gate = LinearNoBias(dim_action, dim_inner)
            nn.init.zeros_(self.to_actions_gate.weight)  # zero-init so (1 + gate) = 1 initially
        else:
            self.to_actions_gate = None

        self.to_actions_out = LinearNoBias(dim_inner, dim_action)

        # norms for all action linears
        # from Bytedance's GR-3

        self.actions_norm_all = actions_norm_all

        if actions_norm_all:
            self.actions_q_norm = RMSNorm(dim_head, eps = norm_eps)
            self.actions_k_norm = RMSNorm(dim_head, eps = norm_eps)
            self.actions_v_norm = RMSNorm(dim_head, eps = norm_eps)
            self.actions_out_norm = RMSNorm(dim_action, eps = norm_eps)

        # identity probes for surgery

    def forward_actions_with_cached_state(
        self,
        actions,
        cached_state_keys_values: tuple[Tensor, Tensor],
        memories: tuple[Tensor, Tensor] | None = None,
        rotary_emb = None,
        mask: Tensor | None = None, # bool[b n]
        ar_mask: Tensor | None = None, # int[b n]
        return_keys_values = False,
        flex_attn_fn: Callable | None = None,
        knowledge_insulate = False
    ):

        aq, ak, av = self.to_actions_qkv(actions).split(self.actions_qkv_split, dim = -1)
        
        # optional gating
        if self.attn_value_gating:
            ag = self.to_actions_gate(actions)
            ag = self.split_heads(ag)
        else:
            ag = None

        aq, ak, av = tuple(self.split_heads(t) for t in (aq, ak, av))

        if self.actions_norm_all:
            aq, ak, av = tuple(norm(t) for norm, t in zip((self.actions_q_norm, self.actions_k_norm, self.actions_v_norm), (aq, ak, av)))

        q = aq
        mk, mv = cached_state_keys_values

        # handle read, write memories

        assert not (self.accept_memories ^ exists(memories))

        if exists(memories):
            _, write_memories = memories
            write_memories = self.mem_rmsnorm(write_memories)

        # concat cache key / values with action key / values

        if exists(rotary_emb):
            action_len = size(aq, '... [na] d')
            rotary_emb_actions = rotary_emb[..., -action_len:, :]

            q = apply_rotary_pos_emb(rotary_emb_actions, q)
            ak = apply_rotary_pos_emb(rotary_emb_actions, ak)

        # concat cache key / values with action key / values

        k, v = tuple(cat(tensors, dim = -2) for tensors in zip((mk, mv), (ak, av)))

        # attention

        out = pizero_attend(
            q, k, v,
            scale = self.scale,
            prefix_len = size(mk, '... [n] d'),
            mask = mask,
            ar_mask = ar_mask,
            knowledge_insulate = knowledge_insulate,
            flex_attn_fn = flex_attn_fn
        )

        # optional gate - use (1 + gates) so zero-init produces identity

        if self.attn_value_gating and exists(ag):
            out = out * (1. + ag)

        # merge attention heads

        out = self.merge_heads(out)

        actions_out = self.to_actions_out(out)

        if self.actions_norm_all:
            actions_out = self.actions_out_norm(actions_out)

        if not return_keys_values:
            return actions_out

        return actions_out, (mk, mv, ak, av)

    def forward_only_vision_language(
        self,
        state: Tensor, # float[b n d]
        num_visual_tokens = 0,
        is_prefix = False,
        rotary_emb = None
    ) -> Tensor: # float[b n d]

        state = self.rmsnorm(state)

        device = state.device

        q, k, v = self.to_qkv(state).split(self.q_kv_split, dim = -1)

        q, k, v = tuple(self.split_heads(t) for t in (q, k, v))

        if exists(rotary_emb):
            q = apply_rotary_pos_emb(rotary_emb, q)
            k = apply_rotary_pos_emb(rotary_emb, k)

        # attention

        q = q * self.scale

        if self.query_groups > 1:
            k = repeat(k, 'b h n d -> b (h g) n d', g = self.query_groups)
            v = repeat(v, 'b h n d -> b (h g) n d', g = self.query_groups)

        sim = einsum(q, k, 'b h i d, b h j d -> b h i j')

        causal_mask = torch.ones(*shape(sim, 'b h [i j]'), dtype = torch.bool, device = device).triu(1)

        if is_prefix:
            causal_mask.fill_(False)
        elif num_visual_tokens > 0:
            causal_mask[:, :num_visual_tokens] = False
            causal_mask[:num_visual_tokens, :num_visual_tokens] = False

        sim = sim.masked_fill(causal_mask, max_neg_value(sim))

        attn = sim.softmax(dim = -1, dtype = torch.float32).to(sim.dtype)

        out = einsum(attn, v, 'b h i j, b h j d -> b h i d')

        # merge attention heads

        out = self.merge_heads(out)

        return self.to_out(out)

    def project_qkv(self, x, to_qkv, split = None):
        split = default(split, self.q_kv_split)
        return tuple(self.split_heads(t) for t in to_qkv(x).split(split, dim = -1))

    def forward(
        self,
        multimodal_seq,
        actions = None,
        multimodal_prefix_bidirectional_length = 0,
        rotary_emb = None,
        memories: tuple[Tensor, Tensor] | None = None,
        mask: Tensor | None = None,      # bool[b n]
        ar_mask: Tensor | None = None,   # bool[b n]
        seg_ids: Tensor | None = None,   # int[n] | int[b n]
        seg_rules: Tensor | None = None, # bool[s s]
        return_keys_values = False,
        flex_attn_fn: Callable | None = None,
        knowledge_insulate = False,
        discretized_action_length = 0,
        value_tokens: Tensor | None = None,
        cached_state_keys_values: tuple[Tensor, Tensor] | None = None
    ):
        assert exists(actions) ^ exists(value_tokens), 'pass either actions or value_tokens'
        is_value = exists(value_tokens)
        assert not (is_value and not self.accept_value), 'JointAttention initialized with accept_value = False'

        multimodal_len = size(multimodal_seq, '... [n] d') if exists(multimodal_seq) else 0
        mq, mk, mv = self.project_qkv(self.rmsnorm(multimodal_seq), self.to_qkv) if exists(multimodal_seq) else (None, None, None)

        # action or value expert

        ag = None

        if is_value:
            sq, sk, sv = self.project_qkv(self.value_rmsnorm(value_tokens), self.to_value_qkv)
        else:
            sq, sk, sv = self.project_qkv(actions, self.to_actions_qkv, self.actions_qkv_split)

            if self.attn_value_gating:
                ag = self.split_heads(self.to_actions_gate(actions))

            if self.actions_norm_all:
                sq, sk, sv = tuple(norm(t) for norm, t in zip((self.actions_q_norm, self.actions_k_norm, self.actions_v_norm), (sq, sk, sv)))

        if exists(multimodal_seq):
            q, k, v = tuple(cat(tensors, dim = -2) for tensors in zip((mq, mk, mv), (sq, sk, sv)))
        else:
            q, k, v = sq, sk, sv

        # handle read, write memories

        has_memories = exists(memories) and any([m.numel() > 0 for m in memories])

        assert not (self.accept_memories ^ has_memories)
        assert not (has_memories and exists(cached_state_keys_values))

        if has_memories:
            memories, unpack_memories = pack_with_inverse(memories, 'b * d')
            memories = self.mem_rmsnorm(memories)

            mqkv = self.to_mem_qkv(memories)
            mqkv_read, mqkv_write = unpack_memories(mqkv, 'b * d')

            mqr, mkr, mvr = tuple(self.split_heads(t) for t in mqkv_read.split(self.q_kv_split, dim = -1))
            mqw, mkw, mvw = tuple(self.split_heads(t) for t in mqkv_write.split(self.q_kv_split, dim = -1))

            k = cat((mkr, k, mkw), dim = -2)
            v = cat((mvr, v, mvw), dim = -2)
            q, attn_output_unpack_memories = pack_with_inverse((mqr, q, mqw), 'b h * d')

        mem_read_len = size(mkr, '... [n] d') if has_memories else 0
        cached_len = size(cached_state_keys_values[0], '... [n] d') if exists(cached_state_keys_values) else 0
        prefix_len = mem_read_len + cached_len + multimodal_len

        # rotary embedding

        if exists(rotary_emb):
            rotary_new = rotary_emb[..., cached_len:, :] if cached_len > 0 else rotary_emb
            q = apply_rotary_pos_emb(rotary_new, q)
            k = apply_rotary_pos_emb(rotary_new, k)

        if exists(cached_state_keys_values):
            prev_k, prev_v = cached_state_keys_values
            k = cat((prev_k, k), dim = -2)
            v = cat((prev_v, v), dim = -2)

        if exists(multimodal_seq) or exists(cached_state_keys_values):
            mk = k[:, :, mem_read_len:prefix_len, :]
            mv = v[:, :, mem_read_len:prefix_len, :]
            sk = k[:, :, prefix_len:, :]
            sv = v[:, :, prefix_len:, :]

        out = pizero_attend(
            q, k, v,
            scale = self.scale,
            prefix_len = prefix_len,
            mask = mask,
            mem_read_len = mem_read_len,
            ar_mask = ar_mask,
            seg_ids = seg_ids,
            seg_rules = seg_rules,
            prefix_bidirectional_length = multimodal_prefix_bidirectional_length,
            discretized_action_length = discretized_action_length,
            knowledge_insulate = knowledge_insulate,
            flex_attn_fn = flex_attn_fn
        )

        # optional gating of values - use (1 + gates) so zero-init produces identity

        if self.attn_value_gating and exists(ag):
            gates = pad_at_dim(1. + ag, (size(out, '... [n] d') - size(ag, '... [n] d'), 0), value = 1., dim = -2)
            out = out * gates

        # split out memories

        if self.accept_memories:
            mem_read_out, out, mem_write_out = attn_output_unpack_memories(out)

        # merge attention heads

        out = self.merge_heads(out)

        # separate output projections

        mout, sout = out[:, :multimodal_len], out[:, multimodal_len:]

        mout = self.to_out(mout) if multimodal_len > 0 else None

        if is_value:
            sout = self.to_value_out(sout)
        else:
            sout = self.to_actions_out(sout)

            if self.actions_norm_all:
                sout = self.actions_out_norm(sout)

        output = (mout, sout)

        if self.accept_memories:
            mem_out, unpack_memories = pack_with_inverse((mem_read_out, mem_write_out), 'b h * d')
            mem_out = self.merge_heads(mem_out)
            mem_out = self.to_mem_out(mem_out)

            output = (*output, unpack_memories(mem_out, 'b * d'))

        if not return_keys_values:
            return output

        return output, (mk, mv, sk, sv)

# actions need time conditioning
# ada-ln zero from DiT - here we will improvise with adaptive rmsnorm

class SinusoidalEmbed(Module):
    def __init__(self, dim, min_period = 0.004, max_period = 4.0):
        super().__init__()
        half_dim = dim // 2
        fraction = torch.linspace(0.0, 1.0, half_dim, dtype = torch.float64)
        period = min_period * (max_period / min_period) ** fraction
        scaling_factor = (2 * math.pi / period).float()
        self.register_buffer('scaling_factor', scaling_factor)

    def forward(self, times):
        fourier_input = einx.multiply('..., d -> ... d', times, self.scaling_factor.to(times.dtype))
        return cat((fourier_input.sin(), fourier_input.cos()), dim = -1)

class AdaptiveRMSNorm(Module):
    def __init__(
        self,
        dim,
        dim_cond,
        eps = 1e-6
    ):
        super().__init__()
        self.eps = eps
        self.to_modulation = nn.Linear(dim_cond, dim * 3)
        
        # For weight sync compatibility - stores the base weight
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.zeros(dim))


    def forward(self, x, cond, return_gate = False):
        x_float = x.float()
        raw_normed = (pow(x_float, 2).mean(-1, keepdim = True) + self.eps).rsqrt() * x_float

        if not exists(cond):
            w = self.norm.weight.float()
            out = raw_normed * (1. + w)
            return (out, None) if return_gate else out

        if cond.ndim == 2:
            cond = rearrange(cond, 'b d -> b 1 d')

        modulation = self.to_modulation(cond)
        scale, shift, gate = modulation.chunk(3, dim = -1)

        # With conditioning - just use modulation's scale, no extra weight
        out = raw_normed * (1. + scale) + shift


        if return_gate:
            return out.to(x.dtype), gate

        return out.to(x.dtype)

class AdaptiveLayerscale(Module):
    def __init__(
        self,
        dim,
        dim_cond,
        adaln_zero_bias_init_value = -2.
    ):
        super().__init__()
        adaln_zero_gamma_linear = nn.Linear(dim_cond, dim)
        nn.init.zeros_(adaln_zero_gamma_linear.weight)
        nn.init.constant_(adaln_zero_gamma_linear.bias, adaln_zero_bias_init_value)

        self.to_adaln_zero_gamma = adaln_zero_gamma_linear

    def forward(self, actions, cond):
        if not exists(cond):
            return actions

        if cond.ndim == 2:
            cond = rearrange(cond, 'b d -> b 1 d')

        gamma = self.to_adaln_zero_gamma(cond)
        return actions * gamma.sigmoid()

# main class

class PiZero(Module):
    @beartype
    @save_args_kwargs
    def __init__(
        self,
        dim,
        num_tokens,
        dim_action_input,
        dim_joint_state,
        dim_action = None,           # separate dimension for action tokens (for PI weight loading)
        dim_time_cond = None,
        time_mlp_depth = 1,
        time_sinusoidal = False,
        time_min_period = 0.004,
        time_max_period = 4.,
        time_infused_action_tokens = False,
        layer_time_cond = True,
        depth = 12,
        dim_head = 64,
        heads = 8,
        kv_heads = None,
        use_flex_attn = False,
        ff_expand_factor = 4.,
        action_ff_expand_factor = None,  # separate expand factor for action feedforward
        norm_eps = 1e-6,
        vit: Module | None = None,
        vit_dim = None,
        external_state_encoders: Module | list[Module] | None = None,
        dim_internal_state: int | None = None,
        num_action_register_tokens = 4,
        pi05 = False,
        bidirectional_language_prefix = False,
        token_scale: float | None = None,  # Override token scaling (None = auto sqrt(dim), 1.0 = no scaling)
        attn_kwargs: dict = dict(),
        ff_kwargs: dict = dict(),
        activation: str = 'silu',
        lm_pad_id = -1,
        lm_loss_weight = 1.,
        model_predict_output: Literal['flow', 'clean'] = 'flow', # dreamer4 as well as https://arxiv.org/abs/2511.13720 - something is going around, make sure it is not missed.
        max_timesteps = 16,
        flow_loss_weight = 1.,
        sample_times_fn = default_sample_times,
        rtc_guidance = None,                 # use the guidance proposed in https://arxiv.org/abs/2506.07339, which in turn is inspired by training-free guidance paper, which in turn from pseudo-inverse paper.
        train_time_rtc = False,
        train_time_rtc_max_delay = None,
        sample_guidance_beta = 5.,           # corresponds to the beta max guidance term in the RTC paper
        sample_soft_mask_lens: tuple[int, int, int] | None = None, # (condition, transition, generation) lengths - default to frozen action seq dimension 'nfa' above for condition len with 0 transition, but can be overridden
        reward_tokens_dropout_prob = 0.,
        advantage_cond = False,
        advantage_dropout_prob = 0.,
        has_value_expert = False,
        dim_value_expert = None,
        value_expert_kwargs: dict = dict(),
        value_loss_weight = 1.,
        num_recurrent_memory_tokens = 0,
        num_residual_streams = 1,
        dim_latent = None,
        action_dit_norm_all_linears = True,  # Cheang et al. https://arxiv.org/abs/2507.15493v1 - in GR-3, Bytedance shares the finding that aggressive normalization of the action diffusion transformer (one after each linear), stabilizes training and greatly improves results
        predict_task_status_head = False,    # Cheang et al. https://arxiv.org/abs/2507.15493v1 - an important detail in the paper where they add a prediction head for task status; they generate negative pairs of language - action samples and force the network to predict "invalid" label. this made the robot follow the language significantly better.
        num_tasks = None,
        num_task_status = 3,
        task_status_is_invalid = 2,          # the index for which the task status is invalid - `-1` in paper, but we'll do 2 here
        task_status_loss_weight = 1.,
        use_spo = True,                      # Xie et al. https://arxiv.org/abs/2401.16025 - validated by PI to learn while PPO is unstable and does not - will start adopting SPO for all future on-policy work, until some paper points out deficiencies
        use_asymmetric_spo = True,           # FPO++ paper proposes combining ppo and spo
        is_critic = False,                   # whether this model is used as the critic, with the histogram classification loss from Imani et al. https://arxiv.org/html/2402.13425v1
        critic_use_discrete_bins = True,     # use the categorical discrete binning of the rewards (which is normalized to between -1. and 0.) for pi0.6
        critic_value_kwargs: dict = dict(
            min_value = -10.,
            max_value = 10.,
            num_bins = 50
        ),
        odeint_kwargs: dict = dict(
            atol = 1e-5,
            rtol = 1e-5,
            method = 'midpoint'
        ),
        predict_discretized_action_aux_loss = False,
        predict_discrete_action_loss_weight = 0.1,
        discrete_action_pad_id = -1,
        xm_candidates = 1,                   # explorative modeling (forward xm) - Gladstone et al. https://arxiv.org/abs/2607.27372
        xm_antithetic_noise = True,
        predict_action_concentration = False, # Saied et al. https://arxiv.org/abs/2610.40271 + mean-conc-beta readout
        action_bounds = (-1., 1.),
        action_beta_kwargs: dict = dict(),
        action_conc_loss_weight = 1.,
        detach_action_conc_features = True,
        max_action_conc: float | None = 200.,
    ):
        super().__init__()
        dim_time_cond = default(dim_time_cond, dim * 2)
        dim_action = default(dim_action, dim)
        action_ff_expand_factor = default(action_ff_expand_factor, ff_expand_factor)

        self.dim = dim
        self.token_scale = default(token_scale, dim ** 0.5)

        self.dim_action = dim_action

        # flex attention related

        assert not (use_flex_attn and not exists(flex_attention)), 'flex attention cannot be used'
        self.use_flex_attn = use_flex_attn
        self.pi05 = pi05
        self.bidirectional_language_prefix = bidirectional_language_prefix

        # vit

        self.vit = vit

        self.maybe_to_image_tokens = nn.Linear(vit_dim, dim) if exists(vit_dim) else nn.Identity()

        self.attn_kwargs = {**attn_kwargs, 'kv_heads': kv_heads, 'norm_eps': norm_eps}

        # embedding

        self.num_tokens = num_tokens
        self.token_emb = nn.Embedding(num_tokens, dim)

        # joint state tokens
        # projects to dim_action (aligned with PI weights)

        self.dim_joint_state = dim_joint_state
        self.to_joint_state_tokens = nn.Linear(dim_joint_state, dim_action)

        self.dim_internal_state = default(dim_internal_state, dim_action)
        self.to_internal_state_tokens = nn.Linear(self.dim_internal_state, dim_action) if exists(dim_internal_state) else nn.Identity()

        # additional external states

        external_state_encoders = default(external_state_encoders, [])
        self.external_state_encoders = ModuleList(external_state_encoders)

        # actions - use dim_action for action token dimension

        self.dim_action_input = dim_action_input

        self.action_register_tokens = nn.Parameter(torch.zeros(num_action_register_tokens, dim_action))
        nn.init.normal_(self.action_register_tokens, std = 0.02)

        self.to_action_tokens = nn.Linear(dim_action_input, dim_action)

        # time conditioning
        
        self.time_infused_action_tokens = time_infused_action_tokens
        self.layer_time_cond = layer_time_cond

        # if time-infused, sinusoidal dim should match dim_action
        # cats [action_tokens (1024), sinusoidal (1024)] -> 2048

        in_dim = dim_action if pi05 else dim
        time_embed = SinusoidalEmbed(in_dim, min_period = time_min_period, max_period = time_max_period)

        if time_infused_action_tokens:
            self.infusion_time_embed = SinusoidalEmbed(dim_action, min_period = time_min_period, max_period = time_max_period)

        # we can reuse to_time_cond for infusion or layer conditioning
        # for PI0, it's used for infusion

        out_dim = dim_action if not layer_time_cond else dim_time_cond
        hidden_dims = (dim_time_cond,) * (time_mlp_depth - 1) if time_mlp_depth > 1 else ()

        self.to_time_cond = nn.Sequential(
            time_embed,
            MLP(in_dim, *hidden_dims, out_dim, activation = nn.SiLU(), activate_last = layer_time_cond)
        )

        # action-time fusion (pi0)

        self.to_action_time_fuse = nn.Identity()

        if time_infused_action_tokens:
            self.to_action_time_fuse = MLP(dim_action * 2, dim_action, dim_action, activation = nn.SiLU())

        # latent variable / gene conditioning

        can_accept_latent = exists(dim_latent)
        self.can_accept_latent = can_accept_latent

        if can_accept_latent:
            self.to_latent_cond = MLP(dim_latent, dim_time_cond * 2, dim_time_cond, activation = nn.SiLU())

            last_linear = self.to_latent_cond.layers[-1]
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

        # positional embedding

        self.rotary_emb = RotaryEmbedding(dim_head)

        # recurrent memory parameters and logic

        self.has_recurrent_memories = num_recurrent_memory_tokens > 0

        self.memory_tokens = nn.Parameter(torch.zeros(num_recurrent_memory_tokens, dim))
        nn.init.normal_(self.memory_tokens, std = 0.02)

        self.final_norm_write_memories = RMSNorm(dim, eps = norm_eps) if self.has_recurrent_memories else None

        assert not (is_critic and has_value_expert), 'standalone critic cannot attach a value expert'
        assert not (has_value_expert and num_recurrent_memory_tokens > 0), 'value expert is not supported with recurrent memory tokens'

        dim_value_expert = default(dim_value_expert, dim_action)
        self.dim_value_expert = dim_value_expert

        # attention and feedforward

        layers = []
        cond_layers = []

        for i in range(depth):
            is_first_block = i == 0

            layers.append(ModuleList([
                JointAttention(dim = dim, dim_action = dim_action, dim_value = dim_value_expert, dim_head = dim_head, heads = heads, actions_norm_all = action_dit_norm_all_linears, accept_memories = self.has_recurrent_memories, accept_value = has_value_expert, learned_value_action_residual_mix = not is_first_block, **self.attn_kwargs),
                FeedForward(dim = dim, expand_factor = ff_expand_factor, glu = True, rmsnorm = True, norm_eps = norm_eps, activation = activation, **ff_kwargs),
                FeedForward(dim = dim_action, expand_factor = action_ff_expand_factor, glu = True, norm_klass = nn.Identity, norm_all = action_dit_norm_all_linears, norm_eps = norm_eps, activation = activation, **ff_kwargs),
                FeedForward(dim = dim, expand_factor = ff_expand_factor, glu = True, rmsnorm = True, norm_eps = norm_eps, **ff_kwargs) if self.has_recurrent_memories else None,
                FeedForward(dim = dim_value_expert, expand_factor = action_ff_expand_factor, glu = True, rmsnorm = True, norm_eps = norm_eps, activation = activation, **ff_kwargs) if has_value_expert else None
            ]))

            # pi05: adaptiveRMSNorm with time conditioning
            # pi0: plain RMSNorm without time conditioning

            if layer_time_cond:
                cond_layers.append(ModuleList([
                    AdaptiveRMSNorm(dim_action, dim_time_cond, eps = norm_eps),
                    AdaptiveRMSNorm(dim_action, dim_time_cond, eps = norm_eps),
                ]))
            else:
                cond_layers.append(ModuleList([
                    RMSNorm(dim_action, eps = norm_eps),
                    RMSNorm(dim_action, eps = norm_eps),
                ]))

        self.layers = ModuleList(layers)
        self.cond_layers = ModuleList(cond_layers)


        self.final_norm = RMSNorm(dim, eps = norm_eps)

        if not layer_time_cond:
            self.final_actions_norm = RMSNorm(dim_action, eps = norm_eps)
        else:
            self.final_actions_norm = AdaptiveRMSNorm(dim_action, dim_time_cond, eps = norm_eps)

        # unembedding

        self.state_to_logits = LinearNoBias(dim, num_tokens)

        # explicit task conditioning without prompt

        self.num_tasks = num_tasks
        self.has_task_cond = exists(num_tasks) and num_tasks > 0

        if self.has_task_cond:
            self.task_emb = nn.Embedding(num_tasks, dim)
            
            # Add a Null Task Token
            self.null_task_token = nn.Parameter(torch.randn(dim))

        # to task status prediction

        self.to_task_status = LinearNoBias(dim, num_task_status)
        self.task_status_is_invalid = task_status_is_invalid
        self.task_status_loss_weight = task_status_loss_weight

        # actor related

        self.actions_to_pred_flow = None
        self.loss_fn = None

        if not is_critic:
            self.actions_to_pred_flow = nn.Linear(dim_action, dim_action_input)
            self.loss_fn = nn.MSELoss(reduction = 'none')

        # learned action concentration readout (mean-conc-beta)

        self.predict_action_concentration = predict_action_concentration and not is_critic
        self.action_conc_loss_weight = action_conc_loss_weight
        self.detach_action_conc_features = detach_action_conc_features
        self.max_action_conc = max_action_conc
        self.actions_to_pred_conc = None
        self.action_beta = None

        if self.predict_action_concentration:
            self.action_beta = MeanConcBeta(bounds = action_bounds, **action_beta_kwargs)
            self.actions_to_pred_conc = MLP(dim_action, dim_action, dim_action_input, activation = nn.SiLU())

            nn.init.normal_(self.actions_to_pred_conc.layers[-1].weight, std = 0.01)
            nn.init.zeros_(self.actions_to_pred_conc.layers[-1].bias)

        # use simple policy optimization

        self.use_spo = use_spo

        self.use_asymmetric_spo = use_asymmetric_spo

        # whether the model outputs x0 or flow

        self.model_predict_output = model_predict_output
        self.max_timesteps = max_timesteps

        # critic related

        self.is_critic = is_critic

        self.critic_use_discrete_bins = critic_use_discrete_bins

        if critic_use_discrete_bins:
            self.to_critic_value = BinnedValueLayer(
                dim,
                **critic_value_kwargs
            )
        else:
            self.to_critic_value = HLGaussLayer(
                dim,
                hl_gauss_loss = critic_value_kwargs
            )

        # the language token id padding id, for fine-tuning as well as taking care of the masking on top of causal mask

        self.lm_pad_id = lm_pad_id

        # flow related


        # reward classifier free guidance

        self.reward_tokens_dropout_prob = reward_tokens_dropout_prob

        self.null_reward_token = nn.Parameter(torch.randn(dim))
        
        # advantage conditioning and value expert

        self.has_value_expert = has_value_expert
        self.can_advantage_cond = advantage_cond or has_value_expert
        self.advantage_dropout_prob = advantage_dropout_prob
        self.value_loss_weight = value_loss_weight

        if self.can_advantage_cond:
            self.to_advantage_token = nn.Sequential(
                SinusoidalEmbed(dim, min_period = time_min_period, max_period = time_max_period),
                MLP(dim, dim, dim, activation = nn.SiLU()),
                Rearrange('b d -> b 1 d')
            )
            self.to_action_advantage = nn.Linear(dim, dim_action)

        if has_value_expert:
            self.to_value_joint_state = nn.Linear(dim_joint_state, dim_value_expert)
            self.to_value_actions = nn.Linear(dim_action_input, dim_value_expert)
            self.v_token = nn.Parameter(torch.randn(dim_value_expert) * 0.02)
            self.q_token = nn.Parameter(torch.randn(dim_value_expert) * 0.02)
            self.register_buffer('value_attn_rules', tensor(VALUE_ATTN_RULES, dtype = torch.bool), persistent = False)
            self.final_value_norm = RMSNorm(dim_value_expert, eps = norm_eps)
            self.to_v = BinnedValueLayer(dim_value_expert, **value_expert_kwargs)
            self.to_q = BinnedValueLayer(dim_value_expert, **value_expert_kwargs)

        # time sampling related

        self.sample_times_fn = default(sample_times_fn, torch.rand)

        # soft mask for sampling with inpainting of frozen actions

        self.soft_mask_inpainter = SoftMaskInpainter(*sample_soft_mask_lens) if exists(sample_soft_mask_lens) else None

        # guidance as proposed in their RTC paper

        rtc_guidance = default(rtc_guidance, model_predict_output == 'flow')
        self.rtc_guidance = RTCGuidance(sample_guidance_beta) if rtc_guidance else None

        # train time RTC related - https://arxiv.org/abs/2512.05964

        self.train_time_rtc = train_time_rtc

        assert not train_time_rtc or exists(train_time_rtc_max_delay)
        self.train_time_rtc_max_delay = train_time_rtc_max_delay

        # predicting discretized action auxiliary loss

        self.predict_discretized_action_aux_loss = predict_discretized_action_aux_loss

        if predict_discretized_action_aux_loss:
            # https://arxiv.org/abs/2501.09747

            from transformers import AutoProcessor
            self.discretized_action_tokenizer = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)

            self.discretized_action_vocab_size = self.discretized_action_tokenizer.vocab_size
            self.discrete_action_embeds = nn.Embedding(self.discretized_action_vocab_size + 1, dim)

            self.to_discrete_action_pred = nn.Sequential(
                RMSNorm(dim),
                LinearNoBias(dim, self.discretized_action_vocab_size)
            )

            self.discrete_action_pad_id = discrete_action_pad_id

        # loss related

        self.lm_loss_weight = lm_loss_weight
        self.predict_discrete_action_loss_weight = predict_discrete_action_loss_weight

        self.flow_loss_weight = flow_loss_weight

        # explorative modeling

        assert xm_candidates >= 1
        self.xm_candidates = xm_candidates
        self.xm_antithetic_noise = xm_antithetic_noise

        # sampling related

        self.odeint_fn = partial(odeint, **odeint_kwargs)

        self.register_buffer('zero', torch.tensor(0.), persistent = False)


        # tensor typing

        self._nm = num_recurrent_memory_tokens

    @staticmethod
    def from_checkpoint(
        folder: str | Path = 'checkpoints/pi0_base',
        **kwargs
    ):
        import json
        from safetensors import safe_open
        from pi_zero_pytorch.load import (
            create_pizero_config_for_pi0,
            build_converted_state_dict,
            download_pi0_weights
        )

        folder = Path(folder)

        if not folder.exists():
            folder = Path(download_pi0_weights(folder))

        config_path = folder / 'config.json'
        weights_path = folder / 'model.safetensors'
        pizero_weights_path = folder / 'pizero.pt'

        assert config_path.exists(), f'config file not found at "{str(config_path)}"'

        with open(config_path) as f:
            config = json.load(f)

        pz_config = create_pizero_config_for_pi0(config)

        pz_config.update(kwargs)

        if 'vit' not in pz_config:
            pz_config['vit'] = SigLIP(norm_eps = pz_config['norm_eps'])
            pz_config['vit_dim'] = 1152

        model = PiZero(**pz_config)

        if not pizero_weights_path.exists():
            print('Converting weights to pizero.pt...')
            with safe_open(weights_path, framework = 'pt') as pi_weights:
                build_converted_state_dict(pi_weights, model.state_dict())
                torch.save(model.state_dict(), pizero_weights_path)

            return model

        new_state = torch.load(pizero_weights_path, weights_only = True, mmap = True)
        model.load_state_dict(new_state, strict = False)

        return model

    def action_params_for_evolution(self):
        action_params = set()

        add_module = lambda m: action_params.update(set(m.parameters()))

        add_module(self.to_action_tokens)

        if self.can_advantage_cond:
            add_module(self.to_action_advantage)

        for (
            (attn, state_ff, actions_ff, memories_ff, _),
            (attn_ada_rmsnorm, ff_ada_rmsnorm),
        ) in zip(self.layers, self.cond_layers):

            add_module(attn.to_actions_out)
            add_module(attn.to_actions_qkv)
            if attn.attn_value_gating:
                add_module(attn.to_actions_gate)
            add_module(actions_ff)

        add_module(self.actions_to_pred_flow)
        if exists(self.actions_to_pred_conc):
            add_module(self.actions_to_pred_conc)
        return action_params

    @property
    def state_token_scale(self):
        return self.token_scale if self.pi05 else (self.token_scale ** 2)

    @property
    def can_cfg(self):
        return self.reward_tokens_dropout_prob > 0. or self.can_advantage_cond

    @property
    def device(self):
        return next(self.parameters()).device

    def create_ema(
        self,
        beta = 0.99,
        **ema_kwargs
    ) -> EMA:

        ema_pi_zero = EMA(
            self,
            beta = beta,
            include_online_model = False,
            forward_method_names = (
                'sample_actions',
                'action_beta_dist',
            ),
            **ema_kwargs
        )

        return ema_pi_zero

    def create_actor(self, **kwargs) -> PiZero:
        assert not self.is_critic, 'base model must not be a critic'

        orig_args, orig_kwargs = self._init_args_kwargs
        orig_kwargs = dict(orig_kwargs)

        if isinstance(orig_kwargs.get('vit'), Module):
            orig_kwargs['vit'] = deepcopy(orig_kwargs['vit'])

        actor = PiZero(*orig_args, **orig_kwargs, **kwargs)

        # load all possible shared parameters except for output head to logits (for histogram loss)

        state_dict = self.state_dict()
        actor.load_state_dict(state_dict, strict = False)

        return actor.to(self.device)

    def create_critic(self, **kwargs) -> PiZero:
        assert not self.is_critic, 'base model must be policy optimizable as well as not a critic already'

        assert 'is_critic' not in kwargs
        kwargs.update(is_critic = True)
        kwargs.setdefault('has_value_expert', False)
        kwargs.setdefault('advantage_cond', False)
        kwargs.setdefault('predict_action_concentration', False)

        orig_args, orig_kwargs = self._init_args_kwargs
        orig_kwargs = {**orig_kwargs, **kwargs}

        if isinstance(orig_kwargs.get('vit'), Module):
            orig_kwargs['vit'] = deepcopy(orig_kwargs['vit'])

        critic = PiZero(*orig_args, **orig_kwargs)

        # load all possible shared parameters except for output head to logits (for histogram loss)

        state_dict = self.state_dict()
        critic.load_state_dict(state_dict, strict = False)

        return critic.to(self.device)

    def sample_actions(
        self,
        images,
        token_ids,
        joint_states,
        trajectory_length: int,
        latents: Tensor | None = None,               # float[d] | float[b d]
        reward_tokens: Tensor | None = None,         # float[b d]
        advantage_quantiles: Tensor | float | None = None, # float[b] | float in [0, 1]
        internal_state_tokens: Tensor | None = None, # float[b ns d]
        frozen_actions: Tensor | None = None,        # float[b nfa da]
        soft_mask_lens: tuple[int, int, int] | None = None, # overriding the softmax inpainter at init
        return_frozen_actions_with_sampled = False,
        return_original_noise = False,
        steps = 18,
        show_pbar = True,
        cond_scale = 0.,
        temperature = 1.,
        remove_parallel_component = True,
        keep_parallel_frac = 0.,
        cache_kv = True,
        return_states_for_replay = False,
        critic: Module | None = None,
        actions_last_step: Tensor | None = None, # float[b na da]
        noise: Tensor | None = None,             # float[b na da]
        qgf_scale = 0.,                          # test-time QGF (https://arxiv.org/abs/2606.11087)
        use_beta_readout = False,
        deterministic = False,
    ):
        assert not self.is_critic

        use_qgf = qgf_scale > 0.
        assert not use_qgf or self.has_value_expert, 'qgf requires `has_value_expert = True`'
        assert not (use_beta_readout and use_qgf), 'qgf is not supported with beta readout sampling'

        batch_size = size(token_ids, '[b] ...')

        was_training = self.training
        self.eval()

        if exists(critic) and not exists(actions_last_step):
            # default to zeros for first step or if not passed
            actions_last_step = torch.zeros((batch_size, trajectory_length, self.dim_action_input), device = self.device)

        # validate frozen actions for real-time action chunking, if any

        inpaint_actions = exists(frozen_actions)
        use_rtc_guidance = False

        if inpaint_actions:
            soft_mask_inpainter = self.soft_mask_inpainter

            frozen_action_input_len = size(frozen_actions, 'b [nfa] ...')

            if not exists(soft_mask_inpainter):
                soft_mask_lens = default(soft_mask_lens, (frozen_action_input_len, 0, trajectory_length - frozen_action_input_len))
                soft_mask_inpainter = SoftMaskInpainter(*soft_mask_lens)

            assert soft_mask_inpainter.trajectory_length == trajectory_length
            frozen_actions_for_inpaint = soft_mask_inpainter.pad_frozen(frozen_actions)

            use_rtc_guidance = exists(self.rtc_guidance) and not self.train_time_rtc

        if use_beta_readout:
            assert not return_original_noise, 'return_original_noise is not supported with beta readout sampling'

            cond_kwargs = dict(
                latents = latents,
                reward_tokens = reward_tokens,
                advantage_quantiles = advantage_quantiles,
                internal_state_tokens = internal_state_tokens
            )

            greedy = deterministic or temperature == 0.

            with torch.no_grad():
                dist = self.action_beta_dist(
                    images, token_ids, joint_states, trajectory_length,
                    temperature = 1. if greedy else temperature,
                    **cond_kwargs
                )
                sampled_actions = dist.mean if greedy else dist.sample()

            if inpaint_actions:
                sampled_actions = soft_mask_inpainter(frozen_actions_for_inpaint, sampled_actions)
                if not return_frozen_actions_with_sampled:
                    sampled_actions = sampled_actions[:, frozen_action_input_len:]

            self.train(was_training)

            if not exists(critic):
                return sampled_actions

            values, _ = critic(
                images, token_ids, joint_states, actions_last_step,
                times = torch.ones((batch_size,), device = self.device),
                **cond_kwargs
            )
            return sampled_actions, values

        pbar = tqdm.tqdm(desc = 'sampling action trajectory', disable = not show_pbar, total = steps)

        # ode step function

        cached_state_kv = None
        null_cached_state_kv = None
        qgf_prefix = None
        input_args = None
        input_kwargs = None

        def ode_fn(timestep, denoised_actions):
            nonlocal cached_state_kv
            nonlocal null_cached_state_kv
            nonlocal qgf_prefix
            nonlocal input_args
            nonlocal input_kwargs

            # take care of inpainting if needed

            if inpaint_actions:

                if self.train_time_rtc:
                    frozen_mask = repeat(arange(trajectory_length, device = self.device) < frozen_action_input_len, 'na -> b na', b = batch_size)

                    # set the frozen prefix actions and times to the given values for the entire trajectory

                    timestep = torch.where(frozen_mask, 1., timestep)
                    denoised_actions = einx.where('b na, b na d, b na d', frozen_mask, frozen_actions_for_inpaint, denoised_actions)
                else:
                    denoised_actions = soft_mask_inpainter(frozen_actions_for_inpaint, denoised_actions)

                    if use_rtc_guidance:
                        # the denoised actions must have grad enabled to calculate the vjp

                        denoised_actions = denoised_actions.detach().requires_grad_()

            input_args = (
                images,
                token_ids,
                joint_states,
                denoised_actions
            )


            input_kwargs = dict(
                times = timestep,
                latents = latents,
                reward_tokens = reward_tokens,
                advantage_quantiles = advantage_quantiles,
                internal_state_tokens = internal_state_tokens,
                cached_state_keys_values = (cached_state_kv, null_cached_state_kv),
                cond_scale = cond_scale,
                remove_parallel_component = remove_parallel_component,
                keep_parallel_frac = keep_parallel_frac
            )

            flow, (new_cached_state_kv, new_null_cached_state_kv) = self.forward_with_reward_cfg(*input_args, **input_kwargs)

            # in the follow up improved real time chunking guidance paper, they propose modifying the flow using a technique from some previous inpainting research
            # it involves calculating the jacobian of the error between the frozen action and predicted action (of the frozen section), iiuc

            if use_rtc_guidance:
                assert self.model_predict_output == 'flow' # handle this eventually

                padded_timestep = pad_right_ndim(timestep, flow.ndim - 1)
                pred_actions = denoised_actions + flow * (1. - padded_timestep)

                flow = flow + self.rtc_guidance(denoised_actions, pred_actions, frozen_actions_for_inpaint, timestep, soft_mask_inpainter.soft_mask)

            # test-time QGF

            if use_qgf:
                if not exists(qgf_prefix):
                    prefix_kv = tree_map_detach(tree_map_tensor(new_cached_state_kv, lambda t: t[..., :-1, :]))
                    prefix_len = size(prefix_kv[0][0], 'b h [n] d')
                    prefix_mask = self._build_state_mask(token_ids.to(self.device), prefix_len, reward_tokens, include_advantage = False)
                    qgf_prefix = (prefix_kv, prefix_mask, joint_states.to(self.device))

                prefix_kv, prefix_mask, joint_states_device = qgf_prefix

                with torch.enable_grad():
                    padded_timestep = pad_right_ndim_to(timestep, flow.ndim)
                    clean_actions = (denoised_actions + (1. - padded_timestep) * flow).detach().requires_grad_(True)

                    value_out, *_ = self._forward_value_expert(
                        joint_states_device,
                        prefix_mask,
                        cached_prefix_kv = prefix_kv,
                        actions = clean_actions,
                        compute_v = False,
                        compute_q = True
                    )

                    flow = flow + qgf_scale * torch_grad(value_out.q.sum(), clean_actions)[0]

            if cache_kv:
                cached_state_kv, null_cached_state_kv = tree_map_detach((new_cached_state_kv, new_null_cached_state_kv))

            pbar.update(1)

            return flow.detach()

        # rtc guidance needs autograd for the vjp, even if caller wrapped sampling in no_grad

        ode_fn = (torch.enable_grad() if use_rtc_guidance else torch.no_grad())(ode_fn)

        # start with random gaussian noise - y0

        noise_shape = (batch_size, trajectory_length, self.dim_action_input)
        noise = noise.to(self.device) if exists(noise) else torch.randn(noise_shape, device = self.device)
        assert noise.shape == noise_shape

        # time steps

        times = torch.linspace(0., 1., steps, device = self.device)

        # ode

        with frozen(self) if use_qgf else nullcontext():
            trajectory = self.odeint_fn(ode_fn, noise, times)

        sampled_actions = trajectory[-1]

        # final inpaint if needed

        if inpaint_actions:
            sampled_actions = soft_mask_inpainter(frozen_actions_for_inpaint, sampled_actions)

            if not return_frozen_actions_with_sampled:
                sampled_actions = sampled_actions[:, frozen_action_input_len:]

        self.train(was_training)

        pbar.close()

        if return_original_noise:
            out = (sampled_actions, noise) # for diffusion steering paper from Wagenmaker et al.
        else:
            out = sampled_actions

        if not exists(critic):
            return out

        # return critic value predictions if passed in

        del input_kwargs['cached_state_keys_values']
        input_kwargs['times'].zero_().add_(1.)

        # the critic expects the state and the actions from the last step
        # which was passed into sample_actions and captured in the closure

        critic_input_args = (images, token_ids, joint_states, actions_last_step)

        values, _ = critic(*critic_input_args, **input_kwargs)

        return out, values

    def forward_with_reward_cfg(
        self,
        *args,
        reward_tokens: Tensor | None = None, # float[b d]
        cached_state_keys_values = (None, None),
        cond_scale = 0.,
        remove_parallel_component = False,
        keep_parallel_frac = 0.,
        **kwargs
    ):

        with_reward_cache, without_reward_cache = cached_state_keys_values

        forward_kwargs = dict(
            return_state_keys_values = True,
            return_actions_flow = True,
        )

        action_flow_with_reward, with_reward_cache_kv = self.forward(
            *args,
            reward_tokens = reward_tokens,
            cached_state_keys_values = with_reward_cache,
            **forward_kwargs,
            **kwargs
        )

        advantage_quantiles = kwargs.get('advantage_quantiles', None)
        has_quantile_cond = self.can_advantage_cond and exists(advantage_quantiles) and cast_tensor(advantage_quantiles).gt(0.).any().item()

        if (not exists(reward_tokens) and not has_quantile_cond) or cond_scale == 0.:
            return action_flow_with_reward, (with_reward_cache_kv, None)

        assert self.can_cfg, 'you need to train with reward token dropout or advantage conditioning'

        uncond_kwargs = kwargs.copy()
        uncond_kwargs.pop('task_id', None)

        if self.can_advantage_cond:
            uncond_kwargs['advantage_quantiles'] = 0.

        action_flow_without_reward, without_reward_cache_kv = self.forward(
            *args,
            cached_state_keys_values = without_reward_cache,
            **forward_kwargs,
            **uncond_kwargs
        )

        update = action_flow_with_reward - action_flow_without_reward

        if remove_parallel_component:
            # from https://arxiv.org/abs/2410.02416

            update_parallel, update_orthog = project(update, action_flow_with_reward)
            update = update_orthog + update_parallel * keep_parallel_frac

        flow_with_reward_cfg = action_flow_with_reward + cond_scale * update

        return flow_with_reward_cfg, (with_reward_cache_kv, without_reward_cache_kv)

    @move_input_tensors_to_device
    def forward_only_vision_language(
        self,
        images: Tensor,         # float[b nv d] | float[b c h w] | float[b c f h w] - vision
        token_ids: Tensor,      # int[b nt] - language
        visual_tokens: Tensor | None = None # float[b nv d]
    ) -> Tensor: # float[b n d]

        device = token_ids.device

        language_tokens = self.token_emb(token_ids)
        visual_tokens = self._encode_visual_tokens(images, visual_tokens)
        language_tokens = language_tokens * self.state_token_scale

        # concat visual rep with language

        state_tokens, _ = pack([
            visual_tokens,
            language_tokens,
        ], 'b * d')

        # rotary embeddings

        seq_len = size(state_tokens, '... [n] d')
        seq = torch.arange(seq_len, device = device)
        rotary_emb = self.rotary_emb(seq)

        num_visual_tokens = size(visual_tokens, '... [nv] d')

        for attn, ff, _, _, _ in self.layers:

            state_attn_out = attn.forward_only_vision_language(
                state_tokens,
                num_visual_tokens = num_visual_tokens,
                is_prefix = self.bidirectional_language_prefix,
                rotary_emb = rotary_emb
            )

            state_tokens = state_tokens + state_attn_out

            state_tokens = ff(state_tokens) + state_tokens

        state_tokens = self.final_norm(state_tokens)

        return self.state_to_logits(state_tokens)

    def evolve(
        self,
        return_evo_strat = False,
        **kwargs,
    ):

        evo_strat = EvoStrategy(
            self,
            **{'params_to_optimize': self.action_params_for_evolution(), **kwargs}
        )

        if return_evo_strat:
            return evo_strat

        evo_strat()

    def _fpo_actor_inputs(
        self,
        images,
        commands,
        joint_state,
        actions,
        num_monte_carlo = 2,
        antithetic_noise = True,
        times: Tensor | None = None,
        noise: Tensor | None = None,
        **kwargs
    ):
        batch_size, *action_shape = actions.shape

        if exists(times):
            _, num_monte_carlo = times.shape
        elif exists(noise):
            _, num_monte_carlo, _, _ = noise.shape

        if not exists(times):
            max_time = (1. - self.max_timesteps ** -1) if self.model_predict_output == 'clean' else 1.
            times = sample_antithetic_times(actions, num_monte_carlo, max_time = max_time, antithetic = antithetic_noise)

        if not exists(noise):
            noise = sample_antithetic_noise(actions, num_monte_carlo, antithetic = antithetic_noise)

        assert times.shape == (batch_size, num_monte_carlo)
        assert noise.shape == (batch_size, num_monte_carlo, *action_shape)

        repeated_actions = repeat(actions, 'b ... -> (b n_mc) ...', n_mc = num_monte_carlo)
        flat_times = rearrange(times, 'b n_mc -> (b n_mc)')
        flat_noise = rearrange(noise, 'b n_mc na da -> (b n_mc) na da')

        noised_actions = flat_noise.lerp(repeated_actions, rearrange(flat_times, 'b -> b 1 1'))
        target_flow = repeated_actions - flat_noise

        actor_inputs = tree_map_tensor(
            dict(images = images, token_ids = commands, joint_state = joint_state, **kwargs),
            lambda t: repeat(t, 'b ... -> (b n_mc) ...', n_mc = num_monte_carlo)
        )

        actor_inputs.update(actions = noised_actions, times = flat_times, return_actions_flow = True)

        return actor_inputs, times, noise, target_flow

    @torch.no_grad()
    @move_input_tensors_to_device
    def compute_old_flow(
        self,
        images,
        commands,
        joint_state,
        actions,
        num_monte_carlo = 2,
        antithetic_noise = True,
        times: Tensor | None = None,
        noise: Tensor | None = None,
        **kwargs
    ):
        assert not self.is_critic
        assert 'return_actions_flow' not in kwargs

        # refpo algorithm 1 - freeze (times, noise) and precompute old velocities once before epochs
        # Wang et al. https://arxiv.org/abs/2606.21086

        actor_inputs, times, noise, _ = self._fpo_actor_inputs(
            images, commands, joint_state, actions,
            num_monte_carlo = num_monte_carlo,
            antithetic_noise = antithetic_noise,
            times = times,
            noise = noise,
            **kwargs
        )

        was_training = self.training
        self.eval()
        try:
            old_pred_flow = self.forward(**actor_inputs)
        finally:
            self.train(was_training)

        _, num_monte_carlo = times.shape
        old_pred_flow = rearrange(old_pred_flow, '(b n_mc) na da -> b n_mc na da', n_mc = num_monte_carlo)

        return times, noise, old_pred_flow

    def _policy_surrogate(self, ratio, advantages, clip_eps = 0.2, dual_clip_threshold = 3.):
        def calc_spo():
            return ratio * advantages - advantages.abs() * (ratio - 1.).square() / (2 * clip_eps)

        def calc_ppo():
            surr = torch.min(ratio * advantages, ratio.clamp(1. - clip_eps, 1. + clip_eps) * advantages)

            if exists(dual_clip_threshold):
                surr = torch.where(advantages < 0., torch.max(surr, dual_clip_threshold * advantages), surr)

            return surr

        if self.use_asymmetric_spo:
            return torch.where(advantages >= 0., calc_ppo(), calc_spo())

        return calc_spo() if self.use_spo else calc_ppo()

    def _build_action_beta(self, pred_mean: Tensor, raw_conc: Tensor, temperature = 1.) -> TransformedBeta:
        assert temperature > 0.
        beta = self.action_beta

        unit_mean = beta.clamp_unit_mean(beta.affine(pred_mean).inv(pred_mean))
        conc = beta.concentration(raw_conc, indexed = True)

        if exists(self.max_action_conc):
            conc = directed_clamp(conc, hi = self.max_action_conc)

        return beta.from_transformed((unit_mean, conc / temperature), apply_unimodal = True)

    @move_input_tensors_to_device
    def action_beta_dist(
        self,
        images,
        token_ids,
        joint_state,
        trajectory_length: int,
        *,
        temperature = 1.,
        detach_features = False,
        return_cached_kv = False,
        **kwargs
    ):
        assert self.predict_action_concentration, '`predict_action_concentration` must be set to True on `PiZero`'

        batch_size = size(token_ids, '[b] ...')
        given_kv = kwargs.get('cached_state_keys_values')
        want_kv = return_cached_kv and not self.has_recurrent_memories and not exists(given_kv)

        with torch.no_grad() if detach_features else nullcontext():
            out = self.forward(
                images = images,
                token_ids = token_ids,
                joint_state = joint_state,
                actions = joint_state.new_zeros((batch_size, trajectory_length, self.dim_action_input)),
                times = joint_state.new_zeros((batch_size,)),
                return_actions_flow = True,
                return_action_embeds = True,
                return_state_keys_values = want_kv,
                **kwargs
            )

        pred_mean, action_embeds, cached_kv = out if want_kv else (*out, given_kv)
        dist = self._build_action_beta(pred_mean, self.actions_to_pred_conc(action_embeds), temperature = temperature)

        return (dist, cached_kv) if return_cached_kv else dist

    @move_input_tensors_to_device
    def forward_for_beta_policy_loss(
        self,
        images,
        commands,
        joint_state,
        actions,
        old_actor: PiZero | None = None,
        advantages: Tensor | None = None,       # float[b] | float[b na]
        clip_eps = 0.2,
        norm_eps = 1e-5,
        loss_clamp_value = 4.,
        dual_clip_threshold: float | None = 3.,
        old_unit_mean: Tensor | None = None,    # float[b na da]
        old_conc: Tensor | None = None,         # float[b na da]
        kl_threshold: float | None = 0.05,
        entropy_coef = 1e-3,
        awr_flow_weight = 0.1,
        **kwargs,
    ):
        assert self.predict_action_concentration, '`predict_action_concentration` must be set to True on `PiZero`'
        assert exists(advantages) and (exists(old_actor) or (exists(old_unit_mean) and exists(old_conc)))

        batch_size, trajectory_length, _ = actions.shape
        beta = self.action_beta

        # old policy distribution

        if exists(old_unit_mean) and exists(old_conc):
            old_dist = beta.from_transformed((old_unit_mean.detach(), old_conc.detach()), apply_unimodal = False)
        else:
            with torch.no_grad():
                old_actor.eval()
                old_dist = old_actor.action_beta_dist(images, commands, joint_state, trajectory_length, **kwargs)

        # current policy distribution at t = 0

        use_awr_sync = awr_flow_weight > 0.

        out = self.action_beta_dist(
            images, commands, joint_state, trajectory_length,
            return_cached_kv = use_awr_sync,
            **kwargs
        )
        dist, cached_kv = out if use_awr_sync else (out, None)

        # ppo / spo surrogate on exact beta log ratios

        raw_log_ratio = beta.log_prob(dist, actions) - beta.log_prob(old_dist, actions).detach()
        ratio = directed_clamp(raw_log_ratio, -loss_clamp_value, loss_clamp_value).exp()

        advantages = F.layer_norm(advantages, advantages.shape, eps = norm_eps)
        if advantages.ndim == 1:
            advantages = rearrange(advantages, 'b -> b 1')

        policy_loss = self._policy_surrogate(ratio, advantages, clip_eps = clip_eps, dual_clip_threshold = dual_clip_threshold)

        # asymmetric kl trust-region mask

        if exists(kl_threshold):
            with torch.no_grad():
                kl = beta.kl(old_dist, dist, sum_action_dim = False).mean(dim = -1)
                mask_out = ((advantages * raw_log_ratio) > 0.) & (kl > kl_threshold)

            policy_loss = policy_loss.masked_fill(mask_out, 0.)

        loss = -policy_loss
        if entropy_coef > 0.:
            loss = loss - entropy_coef * beta.entropy(dist)

        total_loss = loss.mean()

        # optional advantage-weighted flow sync reusing cached vlm kv

        if use_awr_sync:
            times = self.sample_times_fn((batch_size,), device = actions.device).to(actions.dtype)
            if self.model_predict_output == 'clean':
                times = times * (1. - self.max_timesteps ** -1)

            noise = torch.randn_like(actions)
            pred_flow = self.forward(
                images = None if exists(cached_kv) else images,
                token_ids = commands,
                joint_state = joint_state,
                actions = noise.lerp(actions, rearrange(times, 'b -> b 1 1')),
                times = times,
                cached_state_keys_values = cached_kv,
                return_actions_flow = True,
                **kwargs
            )

            flow_loss = reduce(self.loss_fn(pred_flow, actions - noise), 'b na da -> b na', 'mean')
            awr_weights = clamp(advantages, -2., 2.).exp().detach().expand_as(flow_loss)
            total_loss = total_loss + awr_flow_weight * (flow_loss * awr_weights).sum() / awr_weights.sum().clamp(min = 1e-8)

        return total_loss

    @move_input_tensors_to_device
    def forward_for_policy_loss(
        self,
        images,
        commands,
        joint_state,
        actions,
        old_actor: PiZero | None = None,
        advantages: Tensor | None = None,       # float[b] | float[b na]
        clip_eps = 0.2,
        norm_eps = 1e-5,
        num_monte_carlo = 2,
        loss_clamp_value = 4.,
        fpo_loss_fn = F.huber_loss,
        times: Tensor | None = None,            # float[b n_mc]
        noise: Tensor | None = None,            # float[b n_mc na da]
        old_pred_flow: Tensor | None = None,    # float[b n_mc na da]
        antithetic_noise = True,
        vel_kl_threshold: float | None = 0.08,  # flow-dppo - Ping et al. https://arxiv.org/abs/2606.11025
        reflow_weight: float = 0.04,            # refpo - Wang et al. https://arxiv.org/abs/2606.21086
        dual_clip_threshold: float | None = 3., # dual-clip ppo - Ye et al. https://arxiv.org/abs/1912.09729
        xm_temperature: float | None = None,    # explorative modeling - Gladstone et al. https://arxiv.org/abs/2607.27372
        use_beta_readout = False,
        **kwargs,
    ):
        if use_beta_readout:
            return self.forward_for_beta_policy_loss(
                images, commands, joint_state, actions,
                old_actor = old_actor, advantages = advantages,
                clip_eps = clip_eps, norm_eps = norm_eps,
                loss_clamp_value = loss_clamp_value,
                dual_clip_threshold = dual_clip_threshold,
                **kwargs
            )

        assert not self.is_critic
        assert 'return_actions_flow' not in kwargs
        assert exists(advantages) and (exists(old_actor) or exists(old_pred_flow))
        assert not exists(old_pred_flow) or (exists(times) and exists(noise))

        # flow matching policy optimization - McAllister et al. https://arxiv.org/abs/2507.21053

        actor_inputs, times, _, target_flow = self._fpo_actor_inputs(
            images, commands, joint_state, actions,
            num_monte_carlo = num_monte_carlo,
            antithetic_noise = antithetic_noise,
            times = times,
            noise = noise,
            **kwargs
        )

        _, num_monte_carlo = times.shape

        pred_flow = self.forward(**actor_inputs)

        if exists(old_pred_flow):
            old_pred_flow = rearrange(old_pred_flow, 'b n_mc na da -> (b n_mc) na da').detach()
            assert old_pred_flow.shape == pred_flow.shape
        else:
            with torch.no_grad():
                old_actor.eval()
                old_pred_flow = old_actor(**actor_inputs)

        # per-sample flow loss summed across action dim - fpo++ (Yi et al. https://arxiv.org/abs/2602.02481)

        flow_loss = fpo_loss_fn(pred_flow, target_flow, reduction = 'none').sum(dim = -1)
        old_flow_loss = fpo_loss_fn(old_pred_flow, target_flow, reduction = 'none').sum(dim = -1)

        # flow loss stands in for nll, so log ratio is old - new

        raw_loss_diff = old_flow_loss.detach() - flow_loss
        loss_diff = straight_through(raw_loss_diff, raw_loss_diff.clamp(-loss_clamp_value, loss_clamp_value))

        # ppo, spo, or both (asymmetric spo)

        ratio = loss_diff.exp()

        advantages = F.layer_norm(advantages, advantages.shape, eps = norm_eps)
        advantages = repeat(advantages, 'b ... -> (b n_mc) ...', n_mc = num_monte_carlo)

        if advantages.ndim == 1:
            advantages = rearrange(advantages, 'b -> b 1')

        policy_loss = self._policy_surrogate(ratio, advantages, clip_eps = clip_eps, dual_clip_threshold = dual_clip_threshold)

        # flow-dppo - asymmetric velocity kl divergence mask - Ping et al. https://arxiv.org/abs/2606.11025

        if exists(vel_kl_threshold):
            with torch.no_grad():
                vel_kl = 0.5 * (pred_flow - old_pred_flow).square().mean(dim = -1)
                moving_away = (advantages * raw_loss_diff) > 0.
                mask_out = moving_away & (vel_kl > vel_kl_threshold)

            policy_loss = policy_loss.masked_fill(mask_out, 0.)

        loss = -policy_loss

        # refpo - unweighted reflow regularization reusing the same forward pass - Wang et al. https://arxiv.org/abs/2606.21086

        if reflow_weight > 0.:
            loss = loss + reflow_weight * flow_loss

        # explorative modeling (xm) across mc noise candidates - Gladstone et al. https://arxiv.org/abs/2607.27372

        if not exists(xm_temperature) or num_monte_carlo <= 1:
            return loss.mean()

        assert xm_temperature >= 0.

        candidate_nll = reduce(flow_loss.detach(), '(b n_mc) na -> b n_mc', 'mean', n_mc = num_monte_carlo)
        candidate_loss = reduce(loss, '(b n_mc) na -> b n_mc', 'mean', n_mc = num_monte_carlo)

        if xm_temperature > 0.:
            weights = F.softmin(candidate_nll / xm_temperature, dim = -1)
            return (weights * candidate_loss).sum(dim = -1).mean()

        best_indices = candidate_nll.argmin(dim = -1, keepdim = True)
        return candidate_loss.gather(-1, best_indices).mean()

    @property
    def critic_loss_fn(self):
        layer = self.to_critic_value
        return layer.hl_gauss_loss if isinstance(layer, HLGaussLayer) else layer.loss_fn

    @move_input_tensors_to_device
    def forward_for_critic_loss(
        self,
        *args,
        old_values: Tensor, # float[b]
        advantages: Tensor, # float[b]
        value_clip = True,
        clip_eps = 0.4,
    ):
        assert self.is_critic

        eps = clip_eps
        loss_fn = self.critic_loss_fn

        forward_kwargs = dict(
            times = torch.ones_like(old_values)
        )

        critic_value, critic_logits = self.forward(*args, **forward_kwargs)

        # derive returns

        advantages = rearrange(advantages, '... -> (...)')
        old_values = rearrange(old_values, '... -> (...)')

        returns = old_values + advantages

        loss = loss_fn(critic_logits, returns, reduction = 'none')

        if not value_clip:
            return loss.mean()

        # maybe value clipping

        clipped_value = old_values + (critic_value - old_values).clamp(-eps, eps)

        clipped_loss = loss_fn(clipped_value, returns, reduction = 'none')

        return torch.max(clipped_loss, loss).mean()

    def _encode_visual_tokens(
        self,
        images: Tensor | None,
        visual_tokens: Tensor | None = None
    ) -> Tensor:
        if exists(visual_tokens):
            if is_shape(visual_tokens, 'b f n d'):
                visual_tokens = rearrange(visual_tokens, 'b f n d -> b (f n) d')
        elif exists(self.vit):
            assert images.ndim in {4, 5}
            if images.dtype == torch.uint8:
                images = images.float().div_(127.5).sub_(1.)
            is_multiple_images = is_shape(images, 'b c f h w')

            if is_multiple_images:
                images = rearrange(images, 'b c f h w -> b f c h w')
                images, inverse_pack_image_frames = pack_with_inverse([images], '* c h w')

            with torch.no_grad():
                self.vit.eval()
                visual_tokens = self.vit(images)

            if is_multiple_images:
                visual_tokens, = inverse_pack_image_frames(visual_tokens, '* n d')
                visual_tokens = rearrange(visual_tokens, 'b f n d -> b (f n) d')
        else:
            assert images.ndim in {3, 4}, 'images must be already encoded as (batch, seq, feature dimension) or (batch, frames, seq, feature dimension)'
            visual_tokens = rearrange(images, 'b f n d -> b (f n) d') if is_shape(images, 'b f n d') else images

        return self.maybe_to_image_tokens(visual_tokens)

    def encode_state_prefix(
        self,
        images: Tensor | None,
        token_ids: Tensor,
        *,
        visual_tokens: Tensor | None = None,
        reward_tokens: Tensor | None = None,
        task_id: Tensor | int | None = None,
        external_states: tuple[Tensor, ...] | None = None
    ):
        batch_size, command_length = shape(token_ids, 'b nt')
        device = token_ids.device

        language_tokens = self.token_emb(token_ids.clamp(min = 0))
        visual_tokens = self._encode_visual_tokens(images, visual_tokens)

        empty = visual_tokens.new_empty((batch_size, 0, self.dim))

        # reward, task, external states

        if not exists(reward_tokens) or (self.training and sample(self.reward_tokens_dropout_prob)):
            reward_tokens = repeat(self.null_reward_token, 'd -> b 1 d', b = batch_size) if self.reward_tokens_dropout_prob > 0. else empty

        if self.has_task_cond:
            if isinstance(task_id, int) and task_id < 0:
                task_id = None
            if exists(task_id):
                if isinstance(task_id, int):
                    task_id = full((batch_size,), task_id, device = device)
                valid_task = (task_id >= 0) & (task_id < self.task_emb.num_embeddings)
                safe_task_id = task_id.clamp(0, self.task_emb.num_embeddings - 1)
                task_token = self.task_emb(safe_task_id)
                if not valid_task.all():
                    null_tok = repeat(self.null_task_token, 'd -> b d', b = batch_size)
                    task_token = torch.where(valid_task.unsqueeze(-1), task_token, null_tok)
                if task_token.ndim == 2:
                    task_token = rearrange(task_token, 'b d -> b 1 d')
            else:
                task_token = repeat(self.null_task_token, 'd -> b 1 d', b = batch_size)
        else:
            task_token = empty

        if exists(external_states):
            external_state_tokens = [encode(s) for encode, s in zip(self.external_state_encoders, external_states)]
            external_state_tokens, _ = pack(external_state_tokens, 'b * d')
        else:
            external_state_tokens = empty

        scale = self.state_token_scale

        prefix_tokens, inverse_pack = pack_with_inverse([
            external_state_tokens * scale,
            visual_tokens,
            language_tokens * scale,
            reward_tokens * scale,
            task_token * scale
        ], 'b * d')

        external_len = size(external_state_tokens, 'b [n] d')
        visual_len = size(visual_tokens, 'b [n] d')
        prefix_len = size(prefix_tokens, 'b [n] d')

        pre_lang_len = external_len + visual_len
        post_lang_len = prefix_len - pre_lang_len - command_length
        prefix_mask = pad_at_dim(token_ids != self.lm_pad_id, (pre_lang_len, post_lang_len), value = True)
        bidirectional_len = pre_lang_len + (command_length if self.bidirectional_language_prefix else 0)

        return prefix_tokens, inverse_pack, prefix_mask, bidirectional_len

    def _build_state_mask(
        self,
        token_ids: Tensor,
        state_len: int,
        reward_tokens: Tensor | None = None,
        include_advantage: bool = True
    ) -> Tensor:
        command_length = size(token_ids, 'b [nt]')
        reward_len = size(reward_tokens, 'b [n] d') if is_shape(reward_tokens, 'b n d') else int(exists(reward_tokens) or self.reward_tokens_dropout_prob > 0.)
        post_lang_len = reward_len + int(self.has_task_cond) + int(include_advantage and self.can_advantage_cond)
        pre_lang_len = max(state_len - command_length - post_lang_len, 0)
        return pad_at_dim(token_ids != self.lm_pad_id, (pre_lang_len, state_len - command_length - pre_lang_len), value = True)

    def _language_loss(self, tokens, labels, return_unreduced_loss = False):
        language_logits = self.state_to_logits(tokens)
        loss = F.cross_entropy(
            rearrange(language_logits[:, :-1], 'b n l -> b l n'),
            labels.long(),
            ignore_index = self.lm_pad_id,
            reduction = 'none'
        )
        return masked_mean(loss, labels != self.lm_pad_id, dim = slice(1, None) if return_unreduced_loss else None)

    def value_loss_fn(
        self,
        value_out: ValueReturn,
        *,
        rewards: Tensor | None = None,          # float[b]
        next_value_probs: Tensor | None = None, # float[b bins]
        dones: Tensor | None = None,            # bool[b]
        gamma: float = 0.99,
        returns: Tensor | None = None,          # float[b]
        return_value_loss: bool = True,
        return_q_loss: bool = True,
        reduction: str = 'mean'
    ) -> tuple[Tensor | None, Tensor | None]:
        assert exists(rewards) ^ exists(returns), 'pass either rewards (TD) or returns (MC), not both'

        target_probs = self.to_v.project_distribution(
            rewards if exists(rewards) else returns,
            next_probs = next_value_probs if exists(rewards) else None,
            dones = dones if exists(rewards) else None,
            gamma = gamma
        )

        v_loss = self.to_v.loss_fn(value_out.v_logits, target_probs, reduction = reduction) if return_value_loss and exists(value_out.v_logits) else None
        q_loss = self.to_q.loss_fn(value_out.q_logits, target_probs, reduction = reduction) if return_q_loss and exists(value_out.q_logits) else None

        return v_loss, q_loss

    def _vlm_selectors(self):
        return [
            *(m for m in (self.vit, self.maybe_to_image_tokens) if exists(m) and exists(next(m.parameters(), None))),
            self.token_emb, self.final_norm, self.state_to_logits,
            *(m for attn, state_ff, *_ in self.layers for m in (attn.rmsnorm, attn.to_qkv, attn.to_out, state_ff))
        ]

    def _value_expert_selectors(self):
        return [
            self.v_token, self.q_token,
            self.to_value_joint_state, self.to_value_actions,
            self.final_value_norm, self.to_v, self.to_q,
            *(m for attn, _, _, _, value_ff in self.layers for m in (attn.value_rmsnorm, attn.to_value_qkv, attn.to_value_out, value_ff))
        ]

    def _forward_value_expert(
        self,
        joint_state: Tensor,
        prefix_mask: Tensor,
        *,
        prefix_tokens: Tensor | None = None,
        prefix_bidirectional_len: int = 0,
        cached_prefix_kv: list[tuple[Tensor, Tensor]] | None = None,
        actions: Tensor | None = None,
        compute_v = True,
        compute_q = True,
        knowledge_insulate: bool = False
    ):
        assert exists(prefix_tokens) ^ exists(cached_prefix_kv)

        batch_size = size(joint_state, '[b] djs')
        prefix_len = size(prefix_mask, 'b [n]')
        device = joint_state.device
        with_q = exists(actions) and compute_q
        assert compute_v or with_q, 'must compute at least one of v or q'

        joint_token = rearrange(self.to_value_joint_state(joint_state), 'b d -> b 1 d')
        empty = joint_token.new_empty((batch_size, 0, self.dim_value_expert))

        action_tokens = self.to_value_actions(actions) if with_q else empty
        v_token = repeat(self.v_token, 'd -> b 1 d', b = batch_size) if compute_v else empty
        q_token = repeat(self.q_token, 'd -> b 1 d', b = batch_size) if with_q else empty

        value_tokens, inverse_pack = pack_with_inverse([joint_token, action_tokens, v_token, q_token], 'b * d')
        action_len = size(action_tokens, 'b [n] d')
        value_len = size(value_tokens, 'b [n] d')
        assert not with_q or action_len > 0, 'q requires non-empty actions'

        mask = pad_right_at_dim(prefix_mask, value_len, value = True)

        # one-way segment ids (0: prefix, 1: joint, 2: action, 3: v, 4: q)

        counts = tensor((prefix_len, 1, action_len, int(compute_v), int(with_q)), dtype = torch.long, device = device)
        seg_ids = torch.repeat_interleave(arange(5, device = device), counts)

        # branch-invariant rotary positions

        prefix_valid = prefix_mask.float()
        prefix_seq = (prefix_valid.cumsum(dim = -1) - 1).clamp_min(0)
        prefix_end = prefix_valid.sum(dim = -1, keepdim = True)

        value_offsets = cat((
            arange(action_len + 1, device = device, dtype = torch.float),
            torch.ones(int(compute_v), device = device),
            torch.full((int(with_q),), action_len + 1, device = device, dtype = torch.float)
        ))

        seq = cat((prefix_seq, prefix_end + value_offsets), dim = -1)
        rotary_emb = rearrange(self.rotary_emb(seq), 'b n d -> b 1 n d')

        state_tokens = prefix_tokens
        cached_kv_iter = iter(default(cached_prefix_kv, []))
        prefix_kv = []

        for attn, state_ff, _, _, value_ff in self.layers:
            (state_attn_out, value_attn_out), (state_keys, state_values, _, _) = attn(
                state_tokens,
                value_tokens = value_tokens,
                cached_state_keys_values = next(cached_kv_iter, None),
                multimodal_prefix_bidirectional_length = prefix_bidirectional_len,
                rotary_emb = rotary_emb,
                mask = mask,
                seg_ids = seg_ids,
                seg_rules = self.value_attn_rules,
                return_keys_values = True,
                knowledge_insulate = knowledge_insulate
            )

            if exists(state_tokens):
                prefix_kv.append((state_keys, state_values))
                state_tokens = state_tokens + state_attn_out
                state_tokens = state_tokens + state_ff(state_tokens)

            value_tokens = value_tokens + value_attn_out
            value_tokens = value_tokens + value_ff(value_tokens)

        value_tokens = self.final_value_norm(value_tokens)
        _, _, v_embed, q_embed = inverse_pack(value_tokens, 'b * d')

        v_value, v_logits = self.to_v(rearrange(v_embed, 'b 1 d -> b d'), return_value_and_logits = True) if compute_v else (None, None)
        q_value, q_logits = self.to_q(rearrange(q_embed, 'b 1 d -> b d'), return_value_and_logits = True) if with_q else (None, None)
        quantile = self.to_v.cdf(v_logits, q_value) if exists(v_logits) and exists(q_value) else None

        return ValueReturn(v_value, v_logits, q_value, q_logits, quantile), state_tokens, prefix_kv

    @move_input_tensors_to_device
    def forward_value_expert(
        self,
        images: Tensor | None,
        token_ids: Tensor,
        joint_state: Tensor,
        actions: Tensor | None = None,
        *,
        visual_tokens: Tensor | None = None,
        reward_tokens: Tensor | None = None,
        task_id: Tensor | int | None = None,
        external_states: tuple[Tensor, ...] | None = None,
        compute_v = True,
        compute_q = True,
        knowledge_insulate: bool = False
    ) -> ValueReturn:
        assert self.has_value_expert, '`has_value_expert` must be set to True on `PiZero`'

        prefix_tokens, _, prefix_mask, bidirectional_len = self.encode_state_prefix(
            images = images,
            token_ids = token_ids,
            visual_tokens = visual_tokens,
            reward_tokens = reward_tokens,
            task_id = task_id,
            external_states = external_states
        )

        value_out, *_ = self._forward_value_expert(
            joint_state,
            prefix_mask,
            prefix_tokens = prefix_tokens,
            prefix_bidirectional_len = bidirectional_len,
            actions = actions,
            compute_v = compute_v,
            compute_q = compute_q,
            knowledge_insulate = knowledge_insulate
        )

        return value_out

    def _forward_xm_extra_flow(
        self,
        token_ids,
        joint_state,
        orig_actions,
        times,
        extra_noise,
        cached_state_keys_values,
        *,
        action_prefix_mask = None,
        latents = None,
        internal_state_tokens = None,
        advantage_quantiles = None,
        discretized_action_length = 0,
        knowledge_insulate = False
    ):
        # explorative modeling (forward xm) - Gladstone et al. https://arxiv.org/abs/2607.27372
        # vlm runs once; action expert evaluates the remaining k - 1 noise candidates against cached vlm k/v

        _, num_extra, _, _ = extra_noise.shape

        def rep(t):
            return repeat(t, 'b ... -> (b k) ...', k = num_extra) if exists(t) else None

        extra_noise = rearrange(extra_noise, 'b k na da -> (b k) na da')
        extra_actions = rep(orig_actions)
        extra_times = rep(times)

        padded_times = pad_right_ndim(extra_times, extra_actions.ndim - extra_times.ndim)
        noised_actions = extra_noise.lerp(extra_actions, padded_times)

        if exists(action_prefix_mask):
            noised_actions = einx.where('b na, b na d, b na d', rep(action_prefix_mask), extra_actions, noised_actions)

        if discretized_action_length > 0:
            cached_state_keys_values = tree_map_tensor(cached_state_keys_values, lambda t: t[..., :-discretized_action_length, :])

        pred_flow = self.forward(
            images = None,
            token_ids = rep(token_ids),
            joint_state = rep(joint_state),
            actions = noised_actions,
            times = extra_times,
            latents = rep(latents),
            internal_state_tokens = rep(internal_state_tokens),
            advantage_quantiles = rep(advantage_quantiles),
            cached_state_keys_values = tree_map_tensor(cached_state_keys_values, rep),
            return_actions_flow = True,
            knowledge_insulate = knowledge_insulate
        )

        return pred_flow, extra_actions - extra_noise

    @move_input_tensors_to_device
    def forward(
        self,
        images: Tensor,                                          # float[b nv d] | float[b c h w] | float[b c f h w] - vision
        token_ids: Tensor,                                       # int[b nt] - language
        joint_state: Tensor,                                     # float[b djs] - joint state
        actions: Tensor | None = None,                           # float[b na da] - action
        times: Tensor | None = None,                             # float[b]
        noise: Tensor | None = None,                             # float[b na da] | float[b k na da]
        latents: Tensor | None = None,                           # float[d] | float[b d]
        reward_tokens: Tensor | None = None,                     # float[b d]
        internal_state_tokens: Tensor | None = None,             # float[b ns d]
        external_states: tuple[Tensor, ...] | None = None,       # tuple[float[b ...]]
        record_and_return_memory_tokens = False,
        past_recurrent_memory_tokens: Tensor | None = None,      # float[b {self._nm} d]
        task_id: Tensor | int | None = None,                      # int[b]
        task_status: Tensor | None = None,                       # int[b]
        advantage_quantiles: Tensor | float | None = None,       # float[b] | float in [0, 1]
        rewards: Tensor | None = None,                           # float[b]
        next_value_probs: Tensor | None = None,                  # float[b bins]
        dones: Tensor | None = None,                             # bool[b]
        gamma: float = 0.99,
        returns: Tensor | None = None,                           # float[b]
        return_actions_flow = False,
        return_action_embeds = False,
        return_state_keys_values = False,
        cached_state_keys_values: list[tuple[Tensor, Tensor]] | None = None,
        return_language_loss = True,
        return_action_flow_loss = True,
        return_action_conc_loss: bool | None = None,
        return_value_loss: bool | None = None,
        return_q_loss: bool | None = None,
        return_unreduced_loss = False,
        knowledge_insulate = False,
        visual_tokens: Tensor | None = None,                     # float[b nv d]
        xm_candidates: int | None = None,
        **kwargs
    ):
        inferencing = exists(cached_state_keys_values)
        assert not (inferencing and not return_actions_flow), 'must be generating action trajectory if receiving cached state key values'

        has_value_targets = exists(rewards) or exists(returns)
        is_training_flow = not return_actions_flow and not self.is_critic
        default_value_loss = self.has_value_expert and is_training_flow and not inferencing and has_value_targets

        return_value_loss = default(return_value_loss, default_value_loss)
        return_q_loss = default(return_q_loss, default_value_loss and exists(actions))
        train_value = return_value_loss or return_q_loss

        default_conc_loss = (
            self.predict_action_concentration and
            is_training_flow and
            not inferencing and
            exists(actions) and
            return_action_flow_loss and
            self.action_conc_loss_weight > 0.
        )
        train_action_conc = default(return_action_conc_loss, default_conc_loss)
        assert not train_action_conc or self.predict_action_concentration, '`predict_action_concentration` must be set to True to compute action concentration loss'

        if train_value:
            assert self.has_value_expert, '`has_value_expert` must be set to True to compute value or q loss'
            assert exists(rewards) ^ exists(returns), 'pass either `rewards` (TD) or `returns` (MC) to compute value or q loss'

        if not exists(actions) and not self.is_critic and not train_value:
            return self.sample_actions(
                images, token_ids, joint_state,
                noise = noise, latents = latents, reward_tokens = reward_tokens,
                advantage_quantiles = advantage_quantiles, internal_state_tokens = internal_state_tokens,
                **kwargs
            )

        assert exists(actions) or (return_value_loss and not return_q_loss and not return_action_flow_loss and not exists(task_status)), 'actions are required unless computing only value (and optional language) loss'

        batch, orig_actions, device = size(token_ids, '[b] ...'), actions, token_ids.device

        # encode state prefix and maybe run value expert

        need_on_the_fly_quantile = not exists(advantage_quantiles) and return_action_flow_loss
        run_value_expert = self.has_value_expert and not inferencing and is_training_flow and (train_value or need_on_the_fly_quantile)

        v_loss = q_loss = None
        prefix_out = prefix_kv = None

        if not inferencing:
            labels = token_ids[:, 1:]

            prefix_tokens, inverse_packed_prefix, prefix_mask, prefix_bidirectional_len = self.encode_state_prefix(
                images = images,
                token_ids = token_ids,
                visual_tokens = visual_tokens,
                reward_tokens = reward_tokens,
                task_id = task_id,
                external_states = external_states
            )

            empty_token = prefix_tokens.new_empty((batch, 0, self.dim))

            if run_value_expert:
                with nullcontext() if train_value else frozen(self, *self._value_expert_selectors()):
                    value_out, prefix_out, prefix_kv = self._forward_value_expert(
                        joint_state,
                        prefix_mask,
                        prefix_tokens = prefix_tokens,
                        prefix_bidirectional_len = prefix_bidirectional_len,
                        actions = orig_actions,
                        compute_v = return_value_loss or need_on_the_fly_quantile,
                        compute_q = return_q_loss or need_on_the_fly_quantile,
                        knowledge_insulate = knowledge_insulate and train_value
                    )

                if train_value:
                    v_loss, q_loss = self.value_loss_fn(
                        value_out,
                        rewards = rewards,
                        next_value_probs = next_value_probs,
                        dones = dones,
                        gamma = gamma,
                        returns = returns,
                        return_value_loss = return_value_loss,
                        return_q_loss = return_q_loss,
                        reduction = 'none' if return_unreduced_loss else 'mean'
                    )

                skip_action_pass = (
                    not return_action_flow_loss and
                    not train_action_conc and
                    not exists(task_status) and
                    not (exists(orig_actions) and self.predict_discretized_action_aux_loss) and
                    not record_and_return_memory_tokens and
                    not return_state_keys_values
                )

                if skip_action_pass:
                    zero = repeat(self.zero, '-> b', b = batch) if return_unreduced_loss else self.zero
                    v_loss = default(v_loss, zero)
                    q_loss = default(q_loss, zero)

                    language_loss = zero
                    if return_language_loss:
                        _, _, tokens, _, _ = inverse_packed_prefix(self.final_norm(prefix_out), 'b * d')
                        language_loss = self._language_loss(tokens, labels, return_unreduced_loss)

                    total_loss = language_loss * self.lm_loss_weight + (v_loss + q_loss) * self.value_loss_weight
                    return total_loss, (language_loss, zero, zero, v_loss, q_loss)

        # noising the action for flow matching

        if not exists(times):
            times = self.sample_times_fn((batch,), device = device)

            if self.model_predict_output == 'clean':
                times *= (1. - self.max_timesteps ** -1)

        if times.ndim == 0:
            times = repeat(times, '-> b', b = batch)

        # handle latent genes

        if exists(latents) and latents.ndim == 1:
            latents = repeat(latents, 'd -> b d', b = batch)

        # if not returning the actions predicted flow, assume training and noise the actions for loss

        action_prefix_mask = None
        xm_candidates = default(xm_candidates, self.xm_candidates)
        assert xm_candidates >= 1

        use_xm = xm_candidates > 1 and return_action_flow_loss and not return_actions_flow and not self.is_critic

        if not return_actions_flow and not self.is_critic:
            if use_xm:
                assert not self.has_recurrent_memories, 'xm_candidates > 1 is not supported with recurrent memory tokens'

                if exists(noise):
                    assert noise.shape == (batch, xm_candidates, *actions.shape[1:])
                    candidate_noises = noise
                else:
                    candidate_noises = sample_antithetic_noise(actions, xm_candidates, antithetic = self.xm_antithetic_noise)

                noise = candidate_noises[:, 0]
            else:
                noise = default(noise, torch.randn_like(actions))

            flow = actions - noise
            padded_times = rearrange(times, 'b -> b 1 1')

            actions = noise.lerp(actions, padded_times)

            # if doing training time rtc, train with a random fixed prefix and set times to 1.
            # actually not as simple as the paper makes it seem, as time conditioning is expanded a dimension

            if self.train_time_rtc:
                action_len = size(actions, '... [na] da')

                rand_prefix_len = torch.randint(0, self.train_time_rtc_max_delay, (batch,), device = device)
                action_prefix_mask = lens_to_mask(rand_prefix_len, action_len)

                actions = einx.where('b na, b na d, b na d', action_prefix_mask, orig_actions, actions)
                times = einx.where('b na, , b', action_prefix_mask, 1., times)

        # take care of model output maybe needing a transformation from x0 to flow

        def model_output_clean_to_flow(clean, eps = 1e-2):
            padded_times = pad_right_ndim(times, clean.ndim - times.ndim)

            return (clean - actions) / (1. - padded_times).clamp_min(eps)

        model_output_to_flow = identity if self.model_predict_output == 'flow' else model_output_clean_to_flow

        # actions

        time_cond = self.to_time_cond(times) if self.layer_time_cond else None
        action_tokens = self.to_action_tokens(actions)
        empty_token_action_dim = action_tokens.new_empty((batch, 0, self.dim_action))
        
        if self.time_infused_action_tokens:
            sinusoidal = self.infusion_time_embed(times)

            # times may be per action position, if doing train time rtc

            if sinusoidal.ndim == 2:
                sinusoidal = rearrange(sinusoidal, 'b d -> b 1 d').expand_as(action_tokens)

            action_tokens = torch.cat([action_tokens, sinusoidal], dim = -1)
            action_tokens = self.to_action_time_fuse(action_tokens)

        # handle maybe latents

        if exists(latents):
            assert self.can_accept_latent

            latent_cond = self.to_latent_cond(latents)

            time_cond = time_cond * (latent_cond + 1.)

        # register tokens

        action_register_tokens = repeat(self.action_register_tokens, '... -> b ...', b = batch)

        # take care of maybe recurrent memory tokens

        assert self.has_recurrent_memories or not exists(past_recurrent_memory_tokens), 'you are asking for memories to be read, but `num_recurrent_memory_tokens` is 0'
        assert self.has_recurrent_memories or not record_and_return_memory_tokens, 'you are asking for memories to be written, but `num_recurrent_memory_tokens` is 0'

        if not exists(past_recurrent_memory_tokens):
            past_recurrent_memory_tokens = actions.new_empty((batch, 0, self.dim))

        if self.has_recurrent_memories:
            write_memory_tokens = repeat(self.memory_tokens, 'nm d -> b nm d', b = batch)
        else:
            write_memory_tokens = actions.new_empty((batch, 0, self.dim))

        # joint state + additional internal states

        joint_state_tokens = empty_token_action_dim

        if not self.pi05:
            joint_state_tokens = self.to_joint_state_tokens(joint_state)
            joint_state_tokens = joint_state_tokens.unsqueeze(1)

        # additional internal state tokens

        orig_internal_state_tokens = internal_state_tokens

        if not exists(internal_state_tokens):
            internal_state_tokens = joint_state_tokens.new_empty((batch, 0, self.dim_internal_state))

        internal_state_tokens = self.to_internal_state_tokens(internal_state_tokens)

        # handle memory tokens, both read and write as a tuple of two tensors

        memory_tokens = (past_recurrent_memory_tokens, write_memory_tokens)

        # mem_length = size(past_recurrent_memory_tokens, '... [nm] d') + size(write_memory_tokens, '... [nm] d')

        # pack into [action registers] [internal + joint states] [actions]

        action_tokens, inverse_pack_action_registers = pack_with_inverse([
            action_register_tokens,
            joint_state_tokens,
            internal_state_tokens,
            action_tokens
        ], 'b * d')

        action_with_registers_length = size(action_tokens, '... [n] da')

        # take care of padding time conditioning if doing training rtc

        if exists(time_cond) and time_cond.ndim == 3:
            orig_action_len = size(orig_actions, '... [na] da')
            time_cond = pad_at_dim(time_cond, (action_with_registers_length - orig_action_len, 0), dim = -2)

        state_tokens = None
        discretized_action_length = 0
        discrete_action_ids = None

        quantiles = None
        flow_loss_weights = None

        # FAST aux tokens are only needed for the discrete action loss

        if exists(orig_actions) and is_training_flow and self.predict_discretized_action_aux_loss:
            discrete_action_ids = self.discretized_action_tokenizer(orig_actions)
            discrete_action_ids = pad_sequence([as_tensor(ids, device = device) for ids in discrete_action_ids], value = -1)
            discretized_action_length = size(discrete_action_ids, '... [na]')

        # advantage conditioning

        advantage_tokens = None

        if self.can_advantage_cond:
            on_the_fly = run_value_expert and exists(value_out.quantile) and not exists(advantage_quantiles)
            quantiles = value_out.quantile.detach() if on_the_fly else to_quantiles(advantage_quantiles, batch, device)

            if self.training and not inferencing and is_training_flow and (on_the_fly or exists(advantage_quantiles)):
                quantiles, flow_loss_weights = sample_advantage_quantile(quantiles, self.advantage_dropout_prob)

            advantage_tokens = self.to_advantage_token(quantiles)
            action_tokens = action_tokens + self.to_action_advantage(advantage_tokens)

        if not inferencing:
            # handle maybe discretized action prediction

            discrete_action_tokens = empty_token

            if exists(discrete_action_ids):
                discrete_action_ids_with_start = pad_left_at_dim(discrete_action_ids + 1, 1)
                discrete_action_ids_in_pack = discrete_action_ids_with_start[:, :-1]

                target_discrete_action_ids = discrete_action_ids

                discrete_action_tokens = self.discrete_action_embeds(discrete_action_ids_in_pack)

            post_state_tokens = cat((default(advantage_tokens, empty_token), discrete_action_tokens), dim = 1) * self.state_token_scale
            post_state_len = size(post_state_tokens, 'b [n] d')
            state_mask = pad_right_at_dim(prefix_mask, post_state_len, value = True)

            state_tokens = post_state_tokens if run_value_expert else cat((prefix_tokens, post_state_tokens), dim = 1)

        # take care of masking for variable lengthed states, starting with the language tokens

        # which then leads to proper rotary embeddings

        state_length = size(cached_state_keys_values[0][0], '... [n] d') if inferencing else size(state_mask, '... [n]')

        mem_read_len = size(past_recurrent_memory_tokens, '... [nm] d')
        mem_write_len = size(write_memory_tokens, '... [nm] d')
        prefix_len = state_length + mem_read_len

        if inferencing:
            state_mask = self._build_state_mask(token_ids, state_length, reward_tokens)

        mask = pad_at_dim(state_mask, (mem_read_len, action_with_registers_length + mem_write_len), value = True)

        # construct ar_mask for segment based bidirectional attention

        ar_mask = torch.zeros_like(mask, dtype = torch.int)

        num_registers = size(self.action_register_tokens, '... [n] d')
        num_joint_state = size(joint_state_tokens, '... [n] da')
        num_internal_state = size(internal_state_tokens, '... [n] da')

        # pi0: segment 1 is joint_state, segment 2 is first action token
        # pi0.5: segment 1 starts at beginning of suffix (registers + actions)

        segment_starts = (prefix_len,) if self.pi05 else (
            prefix_len + num_registers,
            prefix_len + num_registers + num_joint_state + num_internal_state
        )

        for pos in segment_starts:
            if pos < size(ar_mask, '... [n]'):
                ar_mask[:, pos] = 1

        # rotary embeddings

        seq = (mask.float().cumsum(dim = -1) - 1).clamp_min(0)

        # action side positions start before the FAST aux tokens

        if discretized_action_length > 0:
            seq = cat((
                seq[..., :prefix_len],
                seq[..., prefix_len:] - discretized_action_length
            ), dim = -1)

        rotary_emb = self.rotary_emb(seq)

        rotary_emb = rearrange(rotary_emb, 'b n d -> b 1 n d')

        # multimodal prefix bidirectional attention

        multimodal_prefix_bidirectional_length = 0

        if not inferencing:
            # We want visual tokens (and anything before them: read memories, external states) bidirectional, language causal
            multimodal_prefix_bidirectional_length = mem_read_len + prefix_bidirectional_len

        # prepare maybe flex attention

        flex_attn_fn = None

        if not inferencing and not run_value_expert and self.use_flex_attn and state_tokens.is_cuda:

            seq_len = prefix_len + size(action_tokens, '... [n] da') + mem_write_len

            flex_attn_fn = create_pizero_flex_attn_fn(
                batch = batch,
                seq_len = seq_len,
                prefix_len = prefix_len,
                mask = mask,
                prefix_bidirectional_length = multimodal_prefix_bidirectional_length,
                discretized_action_length = discretized_action_length,
                ar_mask = ar_mask,
                device = state_tokens.device
            )

        # state keys and values for caching during inference

        prefix_kv_iter = iter(default(prefix_kv, []))
        cached_state_key_values_iter = iter(default(cached_state_keys_values, []))

        if not self.pi05:
            action_tokens = action_tokens * (self.dim_action ** 0.5)

        if not inferencing:

            next_state_cached_keys_values = []

            for (
                (attn, state_ff, actions_ff, memories_ff, _),
                (attn_ada_rmsnorm, ff_ada_rmsnorm),
            ) in zip(self.layers, self.cond_layers):
                # joint attention

                action_residual = action_tokens

                if self.layer_time_cond:
                    action_tokens, gate = attn_ada_rmsnorm(action_tokens, time_cond, return_gate = True)
                else:
                    action_tokens = attn_ada_rmsnorm(action_tokens)
                    gate = None

                (state_attn_out, actions_attn_out, *maybe_mem_out), (state_keys, state_values, action_keys, action_values) = attn(
                    state_tokens,
                    action_tokens,
                    multimodal_prefix_bidirectional_length = multimodal_prefix_bidirectional_length,
                    rotary_emb = rotary_emb,
                    flex_attn_fn = flex_attn_fn,
                    mask = mask,
                    ar_mask = ar_mask,
                    return_keys_values = True,
                    knowledge_insulate = knowledge_insulate,
                    memories = memory_tokens,
                    discretized_action_length = discretized_action_length,
                    cached_state_keys_values = next(prefix_kv_iter, None)
                )

                next_state_cached_keys_values.append((state_keys, state_values))

                state_tokens = state_tokens + state_attn_out

                if exists(gate):
                    actions_attn_out = actions_attn_out * gate

                action_tokens = action_residual + actions_attn_out

                if self.has_recurrent_memories:
                    (read_mem_attn_out, write_mem_attn_out), = maybe_mem_out
                    read_mem, write_mem = memory_tokens

                    memory_tokens = (read_mem + read_mem_attn_out, write_mem + write_mem_attn_out)

                # state feedforward

                state_tokens_out = state_ff(state_tokens)

                state_tokens = state_tokens + state_tokens_out

                # action feedforward

                action_ff_residual = action_tokens

                if self.layer_time_cond:
                    action_tokens, gate = ff_ada_rmsnorm(action_tokens, time_cond, return_gate = True)
                else:
                    action_tokens = ff_ada_rmsnorm(action_tokens)
                    gate = None

                action_tokens_out = actions_ff(action_tokens)

                if exists(gate):
                    action_tokens_out = action_tokens_out * gate

                action_tokens = action_ff_residual + action_tokens_out

                # maybe memory feedforward

                if self.has_recurrent_memories:
                    memory_tokens, unpack_memory = pack_with_inverse(memory_tokens, 'b * d')

                    memory_tokens = memories_ff(memory_tokens) + memory_tokens

                    memory_tokens = unpack_memory(memory_tokens)

        else:

            assert exists(cached_state_keys_values) and len(cached_state_keys_values) > 0

            next_state_cached_keys_values = cached_state_keys_values

            for (
                (attn, state_ff, actions_ff, memories_ff, _),
                (attn_ada_rmsnorm, ff_ada_rmsnorm),
            ) in zip(self.layers, self.cond_layers):
                # actions attention

                action_residual = action_tokens

                if self.layer_time_cond:
                    action_tokens, gate = attn_ada_rmsnorm(action_tokens, time_cond, return_gate = True)
                else:
                    action_tokens = attn_ada_rmsnorm(action_tokens)
                    gate = None

                actions_attn_out = attn.forward_actions_with_cached_state(
                    action_tokens,
                    cached_state_keys_values = next(cached_state_key_values_iter),
                    rotary_emb = rotary_emb,
                    mask = mask,
                    ar_mask = ar_mask,
                    knowledge_insulate = knowledge_insulate
                )

                if exists(gate):
                    actions_attn_out = actions_attn_out * gate

                action_tokens = action_residual + actions_attn_out

                # actions feed forward

                action_ff_residual = action_tokens

                if self.layer_time_cond:
                    action_tokens, gate = ff_ada_rmsnorm(action_tokens, time_cond, return_gate = True)
                else:
                    action_tokens = ff_ada_rmsnorm(action_tokens)
                    gate = None

                action_out = actions_ff(action_tokens)

                # action_out = ff_ada_layerscale(action_out, time_cond)  # Removed: no layerscale

                if exists(gate):
                    action_out = action_out * gate

                action_tokens = action_ff_residual + action_out

                # maybe memory feed forward

                if self.has_recurrent_memories:
                    memory_tokens, unpack_memory = pack_with_inverse(memory_tokens, 'b * d')

                    memory_tokens = memories_ff(memory_tokens) + memory_tokens

                    memory_tokens = unpack_memory(memory_tokens)


        if not inferencing:
            # unpack and unembed to predictions

            if run_value_expert:
                state_tokens = cat((prefix_out, state_tokens), dim = 1)

            state_tokens = self.final_norm(state_tokens)

            prefix_state_len = size(prefix_tokens, 'b [n] d')
            _, visual_tokens, tokens, _, _ = inverse_packed_prefix(slice_left_at_dim(state_tokens, prefix_state_len, dim = 1), 'b * d')
            maybe_discrete_action_tokens = slice_right_at_dim(state_tokens, discretized_action_length, dim = 1)

        *_, action_tokens = inverse_pack_action_registers(action_tokens)


        # memories

        read_memories, written_memory_tokens = memory_tokens

        # writeable memories norm

        if self.has_recurrent_memories:
            written_memory_tokens = self.final_norm_write_memories(written_memory_tokens)

        # final actions norm

        if self.layer_time_cond:
            curr_time_cond = time_cond
            if curr_time_cond.ndim == 3:
                curr_time_cond = curr_time_cond[:, -size(action_tokens, '... [n] da'):]

            action_embeds, _ = self.final_actions_norm(action_tokens, curr_time_cond, return_gate = True)
        else:
            action_embeds = self.final_actions_norm(action_tokens)


        # pool the action embeds and project if critic loss

        if self.is_critic:
            action_embeds = reduce(action_embeds, 'b n d -> b d', 'mean')

            return self.to_critic_value(action_embeds, return_value_and_logits = True)

        # validate loss being returned

        assert return_language_loss or return_action_flow_loss or train_action_conc or exists(task_status) or train_value

        # task status cross entropy loss

        if exists(task_status):
            assert exists(self.to_task_status), '`predict_task_status_head` must be set to True on `PiZero`'

            pooled_action_embeds = reduce(action_embeds, 'b n d -> b d', 'mean')
            pred_task_status = self.to_task_status(pooled_action_embeds)

            pred_task_status_loss = F.cross_entropy(
                pred_task_status,
                task_status,
                reduction = 'none' if return_unreduced_loss else 'mean'
            )

        # flow loss for actions tokens

        model_output = self.actions_to_pred_flow(action_embeds)

        pred_actions_flow = model_output_to_flow(model_output)

        if return_actions_flow:
            if return_action_embeds:
                return (pred_actions_flow, action_embeds, next_state_cached_keys_values) if return_state_keys_values else (pred_actions_flow, action_embeds)

            if not return_state_keys_values and not record_and_return_memory_tokens:
                return pred_actions_flow

            if not return_state_keys_values:
                return pred_actions_flow, written_memory_tokens

            return pred_actions_flow, next_state_cached_keys_values

        reduce_loss_dim = slice(1, None) if return_unreduced_loss else None

        zero = self.zero

        if return_unreduced_loss:
            zero = repeat(zero, '-> b', b = batch)

        flow_loss = zero

        is_not_invalid_mask = (task_status != self.task_status_is_invalid) if exists(task_status) else None
        is_not_action_prefix_mask = maybe(torch.logical_not)(action_prefix_mask)
        flow_loss_mask = and_masks([is_not_invalid_mask, is_not_action_prefix_mask])

        if return_action_flow_loss:
            # maybe mask out
            # for 1. the loss for invalid task labels from GR-3 paper for improved language following
            # for 2. the train time rtc

            def calc_flow_loss(pred, target, loss_mask, dim = slice(1, None)):
                elementwise = reduce(self.loss_fn(pred, target), 'b ... d -> b ...', 'mean')
                return masked_mean(elementwise, loss_mask, dim = dim)

            if not use_xm:
                flow_loss = calc_flow_loss(pred_actions_flow, flow, flow_loss_mask, slice(1, None) if exists(flow_loss_weights) else reduce_loss_dim)
            else:
                num_extra = xm_candidates - 1

                extra_pred_flow, extra_target_flow = self._forward_xm_extra_flow(
                    token_ids,
                    joint_state,
                    orig_actions,
                    times,
                    candidate_noises[:, 1:],
                    next_state_cached_keys_values,
                    action_prefix_mask = action_prefix_mask,
                    latents = latents,
                    internal_state_tokens = orig_internal_state_tokens,
                    advantage_quantiles = quantiles,
                    discretized_action_length = discretized_action_length,
                    knowledge_insulate = knowledge_insulate
                )

                extra_mask = repeat(flow_loss_mask, 'b ... -> (b k) ...', k = num_extra) if exists(flow_loss_mask) else None

                loss_0 = calc_flow_loss(pred_actions_flow, flow, flow_loss_mask)
                loss_extra = calc_flow_loss(extra_pred_flow, extra_target_flow, extra_mask)
                loss_extra = rearrange(loss_extra, '(b k) -> b k', k = num_extra)

                candidate_losses, _ = pack((loss_0, loss_extra), 'b *')
                flow_loss = candidate_losses.amin(dim = -1)

            if exists(flow_loss_weights):
                flow_loss = flow_loss * flow_loss_weights

            if (use_xm or exists(flow_loss_weights)) and not return_unreduced_loss:
                flow_loss = masked_mean(flow_loss, is_not_invalid_mask)

        # maybe discrete action embed loss

        discrete_action_ar_loss = zero

        if not is_tensor_empty(maybe_discrete_action_tokens):

            pred_discrete_action_logits = self.to_discrete_action_pred(maybe_discrete_action_tokens)

            discrete_action_ar_loss = F.cross_entropy(
                rearrange(pred_discrete_action_logits, 'b n l -> b l n'),
                target_discrete_action_ids,
                ignore_index = self.discrete_action_pad_id,
                reduction = 'none'
            )

            mask = target_discrete_action_ids != self.discrete_action_pad_id

            discrete_action_ar_loss = masked_mean(discrete_action_ar_loss, mask, dim = reduce_loss_dim)

        # language cross entropy loss

        language_loss = zero

        if return_language_loss:
            language_loss = self._language_loss(tokens, labels, return_unreduced_loss)

        # loss breakdown

        loss_breakdown = (language_loss, discrete_action_ar_loss, flow_loss)

        # total loss and return breakdown

        total_loss = (
            language_loss * self.lm_loss_weight +
            flow_loss * self.flow_loss_weight +
            discrete_action_ar_loss * self.predict_discrete_action_loss_weight
        )

        # add the task status loss if needed

        if exists(task_status):
            loss_breakdown = (*loss_breakdown, pred_task_status_loss)

            total_loss = (
                total_loss +
                pred_task_status_loss * self.task_status_loss_weight
            )

        # add the value / q distributional losses if needed

        if train_value:
            v_loss = default(v_loss, zero)
            q_loss = default(q_loss, zero)
            loss_breakdown = (*loss_breakdown, v_loss, q_loss)

            total_loss = (
                total_loss +
                (v_loss + q_loss) * self.value_loss_weight
            )

        # learned action concentration readout loss at t = 0 (reusing cached vlm kv)

        if train_action_conc:
            conc_cached_kv = None
            if not self.has_recurrent_memories:
                conc_cached_kv = next_state_cached_keys_values
                if discretized_action_length > 0:
                    conc_cached_kv = tree_map_tensor(conc_cached_kv, lambda t: t[..., :-discretized_action_length, :])

            trajectory_length = size(orig_actions, 'b [na] d')

            conc_dist = self.action_beta_dist(
                None if exists(conc_cached_kv) else images,
                token_ids,
                joint_state,
                trajectory_length,
                detach_features = self.detach_action_conc_features,
                latents = latents,
                reward_tokens = reward_tokens,
                internal_state_tokens = orig_internal_state_tokens,
                external_states = external_states,
                past_recurrent_memory_tokens = None if is_tensor_empty(past_recurrent_memory_tokens) else past_recurrent_memory_tokens,
                task_id = task_id,
                advantage_quantiles = quantiles,
                cached_state_keys_values = conc_cached_kv,
                knowledge_insulate = knowledge_insulate
            )

            conc_nll = reduce(-self.action_beta.log_prob(conc_dist, orig_actions, sum_action_dim = False), 'b ... d -> b ...', 'mean')
            action_conc_loss = masked_mean(conc_nll, flow_loss_mask, dim = slice(1, None) if exists(flow_loss_weights) else reduce_loss_dim)

            if exists(flow_loss_weights):
                action_conc_loss = action_conc_loss * flow_loss_weights
                if not return_unreduced_loss:
                    action_conc_loss = masked_mean(action_conc_loss, is_not_invalid_mask)

            loss_breakdown = (*loss_breakdown, action_conc_loss)
            total_loss = total_loss + action_conc_loss * self.action_conc_loss_weight

        # returning

        if not record_and_return_memory_tokens:
            return total_loss, loss_breakdown

        return total_loss, loss_breakdown, written_memory_tokens

# generalized advantage estimate

GAEReturn = namedtuple('GAEReturn', ('advantages', 'returns'))

@torch.no_grad()
def calc_generalized_advantage_estimate(
    rewards,
    values,
    masks,
    gamma = 0.99,
    lam = 0.95,
    use_accelerated = None
):
    use_accelerated = default(use_accelerated, rewards.is_cuda)

    padded_values = F.pad(values, (0, 1), value = 0.)

    values, values_next = padded_values[..., :-1], padded_values[..., 1:]

    delta = rewards + gamma * values_next * masks - values
    gates = gamma * lam * masks

    scan = AssocScan(reverse = True, use_accelerated = use_accelerated)

    advantages = scan(gates, delta)

    returns = advantages + values

    return GAEReturn(advantages, returns)

# agent

class Agent(Module):
    def __init__(
        self,
        model: PiZero,
        optim_klass = AdamAtan2,
        num_latent_genes = 1,
        actor_lr = 3e-4,
        critic_lr = 3e-4,
        actor_weight_decay = 1e-3,
        critic_weight_decay = 1e-3,
        max_grad_norm = 0.5,
        actor_fpo_loss_fn = F.huber_loss,
        critic_use_discrete_bins = False,
        actor_optim_kwargs: dict = dict(),
        critic_optim_kwargs: dict = dict(),
        latent_gene_pool_kwargs: dict = dict(
            frac_tournaments = 0.5
        )
    ):
        super().__init__()

        # Wang et al. 2025

        assert num_latent_genes >= 1
        evolutionary_learning = num_latent_genes > 1

        dim_latent = model.dim if evolutionary_learning else None

        self.latent_gene_pool = LatentGenePool(dim_latent = dim_latent, num_latents = num_latent_genes, **latent_gene_pool_kwargs) if evolutionary_learning else None
        self.has_gene_pool = evolutionary_learning

        # init actor critic, taking into account model may not have probabilistic flow to start off with, and determine whether it needs to be reinstantiated for latent conditioning

        actor = model

        if evolutionary_learning:
            actor = model.create_actor(dim_latent = dim_latent)

        self.actor = actor
        self.critic = actor.create_critic(critic_use_discrete_bins = critic_use_discrete_bins)

        # fpo related

        self.actor_fpo_loss_fn = actor_fpo_loss_fn

        # gradient clipping

        self.max_grad_norm = max_grad_norm

        # optimizers

        self.actor_optim = optim_klass(self.actor.parameters(), lr = actor_lr, weight_decay = actor_weight_decay, **actor_optim_kwargs)
        self.critic_optim = optim_klass(self.critic.parameters(), lr = critic_lr, weight_decay = critic_weight_decay, **critic_optim_kwargs)

    def take_genetic_algorithm_step_(self, fitnesses):
        if not self.has_gene_pool:
            return

        self.latent_gene_pool.genetic_algorithm_step(fitnesses)

    def forward(
        self,
        memories
    ):
        raise NotImplementedError

# online

class EFPO(Module):
    def __init__(
        self,
        agent_or_model: Agent | PiZero,
        cpu = False,
        accelerate_kwargs: dict = dict(),
        replay_buffer_folder: str | Path = './efpo_replay_buffer',
        max_replay_buffer_episodes = 1000,
        max_replay_buffer_steps = 1000,
        action_penalty_thresholds: list[float] | Tensor | None = None,
        action_penalty_weight = 1e-1,
        use_beta_readout: bool | None = None
    ):
        super().__init__()
        self.accelerate = Accelerator(cpu = cpu, **accelerate_kwargs)

        if isinstance(agent_or_model, PiZero):
            agent = Agent(agent_or_model)
        else:
            agent = agent_or_model

        self.agent = agent

        (
            agent.actor,
            agent.critic,
            agent.actor_optim,
            agent.critic_optim
        ) = self.accelerate.prepare(
            agent.actor,
            agent.critic,
            agent.actor_optim,
            agent.critic_optim
        )

        self.register_buffer('step', tensor(0))

        # replay buffer

        if not isinstance(replay_buffer_folder, Path):
            replay_buffer_folder = Path(replay_buffer_folder)

        self.replay_buffer_folder = replay_buffer_folder
        self.replay_buffer_folder.mkdir(parents = True, exist_ok = True)

        self.max_replay_buffer_episodes = max_replay_buffer_episodes
        self.max_replay_buffer_steps = max_replay_buffer_steps

        # penalize actions out of bounds - helps with FPO convergence in personal experiments

        if isinstance(action_penalty_thresholds, list):
            action_penalty_thresholds = tensor(action_penalty_thresholds)

        self.register_buffer('action_penalty_thresholds', action_penalty_thresholds)

        self.action_penalty_weight = action_penalty_weight

        self.use_beta_readout = default(use_beta_readout, self.unwrapped_actor.predict_action_concentration)
        assert not self.use_beta_readout or self.unwrapped_actor.predict_action_concentration, '`predict_action_concentration` must be True on actor for beta readout PPO'

    @property
    def unwrapped_actor(self):
        return self.accelerate.unwrap_model(self.agent.actor)

    @property
    def unwrapped_critic(self):
        return self.accelerate.unwrap_model(self.agent.critic)

    def log(self, **data_kwargs):
        return self.accelerate.log(data_kwargs, step = self.step.item())

    @torch.no_grad()
    def gather_experience_from_env(
        self,
        env,
        steps,
        num_episodes = 1,
        trajectory_length = 16,
        flow_sampling_steps = 4,
        task_id = None,
        **sampling_kwargs
    ):
        self.agent.eval()

        actor = self.unwrapped_actor
        critic = self.unwrapped_critic

        if self.use_beta_readout:
            sampling_kwargs.setdefault('use_beta_readout', True)

        # Use ReplayBuffer for storing experiences

        replay_buffer = ReplayBuffer(
            self.replay_buffer_folder,
            max_episodes = num_episodes,
            max_timesteps = steps,
            meta_fields = dict(
                task_id = 'int'
            ),
            fields = dict(
                images = ('float', (3, env.num_images, *env.image_shape)),
                text = ('int', (env.max_text_len,)),
                internal = ('float', (env.joint_dim,)),
                reward = 'float',
                terminated = 'bool',
                actions = ('float', (trajectory_length, actor.dim_action_input)),
                actions_last_step = ('float', (trajectory_length, actor.dim_action_input)),
                value = 'float',
                advantage = 'float',
                gae_return = 'float'
            ),
            overwrite = True
        )

        for _ in range(num_episodes):

            states = env.reset()

            actions_last_step = torch.zeros((trajectory_length, actor.dim_action_input), device = torch.device('cpu'))

            one_episode_kwargs = dict(task_id = task_id)
            one_episode_kwargs = {k: v for k, v in one_episode_kwargs.items() if exists(v)}

            with replay_buffer.one_episode(**one_episode_kwargs):

                for _ in range(steps):

                    sampled_actions, values = temp_batch_dim(actor)(
                        *states,
                        trajectory_length = trajectory_length,
                        steps = flow_sampling_steps,
                        critic = critic,
                        actions_last_step = actions_last_step,
                        **sampling_kwargs
                    )

                    next_states, reward, truncated, terminated = env.step(sampled_actions)

                    # maybe penalize actions

                    if exists(self.action_penalty_thresholds):
                        penalty = (sampled_actions.abs() - self.action_penalty_thresholds).relu().square().sum(dim = -1).mean()
                        reward = reward - penalty * self.action_penalty_weight

                    images, text, internal = states

                    replay_buffer.store(
                        images = images,
                        text = text,
                        internal = internal,
                        reward = reward,
                        terminated = terminated,
                        actions = sampled_actions,
                        actions_last_step = actions_last_step,
                        value = values
                    )

                    states = next_states
                    actions_last_step = sampled_actions.cpu()

        # compute GAE per-episode and store in buffer
        # this must be done at the trajectory level, not on shuffled batches

        for episode_idx in range(replay_buffer.num_episodes):
            episode_len = replay_buffer.episode_lens[episode_idx]

            if episode_len == 0:
                continue

            rewards = from_numpy(replay_buffer.data['reward'][episode_idx, :episode_len])
            values = from_numpy(replay_buffer.data['value'][episode_idx, :episode_len])
            terminated = from_numpy(replay_buffer.data['terminated'][episode_idx, :episode_len])

            # masks: 0 where episode terminates, 1 otherwise (for bootstrapping)
            masks = (~terminated).float()

            advantages, returns = calc_generalized_advantage_estimate(
                rewards, values, masks, use_accelerated = False
            )

            replay_buffer.data['advantage'][episode_idx, :episode_len] = advantages.numpy()
            replay_buffer.data['gae_return'][episode_idx, :episode_len] = returns.numpy()

        self.accelerate.wait_for_everyone()

        return replay_buffer

    def precompute_old_flows(
        self,
        dataset: Dataset,
        memories: ReplayBuffer,
        batch_size: int,
        num_monte_carlo: int,
        antithetic_noise: bool
    ):
        # refpo algorithm 1 - freeze (times, noise) and precompute old velocities once before epochs

        num_episodes = memories.num_episodes
        max_timesteps = int(memories.episode_lens[:num_episodes].max())
        _, _, traj_len, action_dim = memories.data['actions'].shape

        probe_shape = (num_episodes, max_timesteps, num_monte_carlo)
        flow_shape = (*probe_shape, traj_len, action_dim)

        mc_times = torch.empty(probe_shape)
        mc_noise = torch.empty(flow_shape)
        old_pred_flows = torch.empty(flow_shape)

        actor = self.unwrapped_actor

        for batch in DataLoader(dataset, batch_size = batch_size, shuffle = False):
            images, commands, joint_state, actions, indices = [batch[k] for k in ('images', 'token_ids', 'joint_state', 'actions', '_indices')]

            times, noise, old_pred_flow = actor.compute_old_flow(
                images,
                commands,
                joint_state,
                actions,
                num_monte_carlo = num_monte_carlo,
                antithetic_noise = antithetic_noise
            )

            ep_ids, step_ids = indices.unbind(dim = -1)
            mc_times[ep_ids, step_ids] = times.float().cpu()
            mc_noise[ep_ids, step_ids] = noise.float().cpu()
            old_pred_flows[ep_ids, step_ids] = old_pred_flow.float().cpu()

        return mc_times, mc_noise, old_pred_flows

    @torch.no_grad()
    def precompute_old_beta_dists(
        self,
        dataset: Dataset,
        memories: ReplayBuffer,
        batch_size: int
    ):
        num_episodes = memories.num_episodes
        max_timesteps = int(memories.episode_lens[:num_episodes].max())
        _, _, trajectory_length, dim_action = memories.data['actions'].shape

        old_unit_means = torch.empty((num_episodes, max_timesteps, trajectory_length, dim_action))
        old_concs = torch.empty((num_episodes, max_timesteps, trajectory_length, dim_action))

        actor = self.unwrapped_actor
        was_training = actor.training
        actor.eval()

        try:
            for batch in DataLoader(dataset, batch_size = batch_size, shuffle = False):
                images, commands, joint_state, indices = [batch[k] for k in ('images', 'token_ids', 'joint_state', '_indices')]

                old_dist = actor.action_beta_dist(images, commands, joint_state, trajectory_length)
                base_beta = old_dist.base_dist

                ep_ids, step_ids = indices.unbind(dim = -1)
                old_unit_means[ep_ids, step_ids] = base_beta.mean.float().cpu()
                old_concs[ep_ids, step_ids] = (base_beta.concentration1 + base_beta.concentration0).float().cpu()
        finally:
            actor.train(was_training)

        return old_unit_means, old_concs

    def learn_agent(
        self,
        memories: ReplayBuffer,
        fitnesses = None,
        epochs = 2,
        batch_size = 16,
        num_monte_carlo = 2,
        antithetic_noise = True,
        use_beta_readout: bool | None = None,
        **policy_loss_kwargs
    ):
        actor_fpo_loss_fn = self.agent.actor_fpo_loss_fn
        use_beta = default(use_beta_readout, self.use_beta_readout)

        # dataset

        dataset = memories.dataset(
            timestep_level = True,
            return_indices = True,
            fieldname_map = dict(
                text = 'token_ids',
                internal = 'joint_state'
            )
        )

        if use_beta:
            old_unit_means, old_concs = self.precompute_old_beta_dists(dataset, memories, batch_size = batch_size)
        else:
            mc_times, mc_noise, old_pred_flows = self.precompute_old_flows(
                dataset, memories, batch_size = batch_size,
                num_monte_carlo = num_monte_carlo,
                antithetic_noise = antithetic_noise
            )

        dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = True)

        self.agent.train()

        # training loop

        for _ in range(epochs):
            for batch in dataloader:

                images, commands, joint_state, actions, actions_last_step, old_values, advantages, indices = [batch[k] for k in ('images', 'token_ids', 'joint_state', 'actions', 'actions_last_step', 'value', 'advantage', '_indices')]

                ep_ids, step_ids = indices.unbind(dim = -1)

                # advantages are pre-computed per-episode before training

                if use_beta:
                    actor_loss = self.agent.actor.forward_for_beta_policy_loss(
                        images, commands, joint_state, actions,
                        advantages = advantages,
                        old_unit_mean = old_unit_means[ep_ids, step_ids],
                        old_conc = old_concs[ep_ids, step_ids],
                        **policy_loss_kwargs
                    )
                else:
                    actor_loss = self.agent.actor.forward_for_policy_loss(
                        images, commands, joint_state, actions,
                        advantages = advantages,
                        times = mc_times[ep_ids, step_ids],
                        noise = mc_noise[ep_ids, step_ids],
                        old_pred_flow = old_pred_flows[ep_ids, step_ids],
                        fpo_loss_fn = actor_fpo_loss_fn,
                        **policy_loss_kwargs
                    )

                actor_loss.backward()

                self.log(actor_loss = actor_loss.item())

                self.accelerate.clip_grad_norm_(self.agent.actor.parameters(), self.agent.max_grad_norm)

                self.agent.actor_optim.step()
                self.agent.actor_optim.zero_grad()

                critic_loss = self.agent.critic.forward_for_critic_loss(
                    images,
                    commands,
                    joint_state,
                    actions_last_step,
                    old_values = old_values,
                    advantages = advantages,
                )

                critic_loss.backward()

                self.log(critic_loss = critic_loss.item())

                self.accelerate.clip_grad_norm_(self.agent.critic.parameters(), self.agent.max_grad_norm)

                self.agent.critic_optim.step()
                self.agent.critic_optim.zero_grad()

            if exists(fitnesses):
                self.log(fitnesses = fitnesses)

                self.agent.take_genetic_algorithm_step_(fitnesses)

        self.step.add_(1)

# offline

# moved to replay_buffer.py

# 0.6 related hyperparameters

class TrainConfig(BaseModel):
    advantage_lookahead: int = Field(..., description = "-1 for full episode.")
    positive_data_fraction: float = Field(..., ge = 0.0, le = 1.0)
    percentile_cutoff: int = Field(..., ge = 0, le = 100)

class TaskConfig(BaseModel):
    max_episode_length: int
    pretrain: TrainConfig
    finetune: TrainConfig

# replay datasets

# ReplayDataset removed in favor of built-in memmap_replay_buffer.ReplayDatasetTimestep

class JoinedReplayDataset(Dataset):
    def __init__(
        self,
        datasets: list[Dataset],
        meta_buffer: ReplayBuffer
    ):
        super().__init__()
        self.datasets = datasets
        self.meta_buffer = meta_buffer

        meta_episode_offset = 0
        self.meta_episode_offsets = []

        for dataset in datasets:
            if hasattr(dataset, 'return_indices'):
                dataset.return_indices = True

            self.meta_episode_offsets.append(meta_episode_offset)
            meta_episode_offset += len(dataset.valid_episodes)

        self.concat_dataset = ConcatDataset(datasets)

    def __len__(self):
        return len(self.concat_dataset)

    def __getitem__(self, idx):
        dataset_idx = bisect.bisect_right(self.concat_dataset.cumulative_sizes, idx)
        
        local_idx = idx
        if dataset_idx > 0:
            local_idx = idx - self.concat_dataset.cumulative_sizes[dataset_idx - 1]

        dataset = self.datasets[dataset_idx]
        data = dataset[local_idx]

        # Map to meta buffer
        episode_id, timestep_index = data.get('_indices').unbind(dim = -1)
        
        # We need relative episode index within the dataset's valid episodes
        relative_episode_idx = torch.searchsorted(dataset.valid_episodes, episode_id)
        
        meta_episode_id = self.meta_episode_offsets[dataset_idx] + relative_episode_idx
        
        # Get meta fields (value, advantages, advantage_quantiles)
        for field in self.meta_buffer.fieldnames:
            meta_data = self.meta_buffer.data[field][meta_episode_id.item(), timestep_index.item()]
            data[field] = tensor(meta_data)

        return data

# recap config

class RecapConfig(BaseModel):
    tasks: dict[str, TaskConfig]
    task_fail_penalty: float

# recap config

with open(Path(__file__).parent / 'recap_config.json') as f:
    DEFAULT_RECAP_CONFIG = json.load(f)

class PiZeroSix(Module):
    def __init__(
        self,
        agent_or_model: PiZero | Agent,
        pretrain_data: ReplayBuffer | None = None,
        config: dict | RecapConfig = DEFAULT_RECAP_CONFIG,
        cpu = False,
        workspace_folder = './workspace',
        inference_advantage_quantile = 0.9,
        accelerate_kwargs: dict = dict(),
    ):
        super().__init__()

        # accelerate

        self.accelerate = Accelerator(cpu = cpu, **accelerate_kwargs)

        # config

        if isinstance(config, dict):
            config = RecapConfig(**config)

        self.config = config

        # pretrain data

        self.pretrain_data = pretrain_data

        # task ids for now are implicitly the order of the keys

        self.task_strings = list(config.tasks.keys())

        # agent

        if isinstance(agent_or_model, PiZero):
            agent = Agent(agent_or_model, critic_use_discrete_bins = True)
        else:
            agent = agent_or_model

        self.agent = agent

        assert agent.actor.can_advantage_cond, '`advantage_cond = True` (or `has_value_expert = True`) must be set'

        assert agent.critic.critic_use_discrete_bins, 'they use discretized values'

        self.inference_advantage_quantile = inference_advantage_quantile

        # wrapping

        agent.actor, agent.critic = self.accelerate.prepare(agent.actor, agent.critic)

        # labeling

        self.register_buffer('task_fail_penalty', tensor(config.task_fail_penalty))

        # a folder that keeps track of the pretrained model, and for the fine tuning states of all the tasks (which iteration it is on, with 0th being the SFT stage where advantage is fixed to positive)

        self.workspace_folder = Path(workspace_folder)
        self.workspace_folder.mkdir(exist_ok = True, parents = True)

        self.pretrained_actor_path = self.workspace_folder / 'pretrained-actor.pt'
        self.pretrained_critic_path = self.workspace_folder / 'pretrained-critic.pt'

        if exists(self.pretrain_data):
            num_episodes = pretrain_data.num_episodes
            raw_task_ids = np.unique(pretrain_data.meta_data['task_id'][:num_episodes]).tolist()
            valid_task_ids = [tid for tid in raw_task_ids if tid >= 0]
            task_ids = valid_task_ids if len(valid_task_ids) > 0 else list(range(len(self.task_strings)))
        else:
            task_ids = list(range(len(self.task_strings)))

        # very simply, each specialized task will have a subfolder within the workspace folder
        # this will contain folders enumerated from 0 to K times, where K is the improvement iteration for the RECAP algorithm in pi0.6

        assert all([0 <= task_id < len(self.task_strings) for task_id in task_ids]), 'invalid task_id discovered in replay buffer'

        ordered_task_ids = list(dict.fromkeys([*task_ids, *range(len(self.task_strings))]))
        self.task_id_name = {task_id: self.task_strings[task_id] for task_id in ordered_task_ids}
        self.task_name_id = {task_name: task_id for task_id, task_name in self.task_id_name.items()}

        # create all folders if not exist

        self.task_workspaces = dict()

        for task_id in task_ids:
            task_name = self.task_id_name[task_id]
            task_workspace_folder = self.workspace_folder / task_name
            task_workspace_folder.mkdir(exist_ok = True)

            self.task_workspaces[task_id] = task_workspace_folder

    def add_task(
        self,
        task_name: str,
        task_config: dict | TaskConfig
    ) -> int:
        if isinstance(task_config, dict):
            task_config = TaskConfig(**task_config)

        self.config.tasks[task_name] = task_config
        if task_name not in self.task_name_id:
            task_id = len(self.task_strings)
            self.task_strings.append(task_name)
            self.task_id_name[task_id] = task_name
            self.task_name_id[task_name] = task_id
        else:
            task_id = self.task_name_id[task_name]

        task_workspace_folder = self.workspace_folder / task_name
        task_workspace_folder.mkdir(exist_ok = True, parents = True)
        self.task_workspaces[task_id] = task_workspace_folder
        return task_id

    def _resolve_task(self, task_id_or_name: int | str) -> tuple[int, str]:
        if isinstance(task_id_or_name, int):
            assert task_id_or_name in self.task_id_name
            return task_id_or_name, self.task_id_name[task_id_or_name]

        assert task_id_or_name in self.task_name_id
        return self.task_name_id[task_id_or_name], task_id_or_name

    def _build_filter_meta(
        self,
        experiences: ReplayBuffer,
        task_id: int | None = None,
        exclude_invalidated: bool = True
    ) -> dict[str, Any] | None:
        filter_meta: dict[str, Any] = {}
        if exists(task_id):
            filter_meta['task_id'] = task_id
        if exclude_invalidated:
            for key in ('invalidated_episode', 'invalidated'):
                if key in experiences.meta_data:
                    filter_meta[key] = False
        return filter_meta or None

    def _critic_io_fields(
        self,
        experience: ReplayBuffer | Dataset,
        include_returns: bool = False
    ) -> tuple[list[str], dict[str, str]]:
        if not isinstance(experience, ReplayBuffer):
            return (
                ['images', 'text', 'internal', 'actions_last_step'],
                dict(text = 'token_ids', internal = 'joint_state', actions_last_step = 'actions')
            )

        action_field = 'actions_last_step' if 'actions_last_step' in experience.fieldnames else 'actions'
        joint_field = 'proprio' if ('proprio' in experience.fieldnames and 'internal' not in experience.fieldnames) else 'internal'
        req_fields = ['images', 'text', joint_field, action_field]
        if include_returns and 'returns' in experience.fieldnames:
            req_fields.append('returns')
        return req_fields, dict(text = 'token_ids', **{joint_field: 'joint_state', action_field: 'actions'})

    def _ensure_task_workspace(self, task_id: int) -> Path:
        if task_id not in self.task_workspaces:
            task_name = self.task_id_name[task_id]
            task_workspace_folder = self.workspace_folder / task_name
            task_workspace_folder.mkdir(exist_ok = True, parents = True)
            self.task_workspaces[task_id] = task_workspace_folder
        return self.task_workspaces[task_id]

    def print(self, *args, **kwargs):
        return self.accelerate.print(*args, **kwargs)

    @property
    def unwrapped_actor(self):
        return self.accelerate.unwrap_model(self.agent.actor)

    @property
    def unwrapped_critic(self):
        return self.accelerate.unwrap_model(self.agent.critic)

    @property
    def is_main(self):
        return self.accelerate.is_main_process

    def save_pretrained(self, overwrite = True):
        actor, critic = self.unwrapped_actor, self.unwrapped_critic

        if not self.is_main:
            return

        assert overwrite or not self.pretrained_actor_path.exists()
        assert overwrite or not self.pretrained_critic_path.exists()

        torch.save(actor.state_dict(), str(self.pretrained_actor_path))
        torch.save(critic.state_dict(), str(self.pretrained_critic_path))

    def load_pretrained(self):
        actor, critic = self.unwrapped_actor, self.unwrapped_critic

        assert self.pretrained_actor_path.exists(), 'pretrained actor does not exist in the workspace'
        assert self.pretrained_critic_path.exists(), 'pretrained critic does not exist in the workspace'

        device = actor.device
        actor_weights = torch.load(str(self.pretrained_actor_path), map_location = device, weights_only = True)
        critic_weights = torch.load(str(self.pretrained_critic_path), map_location = device, weights_only = True)

        actor.load_state_dict(actor_weights)
        critic.load_state_dict(critic_weights)

    def save(
        self,
        folder: str | Path,
        overwrite = True
    ):
        actor, critic = self.unwrapped_actor, self.unwrapped_critic

        if isinstance(folder, str):
            folder = Path(folder)

        folder.mkdir(exist_ok = True, parents = True)

        if not self.is_main:
            return

        actor_path = folder / 'actor.pt'
        critic_path = folder / 'critic.pt'

        assert overwrite or not actor_path.exists()
        assert overwrite or not critic_path.exists()

        torch.save(actor.state_dict(), str(actor_path))
        torch.save(critic.state_dict(), str(critic_path))

    def load(
        self,
        folder: str | Path,
        overwrite = True
    ):
        actor, critic = self.unwrapped_actor, self.unwrapped_critic

        if isinstance(folder, str):
            folder = Path(folder)

        actor_path = folder / 'actor.pt'
        critic_path = folder / 'critic.pt'

        assert actor_path.exists(), f'actor checkpoint does not exist at {actor_path}'
        assert critic_path.exists(), f'critic checkpoint does not exist at {critic_path}'

        device = actor.device
        actor_state_dict = torch.load(str(actor_path), map_location = device, weights_only = True)
        critic_state_dict = torch.load(str(critic_path), map_location = device, weights_only = True)

        actor.load_state_dict(actor_state_dict)
        critic.load_state_dict(critic_state_dict)

    def get_last_task_finetune_folder(self, task_id):
        task_workspace = self._ensure_task_workspace(task_id)

        finetune_ids = [int(folder.name) for folder in task_workspace.glob('*/') if folder.name.isdigit()]

        assert len(finetune_ids) > 0, 'you need to run `.sft` first to generate the finetuned specialist (pretrain data filtered by task) before initiating rollouts with environment for recap algorithm'

        finetune_id = max(finetune_ids)

        return task_workspace / str(finetune_id)

    @contextmanager
    def _maybe_freeze_vlm(
        self,
        model: PiZero,
        freeze_vlm: bool = False
    ):
        with frozen(model, *model._vlm_selectors()) if freeze_vlm else nullcontext():
            yield trainable_parameters(model)

    def pretrain(
        self,
        num_train_steps_actor = 100,
        num_train_steps_critic = 100,
        batch_size = 4,
        lr = 3e-4,
        weight_decay = 1e-2,
        max_grad_norm = 0.5,
        grad_accum_steps = 1,
        freeze_vlm = False,
        on_step = None,
        cancel_event = None
    ):
        assert exists(self.pretrain_data)

        pretrain_data = self.pretrain_data

        # Create temporary meta-buffer for pretraining

        has_expert_segment = 'expert_segment' in pretrain_data.data
        meta_fields_def = dict(
            value = 'float',
            advantages = 'float',
            returns = 'float',
            advantage_quantiles = 'float',
        )
        if has_expert_segment:
            meta_fields_def['expert_segment'] = 'bool'

        values_and_advantages = ReplayBuffer(
            self.workspace_folder / 'pretrain_values_and_advantages',
            max_episodes = pretrain_data.num_episodes,
            max_timesteps = pretrain_data.max_timesteps,
            fields = meta_fields_def,
            meta_fields = dict(
                task_id = 'int'
            ),
            overwrite = True
        )

        values_and_advantages.meta_data['task_id'][:] = pretrain_data.meta_data['task_id'][:pretrain_data.num_episodes]
        values_and_advantages.episode_lens[:] = pretrain_data.episode_lens[:pretrain_data.num_episodes]
        values_and_advantages.num_episodes = pretrain_data.num_episodes
        if has_expert_segment:
            values_and_advantages.data['expert_segment'][:pretrain_data.num_episodes] = pretrain_data.data['expert_segment'][:pretrain_data.num_episodes]

        dataset = self.dataset(pretrain_data, return_indices = True)
        joined_dataset = JoinedReplayDataset([dataset], values_and_advantages)

        self.calculate_return_or_advantages_(dataset, type = 'returns', mode = 'pretrain', destination_buffer = values_and_advantages)

        critic_res = self.train_value_network(
            joined_dataset,
            num_train_steps = num_train_steps_critic,
            batch_size = batch_size,
            lr = lr,
            weight_decay = weight_decay,
            max_grad_norm = max_grad_norm,
            grad_accum_steps = grad_accum_steps,
            freeze_vlm = freeze_vlm,
            on_step = on_step,
            cancel_event = cancel_event,
        )

        self.update_buffer_values_(dataset, batch_size = batch_size, destination_buffer = values_and_advantages)

        self.calculate_return_or_advantages_(dataset, type = 'advantages', mode = 'pretrain', destination_buffer = values_and_advantages)

        self.set_advantage_quantiles_(values_and_advantages)

        actor_res = self.train_policy_network(
            joined_dataset,
            num_train_steps = num_train_steps_actor,
            batch_size = batch_size,
            lr = lr,
            weight_decay = weight_decay,
            max_grad_norm = max_grad_norm,
            grad_accum_steps = grad_accum_steps,
            freeze_vlm = freeze_vlm,
            on_step = on_step,
            cancel_event = cancel_event,
        )

        self.save_pretrained()

        return dict(
            actor_loss = actor_res['loss'],
            critic_loss = critic_res['loss'],
            actor_steps = actor_res['steps'],
            critic_steps = critic_res['steps'],
            num_episodes = int(pretrain_data.num_episodes),
        )

    def sft(
        self,
        task_id_or_name: int | str,
        num_train_steps_actor = 100,
        num_train_steps_critic = 100,
        batch_size = 4,
        recalculate_advantages_with_finetuned_critic = False,
        lr = 3e-4,
        weight_decay = 1e-2,
        max_grad_norm = 0.5,
        grad_accum_steps = 1,
        freeze_vlm = False,
        overwrite = False,
        on_step = None,
        cancel_event = None
    ):
        assert exists(self.pretrain_data)

        task_id, task_name = self._resolve_task(task_id_or_name)

        task_workspace = self._ensure_task_workspace(task_id)

        # makes sure it does not already exist unless overwrite is requested

        sft_workspace = task_workspace / '0'

        assert overwrite or not sft_workspace.exists()

        # starts from pretrained (snapshot attached pretrained weights if not yet saved)

        if self.pretrained_actor_path.exists() and self.pretrained_critic_path.exists():
            self.load_pretrained()
        else:
            self.save_pretrained()

        # sft only for the task (fallback to all valid episodes if pretrain_data has none assigned to task_id yet)

        pretrain_data = self.pretrain_data
        if self._count_matching_episodes(pretrain_data, task_id = task_id) > 0:
            dataset = self.dataset(pretrain_data, task_id = task_id)
        else:
            dataset = self.dataset(pretrain_data)

        # Create temporary meta-buffer for SFT

        num_episodes = len(dataset.valid_episodes)

        values_and_advantages = ReplayBuffer(
            task_workspace.parent / f'.{task_id}_sft_values_and_advantages',
            max_episodes = num_episodes,
            max_timesteps = pretrain_data.max_timesteps,
            fields = dict(
                value = 'float',
                advantages = 'float',
                returns = 'float',
                advantage_quantiles = 'float'
            ),
            meta_fields = dict(
                task_id = 'int'
            ),
            overwrite = True
        )

        values_and_advantages.meta_data['task_id'][:] = pretrain_data.meta_data['task_id'][dataset.valid_episodes]
        values_and_advantages.episode_lens[:] = pretrain_data.episode_lens[dataset.valid_episodes]
        values_and_advantages.num_episodes = num_episodes

        joined_dataset = JoinedReplayDataset([dataset], values_and_advantages)

        # Initial returns
        self.calculate_return_or_advantages_(dataset, type = 'returns', mode = 'pretrain', destination_buffer = values_and_advantages)

        critic_res = self.train_value_network(
            joined_dataset,
            task_id = task_id,
            num_train_steps = num_train_steps_critic,
            batch_size = batch_size,
            lr = lr,
            weight_decay = weight_decay,
            max_grad_norm = max_grad_norm,
            grad_accum_steps = grad_accum_steps,
            freeze_vlm = freeze_vlm,
            on_step = on_step,
            cancel_event = cancel_event,
        )

        if recalculate_advantages_with_finetuned_critic:
            self.update_buffer_values_(dataset, batch_size = batch_size, task_id = task_id, destination_buffer = values_and_advantages)
            self.calculate_return_or_advantages_(dataset, type = 'advantages', mode = 'finetune', destination_buffer = values_and_advantages)
            self.set_advantage_quantiles_(values_and_advantages)

        actor_res = self.train_policy_network(
            joined_dataset,
            advantage_quantile = 1.,
            task_id = task_id,
            num_train_steps = num_train_steps_actor,
            batch_size = batch_size,
            lr = lr,
            weight_decay = weight_decay,
            max_grad_norm = max_grad_norm,
            grad_accum_steps = grad_accum_steps,
            freeze_vlm = freeze_vlm,
            on_step = on_step,
            cancel_event = cancel_event,
        )

        self.save(sft_workspace, overwrite = True)

        return dict(
            task_name = task_name,
            task_id = task_id,
            iter_id = 0,
            actor_loss = actor_res['loss'],
            critic_loss = critic_res['loss'],
            actor_steps = actor_res['steps'],
            critic_steps = critic_res['steps'],
            num_episodes = int(num_episodes),
        )

    def recap_finetune(
        self,
        task_id_or_name: int | str,
        num_train_steps_actor = 100,
        num_train_steps_critic = 100,
        batch_size = 4,
        lr = 3e-4,
        weight_decay = 1e-2,
        max_grad_norm = 0.5,
        grad_accum_steps = 1,
        freeze_vlm = False,
        on_step = None,
        cancel_event = None
    ):
        task_id, task_name = self._resolve_task(task_id_or_name)

        task_workspace = self._ensure_task_workspace(task_id)

        all_data_folders = sorted([
            data_dir
            for data_dir in task_workspace.glob('*/data.*/')
            if (data_dir / 'metadata.pkl').exists() or (data_dir / 'metadata.json').exists()
        ])
        assert len(all_data_folders) > 0, 'no experiences generated yet through rollouts with environment'

        all_rollout_data = [ReplayBuffer.from_folder(data_dir) for data_dir in all_data_folders]

        source_buffers = []
        if exists(self.pretrain_data):
            source_buffers.append((self.pretrain_data, task_id))
        for data in all_rollout_data:
            source_buffers.append((data, None))

        has_actions_last_step = all('actions_last_step' in buf.fieldnames for buf, _ in source_buffers)
        dataset_fields = ['images', 'text', 'internal', 'actions']
        if has_actions_last_step:
            dataset_fields.append('actions_last_step')

        all_datasets = []
        for buf, filter_tid in source_buffers:
            if self._count_matching_episodes(buf, task_id = filter_tid) == 0:
                continue
            ds = self.dataset(buf, task_id = filter_tid, fields = dataset_fields, return_indices = True)
            if len(ds.valid_episodes) > 0:
                all_datasets.append(ds)

        assert len(all_datasets) > 0, 'no valid (non-invalidated) episodes available for recap_finetune'

        num_meta_episodes = sum(len(d.valid_episodes) for d in all_datasets)
        max_timesteps = max([d.replay_buffer.max_timesteps for d in all_datasets])
        any_expert_segment = any('expert_segment' in d.replay_buffer.data for d in all_datasets)

        # 2. Create/Prepare values_and_advantages buffer
        meta_buffer_path = task_workspace / 'values_and_advantages'
        va_fields = dict(
            value = 'float',
            advantages = 'float',
            returns = 'float',
            advantage_quantiles = 'float',
        )
        if any_expert_segment:
            va_fields['expert_segment'] = 'bool'

        values_and_advantages = ReplayBuffer(
            meta_buffer_path,
            max_episodes = num_meta_episodes,
            max_timesteps = max_timesteps,
            fields = va_fields,
            meta_fields = dict(
                task_id = 'int'
            ),
            overwrite = True
        )

        values_and_advantages.num_episodes = num_meta_episodes

        # Populate meta data (and expert_segment mask if present) in values_and_advantages
        offset = 0
        for d in all_datasets:
            num_episodes = len(d.valid_episodes)
            values_and_advantages.meta_data['task_id'][offset:offset+num_episodes] = d.replay_buffer.meta_data['task_id'][d.valid_episodes]
            values_and_advantages.episode_lens[offset:offset+num_episodes] = d.replay_buffer.episode_lens[d.valid_episodes]
            if any_expert_segment and 'expert_segment' in d.replay_buffer.data:
                src_exp = d.replay_buffer.data['expert_segment'][d.valid_episodes]
                _, src_timesteps = src_exp.shape
                values_and_advantages.data['expert_segment'][offset:offset + num_episodes, :src_timesteps] = src_exp
            offset += num_episodes

        # 3. Step 1: Calculate initial returns based on current critic
        offset = 0
        for d in all_datasets:
            self.update_buffer_values_(d, destination_buffer = values_and_advantages, destination_episode_offset = offset)
            self.calculate_return_or_advantages_(d, type = 'returns', mode = 'finetune', destination_buffer = values_and_advantages, destination_episode_offset = offset)
            offset += len(d.valid_episodes)

        # 4. Step 2: Train critic using JoinedReplayDataset
        joined_dataset = JoinedReplayDataset(all_datasets, values_and_advantages)
        critic_res = self.train_value_network(
            joined_dataset,
            num_train_steps = num_train_steps_critic,
            batch_size = batch_size,
            lr = lr,
            weight_decay = weight_decay,
            max_grad_norm = max_grad_norm,
            grad_accum_steps = grad_accum_steps,
            freeze_vlm = freeze_vlm,
            on_step = on_step,
            cancel_event = cancel_event,
        )

        # 5. Step 3: Update values and advantages with NEW critic
        offset = 0
        for d in all_datasets:
            self.update_buffer_values_(d, destination_buffer = values_and_advantages, destination_episode_offset = offset)
            self.calculate_return_or_advantages_(d, type = 'advantages', mode = 'finetune', destination_buffer = values_and_advantages, destination_episode_offset = offset)
            offset += len(d.valid_episodes)

        # 6. Step 4: Set continuous advantage quantiles per task (pins expert_segment to 1.0)
        self.set_advantage_quantiles_(values_and_advantages)

        # 7. Step 5: Train actor
        actor_res = self.train_policy_network(
            joined_dataset,
            num_train_steps = num_train_steps_actor,
            batch_size = batch_size,
            lr = lr,
            weight_decay = weight_decay,
            max_grad_norm = max_grad_norm,
            grad_accum_steps = grad_accum_steps,
            freeze_vlm = freeze_vlm,
            on_step = on_step,
            cancel_event = cancel_event,
        )

        # 8. Save next version
        finetune_ids = [int(folder.name) for folder in task_workspace.glob('*/') if folder.name.isdigit()]
        finetune_id = max(finetune_ids) if len(finetune_ids) > 0 else -1
        next_recap_iter_id = finetune_id + 1

        self.save(task_workspace / str(next_recap_iter_id), overwrite = True)

        return dict(
            task_name = task_name,
            task_id = task_id,
            iter_id = next_recap_iter_id,
            actor_loss = actor_res['loss'],
            critic_loss = critic_res['loss'],
            actor_steps = actor_res['steps'],
            critic_steps = critic_res['steps'],
            num_episodes = int(num_meta_episodes),
        )

    def _count_matching_episodes(
        self,
        experiences: ReplayBuffer,
        task_id: int | None = None,
        exclude_invalidated: bool = True
    ) -> int:
        num_eps = int(experiences.num_episodes)
        if num_eps <= 0:
            return 0
        mask = np.ones((num_eps,), dtype = bool)
        mask &= experiences.episode_lens[:num_eps] > 0
        if exists(task_id) and 'task_id' in experiences.meta_data:
            mask &= experiences.meta_data['task_id'][:num_eps] == task_id
        if exclude_invalidated and 'invalidated_episode' in experiences.meta_data:
            mask &= ~experiences.meta_data['invalidated_episode'][:num_eps].astype(bool)
        if exclude_invalidated and 'invalidated' in experiences.meta_data:
            mask &= ~experiences.meta_data['invalidated'][:num_eps].astype(bool)
        return int(mask.sum())

    def dataset(
        self,
        experiences: ReplayBuffer,
        task_id: int | None = None,
        fields: list[str] | None = None,
        return_indices = False,
        fieldname_map: dict[str, str] | None = None,
        exclude_invalidated: bool = True
    ):
        filter_meta = self._build_filter_meta(experiences, task_id = task_id, exclude_invalidated = exclude_invalidated)

        return experiences.dataset(
            timestep_level = True,
            fields = tuple(fields) if exists(fields) else None,
            filter_meta = filter_meta,
            return_indices = return_indices,
            include_metadata = False,
            fieldname_map = default(fieldname_map, dict(
                text = 'token_ids',
                internal = 'joint_state',
            ))
        )

    def dataloader(
        self,
        experiences: ReplayBuffer | Dataset,
        batch_size = 8,
        task_id: int | None = None,
        fields: list[str] | None = None,
        return_indices = False,
        fieldname_map: dict[str, str] | None = None,
        exclude_invalidated: bool = True,
        **dl_kwargs
    ) -> DataLoader:

        if isinstance(experiences, ReplayBuffer):
            filter_meta = self._build_filter_meta(experiences, task_id = task_id, exclude_invalidated = exclude_invalidated)

            return experiences.dataloader(
                batch_size = batch_size,
                timestep_level = True,
                fields = tuple(fields) if exists(fields) else None,
                filter_meta = filter_meta,
                return_indices = return_indices,
                fieldname_map = fieldname_map,
                **dl_kwargs
            )

        dataset = experiences

        if return_indices and hasattr(dataset, 'return_indices'):
            dataset.return_indices = return_indices

        assert len(dataset) > 0, 'no experiences to learn from'

        dataloader = DataLoader(dataset, batch_size = batch_size, **dl_kwargs)

        return dataloader

    def train_value_network(
        self,
        experience: ReplayBuffer | Dataset,
        num_train_steps: int,
        optim_klass = AdamAtan2,
        task_id: int | None = None,
        batch_size = 8,
        lr = 3e-4,
        weight_decay = 1e-2,
        max_grad_norm = 0.5,
        grad_accum_steps = 1,
        freeze_vlm = False,
        dl_kwargs: dict = dict(),
        optim_kwargs: dict = dict(),
        on_step = None,
        cancel_event = None
    ):
        req_fields, fmap = self._critic_io_fields(experience, include_returns = True)

        dataloader = self.dataloader(
            experience,
            batch_size = batch_size,
            task_id = task_id,
            fields = req_fields,
            fieldname_map = fmap,
            **dl_kwargs
        )

        model = self.agent.critic
        model.train()
        critic_loss_fn = self.unwrapped_critic.critic_loss_fn
        grad_accum_steps = max(1, int(grad_accum_steps))

        loss_history = []
        last_loss = 0.
        steps_done = 0
        cancelled = False

        with self._maybe_freeze_vlm(self.unwrapped_critic, freeze_vlm = freeze_vlm) as trainable_params:
            optim = optim_klass(trainable_params, lr = lr, weight_decay = weight_decay, **optim_kwargs)
            dataloader, optim = self.accelerate.prepare(dataloader, optim)
            dl_iter = cycle(dataloader)

            max_attempts = max(num_train_steps * grad_accum_steps * 8, num_train_steps + 16)
            accum = 0
            accum_loss = 0.

            for _ in range(max_attempts):
                if steps_done >= num_train_steps:
                    break
                if exists(cancel_event) and cancel_event.is_set():
                    cancelled = True
                    break

                batch_dict = next(dl_iter)

                for key in ('task_id', '_indices', 'value', 'advantages', 'advantage_quantiles', 'expert_segment', 'terminated', 'invalidated', 'reward'):
                    batch_dict.pop(key, None)
                if 'actions' not in batch_dict and 'actions_last_step' in batch_dict:
                    batch_dict['actions'] = batch_dict.pop('actions_last_step')
                else:
                    batch_dict.pop('actions_last_step', None)
                returns = batch_dict.pop('returns')

                finite_mask = torch.isfinite(returns)
                if not finite_mask.any():
                    continue
                if not finite_mask.all():
                    returns = returns[finite_mask]
                    batch_dict = {k: (v[finite_mask] if torch.is_tensor(v) and v.shape[0] == finite_mask.shape[0] else v) for k, v in batch_dict.items()}

                pred_value, logits = model(task_id = task_id, **batch_dict)

                cross_entropy_loss = critic_loss_fn(logits, returns, reduction = 'mean')

                self.accelerate.backward(cross_entropy_loss / grad_accum_steps)
                accum_loss += float(cross_entropy_loss.item())
                accum += 1

                if accum < grad_accum_steps:
                    continue

                self.accelerate.clip_grad_norm_(trainable_params, max_grad_norm)

                last_loss = accum_loss / grad_accum_steps
                loss_history.append(last_loss)
                steps_done += 1
                accum = 0
                accum_loss = 0.

                self.print(f'value loss: {last_loss:.3f}')

                optim.step()
                optim.zero_grad()

                if exists(on_step):
                    on_step(dict(step = steps_done, total_steps = num_train_steps, loss = last_loss))

        self.print('value network training complete')
        return dict(loss = last_loss, steps = steps_done, cancelled = cancelled, loss_history = loss_history)

    def train_policy_network(
        self,
        experience: ReplayBuffer | Dataset,
        num_train_steps: int,
        optim_klass = AdamAtan2,
        task_id: int | None = None,
        advantage_quantile: float | None = None, # fixed quantile override (e.g. 1. for SFT stage)
        batch_size = 8,
        lr = 3e-4,
        weight_decay = 1e-2,
        max_grad_norm = 0.5,
        grad_accum_steps = 1,
        freeze_vlm = False,
        dl_kwargs: dict = dict(),
        optim_kwargs: dict = dict(),
        on_step = None,
        cancel_event = None
    ):
        has_value_expert = self.unwrapped_actor.has_value_expert

        if isinstance(experience, ReplayBuffer):
            joint_field = 'proprio' if ('proprio' in experience.fieldnames and 'internal' not in experience.fieldnames) else 'internal'
            default_fields = ['images', 'text', joint_field, 'actions']
            if 'actions_last_step' in experience.fieldnames:
                default_fields.append('actions_last_step')
            if has_value_expert and 'returns' in experience.fieldnames:
                default_fields.append('returns')
            fields = default(dl_kwargs.get('fields'), default_fields)
            fmap = dict(text = 'token_ids')
            fmap[joint_field] = 'joint_state'
        else:
            fields = default(dl_kwargs.get('fields'), [
                'images',
                'text',
                'internal',
                'actions',
                'actions_last_step'
            ])
            fmap = None

        if not exists(advantage_quantile) and isinstance(experience, ReplayBuffer) and 'advantage_quantiles' in experience.fieldnames:
            fields = [*fields, 'advantage_quantiles']

        dl_call_kwargs = {k: v for k, v in dl_kwargs.items() if k != 'fields'}
        if exists(fmap) and 'fieldname_map' not in dl_call_kwargs:
            dl_call_kwargs['fieldname_map'] = fmap

        dataloader = self.dataloader(
            experience,
            batch_size = batch_size,
            task_id = task_id,
            fields = fields,
            **dl_call_kwargs
        )

        model = self.agent.actor
        model.train()
        grad_accum_steps = max(1, int(grad_accum_steps))

        loss_history = []
        last_loss = 0.
        steps_done = 0
        cancelled = False

        with self._maybe_freeze_vlm(self.unwrapped_actor, freeze_vlm = freeze_vlm) as trainable_params:
            optim = optim_klass(trainable_params, lr = lr, weight_decay = weight_decay, **optim_kwargs)
            dataloader, optim = self.accelerate.prepare(dataloader, optim)
            dl_iter = cycle(dataloader)

            max_attempts = max(num_train_steps * grad_accum_steps * 8, num_train_steps + 16)
            accum = 0
            accum_loss = 0.

            for _ in range(max_attempts):
                if steps_done >= num_train_steps:
                    break
                if exists(cancel_event) and cancel_event.is_set():
                    cancelled = True
                    break

                batch_dict = next(dl_iter)

                for key in ('task_id', 'value', 'advantages', '_indices', 'actions_last_step', 'expert_segment', 'terminated', 'invalidated', 'reward'):
                    batch_dict.pop(key, None)

                returns_t = batch_dict.pop('returns', None)
                if has_value_expert and exists(returns_t) and torch.isfinite(returns_t).all():
                    batch_dict['returns'] = returns_t

                if exists(advantage_quantile):
                    batch_dict['advantage_quantiles'] = advantage_quantile
                elif 'advantage_quantiles' in batch_dict:
                    adv_q = batch_dict['advantage_quantiles']
                    finite_mask = torch.isfinite(adv_q)
                    if not finite_mask.any():
                        continue
                    if not finite_mask.all():
                        batch_dict = {k: (v[finite_mask] if torch.is_tensor(v) and v.shape[0] == finite_mask.shape[0] else v) for k, v in batch_dict.items()}

                loss, *_ = model(task_id = task_id, **batch_dict)

                self.accelerate.backward(loss / grad_accum_steps)
                accum_loss += float(loss.item())
                accum += 1

                if accum < grad_accum_steps:
                    continue

                self.accelerate.clip_grad_norm_(trainable_params, max_grad_norm)

                last_loss = accum_loss / grad_accum_steps
                loss_history.append(last_loss)
                steps_done += 1
                accum = 0
                accum_loss = 0.

                optim.step()
                optim.zero_grad()

                if exists(on_step):
                    on_step(dict(step = steps_done, total_steps = num_train_steps, loss = last_loss))

        self.print('policy network training complete')
        return dict(loss = last_loss, steps = steps_done, cancelled = cancelled, loss_history = loss_history)

    @beartype
    @torch.no_grad()
    def update_buffer_values_(
        self,
        experiences: ReplayBuffer | Dataset,
        batch_size = 16,
        task_id: int | None = None,
        destination_buffer: ReplayBuffer | None = None,
        destination_episode_offset: int = 0,
        episode_ids: list[int] | None = None,
        return_uncertainties: bool = False
    ):
        self.agent.eval()
        critic = self.agent.critic
        unwrapped_critic = self.unwrapped_critic
        device = unwrapped_critic.device

        req_fields, fmap = self._critic_io_fields(experiences, include_returns = False)

        dataloader = self.dataloader(
            experiences,
            batch_size = batch_size,
            task_id = task_id,
            fields = req_fields,
            fieldname_map = fmap,
            return_indices = True,
            exclude_invalidated = False,
            shuffle = False
        )

        dataloader = self.accelerate.prepare(dataloader)

        dest_buffer = default(destination_buffer, experiences if isinstance(experiences, ReplayBuffer) else experiences.replay_buffer)
        allowed_episodes = set(episode_ids) if exists(episode_ids) else None
        ep_std_acc: dict[int, list[float]] = {}

        for batch in dataloader:
            indices = batch.pop('_indices')
            if exists(allowed_episodes):
                keep = [idx for idx, (ep_i, _) in enumerate(indices) if int(ep_i.item()) in allowed_episodes]
                if not keep:
                    continue
                keep_t = torch.tensor(keep, device = indices.device, dtype = torch.long)
                indices = indices[keep_t]
                batch = {k: (v[keep_t] if torch.is_tensor(v) else v) for k, v in batch.items()}

            cur_batch_size = size(indices, '[b] ...')

            batch = tree_map_tensor(batch, lambda t: t.to(device))

            batch['times'] = torch.ones((cur_batch_size,), device = device)

            batch.pop('task_id', None)
            values, logits = critic(task_id = task_id, **batch)

            pred_stds = None
            if return_uncertainties and hasattr(unwrapped_critic, 'to_critic_value') and hasattr(unwrapped_critic.to_critic_value, 'bins'):
                probs = logits.softmax(dim = -1)
                bins = unwrapped_critic.to_critic_value.bins.to(probs)
                variance = ((bins.unsqueeze(0) - values.unsqueeze(-1)).square() * probs).sum(dim = -1).clamp_min(0.)
                pred_stds = variance.sqrt().detach().cpu().tolist()

            for i, (episode_id, timestep_index) in enumerate(indices):

                if exists(destination_buffer):
                    if hasattr(experiences, 'replay_buffer'):
                        relative_episode_idx = torch.searchsorted(experiences.valid_episodes, episode_id.to(experiences.valid_episodes.device))
                        dest_episode_id = destination_episode_offset + relative_episode_idx
                    else:
                        dest_episode_id = destination_episode_offset + episode_id
                else:
                    dest_episode_id = episode_id

                ep_int = int(dest_episode_id.item())
                dest_buffer.data['value'][ep_int, int(timestep_index.item())] = values[i].item()
                if exists(pred_stds):
                    ep_std_acc.setdefault(ep_int, []).append(float(pred_stds[i]))

        dest_buffer.flush()

        if return_uncertainties:
            return {ep_int: float(np.mean(vals)) for ep_int, vals in ep_std_acc.items() if vals}

    @beartype
    def invalidate_(
        self,
        experiences: ReplayBuffer,
        episode_id: int
    ):
        experiences.store_meta_datapoint(
            episode_id,
            name = 'invalidated_episode',
            datapoint = True
        )

    @beartype
    def invalidate_by_value_threshold_(
        self,
        experiences: ReplayBuffer,
        threshold: float,
        task_id = None,
        value_field = 'value',
        value_buffer: ReplayBuffer | None = None,
        value_episode_offset: int = 0
    ):
        assert 'invalidated' in experiences.data

        read_buffer = default(value_buffer, experiences)
        read_episode_offset = value_episode_offset if exists(value_buffer) else 0

        # we need to map the episodes from the source buffer to the value buffer if an offset is provided
        # for now, assume they are 1:1 if no offset, or offset is applied to all

        values = read_buffer.data[value_field]

        if read_episode_offset > 0:
            num_episodes = experiences.num_episodes
            values = values[read_episode_offset:read_episode_offset + num_episodes]

        should_invalidate = values <= threshold

        if exists(task_id):
            is_task = experiences.meta_data['task_id'] == task_id
            should_invalidate = should_invalidate & rearrange(is_task, 'e -> e 1')

        experiences.data['invalidated'][:] = should_invalidate

    @beartype
    def calculate_return_or_advantages_(
        self,
        experiences: ReplayBuffer | Dataset,
        type: Literal['returns', 'advantages', 'returns_and_advantages'] = 'returns_and_advantages',
        gamma = 1.,
        lam = 0.95,
        mode: Literal['pretrain', 'finetune', 'gae', 'mc'] = 'finetune',
        use_accelerated = None,
        destination_buffer: ReplayBuffer | None = None,
        destination_episode_offset: int = 0,
        episode_ids: list[int] | None = None,
        lookahead: int | None = None
    ):

        is_dataset = hasattr(experiences, 'replay_buffer')
        buffer = experiences.replay_buffer if is_dataset else experiences
        dest_buffer = default(destination_buffer, buffer)

        target_episode_ids = (
            episode_ids
            if exists(episode_ids)
            else (experiences.valid_episodes if is_dataset else range(buffer.num_episodes))
        )

        for i, episode_id in enumerate(target_episode_ids):

            episode_len = buffer.episode_lens[episode_id].item()
            if episode_len <= 0:
                continue

            dest_episode_id = destination_episode_offset + i if exists(destination_buffer) else episode_id

            values = dest_buffer.data['value'][dest_episode_id, :episode_len]
            rewards = buffer.data['reward'][episode_id, :episode_len]
            if 'terminated' in buffer.data:
                terminated = buffer.data['terminated'][episode_id, :episode_len].copy()
            else:
                terminated = np.zeros((episode_len,), dtype = bool)

            # extra insurance once moved to batched

            terminated[episode_len - 1] = True

            # todo - continue to reduce complexity for numpy to torch and back and move to lib

            rewards, values, terminated = map(from_numpy, (rewards, values, terminated))

            if type == 'returns' and torch.isnan(values).any():
                values = torch.nan_to_num(values, nan = 0.)

            # get lookahead for task

            resolved_lookahead = -1

            if exists(lookahead):
                resolved_lookahead = lookahead
            elif mode == 'gae':
                resolved_lookahead = -1
            elif mode == 'mc':
                resolved_lookahead = -1
            elif exists(self.config) and 'task_id' in buffer.meta_data:
                task_id = int(buffer.meta_data['task_id'][episode_id])
                if 0 <= task_id < len(self.task_strings):
                    task_str = self.task_strings[task_id]
                    task_config = self.config.tasks[task_str]
                    resolved_lookahead = getattr(task_config, mode).advantage_lookahead

            # calculate advantage depending on lookahead

            has_lookahead = resolved_lookahead > 0 and mode != 'gae'

            advantages, _ = calc_generalized_advantage_estimate(
                rewards = rewards,
                values = values,
                masks = ~terminated,
                gamma = gamma,
                lam = 1. if (has_lookahead or mode == 'mc') else lam,
                use_accelerated = use_accelerated
            )

            # if lookahead is greater than 0, then we need to subtract the discounted future advantage

            if has_lookahead:

                clamped_lookahead = min(resolved_lookahead, size(advantages, '... [t]'))

                gamma_nth_step = gamma ** clamped_lookahead

                future_advantages = F.pad(advantages, (0, clamped_lookahead), value = 0.)[clamped_lookahead:]

                advantages = advantages - gamma_nth_step * future_advantages

            # maybe store advantages

            if type in {'advantages', 'returns_and_advantages'}:
                dest_buffer.data['advantages'][dest_episode_id, :episode_len] = advantages.cpu().numpy()

            # maybe store the returns

            if type in {'returns', 'returns_and_advantages'}:
                dest_buffer.data['returns'][dest_episode_id, :episode_len] = (advantages + values).cpu().numpy()

        dest_buffer.flush()

    @beartype
    def set_advantage_quantiles_(
        self,
        experiences: ReplayBuffer | Dataset,
        num_advantages_sample = 10_000,
        destination_buffer: ReplayBuffer | None = None,
        destination_episode_offset: int = 0
    ):
        is_dataset = hasattr(experiences, 'replay_buffer')
        buffer = experiences.replay_buffer if is_dataset else experiences
        dest_buffer = default(destination_buffer, buffer)

        if is_dataset:
            num_episodes = len(experiences.valid_episodes)
            all_task_ids = from_numpy(buffer.meta_data['task_id'][experiences.valid_episodes])
            episode_lens = from_numpy(buffer.episode_lens[experiences.valid_episodes])
            episode_ids = experiences.valid_episodes
        else:
            num_episodes = buffer.num_episodes
            all_task_ids = from_numpy(buffer.meta_data['task_id'][:num_episodes])
            episode_lens = from_numpy(buffer.episode_lens[:num_episodes])
            episode_ids = arange(num_episodes)

        invalidated_ep = torch.zeros((num_episodes,), dtype = torch.bool)
        for inv_key in ('invalidated_episode', 'invalidated'):
            if inv_key in buffer.meta_data:
                inv_vals = from_numpy(buffer.meta_data[inv_key][episode_ids if is_dataset else slice(0, num_episodes)]).bool()
                invalidated_ep = invalidated_ep | inv_vals

        has_expert_segment = 'expert_segment' in buffer.data
        max_timesteps = buffer.max_timesteps

        for task_id in all_task_ids.unique().tolist():

            task_mask = (all_task_ids == task_id) & (~invalidated_ep)

            if not task_mask.any():
                continue

            task_episode_indices = torch.where(task_mask)[0]
            task_episode_ids = episode_ids[task_mask]

            task_episode_ids = rearrange(task_episode_ids, 'e -> e 1')

            timesteps = arange(max_timesteps)

            indices_mask = einx.less('j, i -> i j', timesteps, episode_lens[task_mask])

            timesteps_broadcast = rearrange(timesteps, 't -> 1 t')

            task_episode_ids_broadcast, timesteps_broadcast = torch.broadcast_tensors(task_episode_ids, timesteps_broadcast)

            indices = stack((task_episode_ids_broadcast, timesteps_broadcast), dim = -1)
            indices = indices[indices_mask]

            # determine destination indices
            if exists(destination_buffer):
                dest_task_episode_ids = destination_episode_offset + task_episode_indices
                dest_task_episode_ids = rearrange(dest_task_episode_ids, 'e -> e 1')
                dest_task_episode_ids_broadcast, _ = torch.broadcast_tensors(dest_task_episode_ids, rearrange(timesteps, 't -> 1 t'))
                dest_indices = stack((dest_task_episode_ids_broadcast, timesteps_broadcast), dim = -1)
                dest_indices = dest_indices[indices_mask]
            else:
                dest_indices = indices

            # maybe sample from all advantages
            total_samples = size(indices, '[b] ...')

            if total_samples == 0:
                continue

            # if destination buffer is used, advantages might be stored there
            read_buffer = dest_buffer if exists(destination_buffer) else buffer
            all_advantages = einx.get_at('[e t], b [2] -> b', read_buffer.data['advantages'], dest_indices)

            finite_mask = torch.isfinite(all_advantages)
            if finite_mask.any():
                valid_dest_indices = dest_indices[finite_mask]
                valid_advantages = all_advantages[finite_mask]

                if valid_advantages.numel() > num_advantages_sample:
                    randperm_indices = torch.randperm(valid_advantages.numel())[:num_advantages_sample]
                    ref_advantages = valid_advantages[randperm_indices]
                else:
                    ref_advantages = valid_advantages

                sorted_advantages = ref_advantages.sort().values
                advantage_quantiles = torch.searchsorted(sorted_advantages, valid_advantages, right = True).float() / sorted_advantages.numel()

                einx.set_at('[e t], b [2], b', dest_buffer.data['advantage_quantiles'], valid_dest_indices, advantage_quantiles)

            # expert intervention segments are pinned to 1.0 (ground-truth optimal advantage)
            if has_expert_segment:
                expert_flags = einx.get_at('[e t], b [2] -> b', buffer.data['expert_segment'], indices).bool()
                if expert_flags.any():
                    expert_dest_indices = dest_indices[expert_flags]
                    ones = torch.ones((expert_dest_indices.shape[0],), dtype = torch.float32)
                    einx.set_at('[e t], b [2], b', dest_buffer.data['advantage_quantiles'], expert_dest_indices, ones)

        # clear quantiles for invalidated episodes so they cannot leak into policy training
        if invalidated_ep.any():
            for rel_idx in torch.where(invalidated_ep)[0].tolist():
                dest_ep = destination_episode_offset + rel_idx if exists(destination_buffer) else int(episode_ids[rel_idx].item())
                dest_buffer.data['advantage_quantiles'][dest_ep] = float('nan')

        dest_buffer.flush()

    @beartype
    def set_expert_segment_(
        self,
        experiences: ReplayBuffer,
        episode_id: int,
        start_timestep: int,
        end_timestep: int,
        value: bool = True
    ):
        assert 'expert_segment' in experiences.data, 'ReplayBuffer must define an `expert_segment` boolean field'
        lo, hi = min(start_timestep, end_timestep), max(start_timestep, end_timestep)
        experiences.data['expert_segment'][episode_id, lo:hi + 1] = bool(value)
        if 'is_expert_intervention' in experiences.meta_data:
            has_any = bool(experiences.data['expert_segment'][episode_id].any())
            experiences.store_meta_datapoint(episode_id, name = 'is_expert_intervention', datapoint = has_any)
        if value and 'advantage_quantiles' in experiences.data:
            experiences.data['advantage_quantiles'][episode_id, lo:hi + 1] = 1.0
        experiences.flush()
        return experiences

    @beartype
    def set_episode_fail_(
        self,
        experiences: ReplayBuffer,
        episode_id,
        timestep = None
    ):

        if not exists(timestep):
            max_len = experiences.episode_lens[episode_id]
            timestep = int(max_len - 1)
        else:
            experiences.episode_lens[episode_id] = timestep + 1

        reward = experiences.store_datapoint(
            episode_id,
            timestep,
            name = 'reward',
            datapoint = self.task_fail_penalty
        )

        experiences.store_meta_datapoint(
            episode_id,
            name = 'fail',
            datapoint = True
        )

        experiences.store_meta_datapoint(
            episode_id,
            name = 'task_completed',
            datapoint = 0
        )

        experiences.store_meta_datapoint(
            episode_id,
            name = 'marked_timestep',
            datapoint = timestep
        )

        return experiences

    @beartype
    def set_episode_success_(
        self,
        experiences: ReplayBuffer,
        episode_id,
        timestep = None
    ):

        if not exists(timestep):
            max_len = experiences.episode_lens[episode_id]
            timestep = int(max_len - 1)
        else:
            experiences.episode_lens[episode_id] = timestep + 1

        reward = experiences.store_datapoint(
            episode_id,
            timestep,
            name = 'reward',
            datapoint = tensor(0)
        )

        experiences.store_meta_datapoint(
            episode_id,
            name = 'fail',
            datapoint = False
        )

        experiences.store_meta_datapoint(
            episode_id,
            name = 'task_completed',
            datapoint = 1
        )

        experiences.store_meta_datapoint(
            episode_id,
            name = 'marked_timestep',
            datapoint = timestep
        )

        return experiences

    @torch.no_grad()
    def gather_experience_from_env(
        self,
        env,
        num_episodes = 1,
        steps = None,
        trajectory_length = 16,
        flow_sampling_steps = 4,
        max_timesteps = 64,
        cond_scale = 1.,
        experience_store_path = None,
        task_id = -1,
        normalize_reward_by_steps = None,
        recap_step = 0, # starts at 0, in which case the logic will be the SFT step, before the proper binary advantage conditioning
        advantage_quantile: float | None = None,
        iter_id: int | None = None,
        batch_prefix: str = 'data',
        **sampling_kwargs

    ) -> ReplayBuffer:

        has_task = task_id >= 0
        normalize_reward_by_steps = default(normalize_reward_by_steps, has_task)

        assert cond_scale >= 0., 'classifier free guidance scaling must be non-negative'

        assert exists(steps) ^ has_task, 'either `steps` or `task_id` must be defined, but not both - each task has its own specified max length for normalizing the rewards'

        self.agent.eval()

        actor = self.unwrapped_actor
        critic = self.unwrapped_critic

        # get the max length of each task from the config
        # also determine the last finetuned actor / critic and load

        if has_task:
            task_str = self.task_strings[task_id]
            task_config = self.config.tasks[task_str]

            if exists(iter_id):
                task_finetune_folder = self._ensure_task_workspace(task_id) / str(iter_id)
                task_finetune_folder.mkdir(exist_ok = True, parents = True)
                if (task_finetune_folder / 'actor.pt').exists() and (task_finetune_folder / 'critic.pt').exists():
                    self.load(task_finetune_folder)
            else:
                task_finetune_folder = self.get_last_task_finetune_folder(task_id)
                self.load(task_finetune_folder)

        # default some task specific config
        # (1) the max episode length per task for normalizing the rewards

        if not exists(steps):
            assert has_task
            steps = task_config.max_episode_length

        # (2) the task workspace path, where data is stored with folder names data.0, data.1, etc. for consecutive rollouts

        if has_task and not exists(experience_store_path):
            if batch_prefix == 'batch':
                from time import time_ns
                experience_store_path = task_finetune_folder / f'data.batch_{time_ns() // 1_000_000}'
                experience_store_path.mkdir(parents = True, exist_ok = True)
            else:
                past_data = [
                    int(file.name.split('.')[-1])
                    for file in task_finetune_folder.glob('data.*/')
                    if file.name.split('.')[-1].isdigit()
                ]

                last_rollout_id = max(past_data) if len(past_data) > 0 else -1
                next_rollout_id = last_rollout_id + 1

                experience_store_path = task_finetune_folder / f'data.{next_rollout_id}'
                experience_store_path.mkdir(parents = True, exist_ok = True)
        elif not has_task:
            experience_store_path = default(experience_store_path, './experiences')

        # create the buffer for storing the data

        experience_buffer = ReplayBuffer(
            experience_store_path,
            max_episodes = num_episodes,
            max_timesteps = steps,
            overwrite = True,
            meta_fields = dict(
                task_id        = ('int', (), -1),
                fail           = 'bool',
                task_completed = ('int', (), -1),
                marked_timestep = ('int', (), -1),
                recap_step     = ('int', (), -1),  # -1 stands for base pretraining dataset
                invalidated_episode = 'bool',
                is_expert_intervention = 'bool',
            ),
            fields = dict(
                images      = ('float', (3, env.num_images, *env.image_shape)),
                text        = ('int', (env.max_text_len,)),
                internal    = ('float', (env.joint_dim,)),
                reward      = 'float',
                actions     = ('float', (trajectory_length, actor.dim_action_input)),
                actions_last_step = ('float', (trajectory_length, actor.dim_action_input)),
                terminated  = 'bool',
                invalidated = 'bool',
                expert_segment = 'bool',
            )
        )

        # execute rollouts in env

        actor_device = actor.device
        effective_sampling_kwargs = dict(sampling_kwargs)
        if 'qgf_scale' in effective_sampling_kwargs and (not actor.has_value_expert or not effective_sampling_kwargs['qgf_scale']):
            effective_sampling_kwargs.pop('qgf_scale', None)

        for _ in range(num_episodes):

            states = env.reset()

            actions_last_step = torch.zeros((trajectory_length, actor.dim_action_input), device = torch.device('cpu'))

            one_episode_kwargs = dict()
            if exists(task_id):
                one_episode_kwargs['task_id'] = tensor(task_id)
            if exists(recap_step):
                one_episode_kwargs['recap_step'] = tensor(recap_step)

            with experience_buffer.one_episode(**one_episode_kwargs):

                for _ in range(steps):

                    device_states = to_device(states, actor_device)
                    sampled_actions, _ = temp_batch_dim(actor)(
                        *device_states,
                        trajectory_length = trajectory_length,
                        steps = flow_sampling_steps,
                        critic = critic,
                        actions_last_step = actions_last_step.to(actor_device),
                        cond_scale = cond_scale,
                        task_id = task_id,
                        advantage_quantiles = default(advantage_quantile, self.inference_advantage_quantile),
                        **effective_sampling_kwargs
                    )

                    next_states, reward, truncated, terminated = env.step(sampled_actions.cpu())

                    images, text, internal, reward, terminated, actions = to_device([*states, reward, terminated, sampled_actions], torch.device('cpu'))

                    states = next_states

                    if normalize_reward_by_steps:
                        reward /= steps # normalize reward by the max task length defined in the config

                    experience_buffer.store(
                        images = images,
                        text = text,
                        internal = internal,
                        reward = reward,
                        actions = actions,
                        actions_last_step = actions_last_step,
                        terminated = bool(terminated.item()) if torch.is_tensor(terminated) else bool(terminated)
                    )

                    actions_last_step = actions

                    if truncated or terminated:
                        break

        self.accelerate.wait_for_everyone()

        return experience_buffer

    def create_labeller_app(
        self,
        env = None,
        **kwargs
    ):
        from pi_zero_pytorch.labeller.app import create_app
        return create_app(recap = self, env = env, **kwargs)

    def serve_labeller(
        self,
        env = None,
        host: str = '0.0.0.0',
        port: int = 8000,
        **kwargs
    ):
        from pi_zero_pytorch.labeller.main import launch_server
        launch_server(recap = self, env = env, host = host, port = port, **kwargs)

# fun

π0 = PiZero
