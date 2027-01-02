from functools import partial
from shutil import rmtree

import pytest
param = pytest.mark.parametrize

import torch
from pi_zero_pytorch import π0, ReplayBuffer, JoinedReplayDataset
from einops import repeat, rearrange, einsum
from torch_einops_utils.shape import assert_shape, size
from pi_zero_pytorch.pi_zero import VALUE_ATTN_RULES
from pi_zero_pytorch.attend import (
    StopGradMask,
    attend,
    create_pizero_attn_mask,
    create_pizero_dense_attn_mask,
    create_pizero_flex_attn_fn,
    max_neg_value,
    pizero_attend
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@param('pi05', (False, True))
@param('only_vlm', (True, False))
@param('inpaint_with_frozen_actions', (False, True))
@param('action_dit_norm_all_linears', (False, True))
@param('task_status_loss', (False, True))
@param('advantage_condition', (False, True))
@param('model_predict_output', ('flow', 'clean'))
@param('kv_heads', (None, 2))
def test_pi_zero_with_vit(
    pi05: bool,
    only_vlm: bool,
    inpaint_with_frozen_actions: bool,
    action_dit_norm_all_linears: bool,
    task_status_loss: bool,
    advantage_condition,
    model_predict_output,
    kv_heads,
):
    from vit_pytorch import ViT
    from vit_pytorch.extractor import Extractor

    v = ViT(
        image_size = 128,
        patch_size = 32,
        num_classes = 1000,
        dim = 32,
        depth = 1,
        heads = 4,
        dim_head = 8,
        mlp_dim = 32,
        dropout = 0.1,
        emb_dropout = 0.1
    ).to(device)

    v = Extractor(v, return_embeddings_only = True)

    model = π0(
        dim = 32,
        vit = v,
        vit_dim = 32,
        depth = 1,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 256,
        kv_heads = kv_heads,
        advantage_cond = advantage_condition,
        sample_soft_mask_lens = (2, 1, 29),
        action_dit_norm_all_linears = action_dit_norm_all_linears,
        model_predict_output = model_predict_output,
        predict_discretized_action_aux_loss = False,
        pi05 = pi05
    ).to(device)

    images = torch.randn(2, 3, 2, 128, 128)
    commands = torch.randint(0, 256, (2, 16))

    if only_vlm:
        vlm_logits = model.forward_only_vision_language(images, commands)
        assert vlm_logits.ndim == 3
        return

    joint_state = torch.randn(2, 12)
    actions = torch.randn(2, 32, 6)

    # advantage conditioning

    advantage_quantiles = torch.rand((2,)) if advantage_condition else None

    # task status

    task_status = torch.randint(0, 3, (2,)) if task_status_loss else None

    loss, _ = model(images, commands, joint_state, actions, task_status = task_status, advantage_quantiles = advantage_quantiles)
    loss.backward()

    # maybe inpaint

    frozen_actions = None
    if inpaint_with_frozen_actions:
        frozen_actions = actions[:, -3:]

    # after much training

    inference_advantage_quantile = 0.9 if advantage_condition else None

    sampled_actions = model(images, commands, joint_state, trajectory_length = 32, frozen_actions = frozen_actions, advantage_quantiles = inference_advantage_quantile, return_frozen_actions_with_sampled = True) # (1, 32, 6)

    assert_shape(sampled_actions, 'b na da', b = 2, na = 32, da = 6)

@param('num_latent_genes', (1, 16))
@param('model_predict_output', ('flow', 'clean'))
@param('use_spo', (False, True))
@param('use_asymmetric_spo', (False, True))
@param('action_magnitude_penalty', (False, True))
def test_flow_policy_optimization(
    num_latent_genes,
    model_predict_output,
    use_spo,
    use_asymmetric_spo,
    action_magnitude_penalty
):

    from vit_pytorch import ViT
    from vit_pytorch.extractor import Extractor

    from pi_zero_pytorch.pi_zero import (
        Agent,
        EFPO,
    )

    from pi_zero_pytorch.mock import Env

    v = ViT(
        image_size = 256,
        patch_size = 32,
        num_classes = 1000,
        dim = 32,
        depth = 1,
        heads = 2,
        dim_head = 8,
        mlp_dim = 16,
        dropout = 0.1,
        emb_dropout = 0.1
    )

    v = Extractor(v, return_embeddings_only = True)

    model = π0(
        dim = 32,
        vit = v,
        vit_dim = 32,
        depth = 1,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 1024,
        model_predict_output = model_predict_output,
        use_spo = use_spo,
        use_asymmetric_spo = use_asymmetric_spo
    ).to(device)

    images = torch.randn(2, 3, 2, 256, 256)
    commands = torch.randint(0, 1024, (2, 32))

    joint_state = torch.randn(2, 12)
    actions = torch.randn(2, 32, 6)

    loss, _ = model(images, commands, joint_state, actions)
    loss.backward()

    # agent

    agent = Agent(
        model,
        num_latent_genes = num_latent_genes
    )

    mock_env = Env((256, 256), 2, 1024, 32, 12)

    action_penalty_thresholds = None

    if action_magnitude_penalty:
        action_penalty_thresholds = [1.] * 6 # for the 6 actions

    epo = EFPO(
        agent,
        cpu = True,
        action_penalty_thresholds = action_penalty_thresholds,
        action_penalty_weight = 1e-1
    )

    memories = epo.gather_experience_from_env(mock_env, steps = 4)

    epo.learn_agent(memories, batch_size = 2)

def test_evo_strat():
    from x_evolution import EvoStrategy

    from vit_pytorch import ViT
    from vit_pytorch.extractor import Extractor

    from pi_zero_pytorch.pi_zero import (
        Agent
    )

    from pi_zero_pytorch.mock import Env

    v = ViT(
        image_size = 256,
        patch_size = 32,
        num_classes = 1000,
        dim = 32,
        depth = 1,
        heads = 2,
        dim_head = 8,
        mlp_dim = 16,
        dropout = 0.1,
        emb_dropout = 0.1
    )

    v = Extractor(v, return_embeddings_only = True)

    model = π0(
        dim = 32,
        vit = v,
        vit_dim = 32,
        depth = 1,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 1024,
    ).to(device)

    # for parallelism
    # $ accelerate config
    # $ accelerate launch <evolve.py>

    model.evolve(
        environment = lambda noised_model: torch.randint(0, int(1e6), ()), # some simulation
        noise_population_size = 4,
        num_generations = 1,
        params_to_optimize = None
    )

@param('pi05', (False, True))
@param('advantage_cond', (False, True))
def test_cached_state_flow_matches_full_forward(pi05, advantage_cond):
    torch.manual_seed(0)

    model = π0(
        dim = 32,
        depth = 2,
        dim_head = 8,
        heads = 4,
        dim_action_input = 4,
        dim_joint_state = 6,
        num_tokens = 64,
        pi05 = pi05,
        advantage_cond = advantage_cond
    )

    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)

    model.eval()

    images = torch.randn(2, 5, 32)
    tokens = torch.randint(1, 64, (2, 8))
    joint = torch.randn(2, 6)
    actions = torch.randn(2, 6, 4)
    times = torch.full((2,), 0.6)
    adv_kwargs = dict(advantage_quantiles = 0.9) if advantage_cond else dict()

    with torch.no_grad():
        _, cache = model(images, tokens, joint, actions, times = torch.zeros(2), return_actions_flow = True, return_state_keys_values = True, **adv_kwargs)

        full = model(images, tokens, joint, actions, times = times, return_actions_flow = True, **adv_kwargs)
        cached, _ = model(images, tokens, joint, actions, times = times, return_actions_flow = True, cached_state_keys_values = cache, return_state_keys_values = True, **adv_kwargs)

    assert torch.allclose(full, cached, atol = 1e-5)

def test_pizero_attn_mask_and_cached_knowledge_insulation():
    batch, seq_len, prefix_len, heads, dim = 2, 12, 6, 2, 8

    mask = torch.ones(batch, seq_len, dtype = torch.bool)
    mask[1, 3] = False

    ar_mask = torch.zeros(batch, seq_len, dtype = torch.int)
    ar_mask[:, (prefix_len + 1, prefix_len + 3)] = 1

    # flex mask_fn matches dense mask with and without blockwise ar_mask segments

    b_idx = rearrange(torch.arange(batch), 'b -> b 1 1 1')
    q_idx = rearrange(torch.arange(seq_len), 'i -> 1 1 i 1')
    k_idx = rearrange(torch.arange(seq_len), 'j -> 1 1 1 j')

    for maybe_ar_mask in (None, ar_mask):
        dense = create_pizero_dense_attn_mask(
            seq_len,
            prefix_len,
            mask = mask,
            ar_mask = maybe_ar_mask,
            prefix_bidirectional_length = 2,
            discretized_action_length = 2
        )

        mask_fn = create_pizero_attn_mask(
            prefix_len,
            mask = mask,
            prefix_bidirectional_length = 2,
            discretized_action_length = 2,
            ar_mask = maybe_ar_mask
        )

        assert torch.equal(mask_fn(b_idx, 0, q_idx, k_idx), dense)

        cached_dense = create_pizero_dense_attn_mask(
            seq_len,
            prefix_len,
            mask = mask,
            ar_mask = maybe_ar_mask,
            prefix_bidirectional_length = 2,
            discretized_action_length = 2,
            q_offset = prefix_len
        )

        assert torch.equal(cached_dense, dense[..., prefix_len:, :])

    assert create_pizero_dense_attn_mask(seq_len, prefix_len).shape == (1, 1, seq_len, seq_len)

    # cached pizero_attend with knowledge_insulate stops grads into cached prefix k/v

    action_len = seq_len - prefix_len
    q = torch.randn(batch, heads, action_len, dim, requires_grad = True)
    k = torch.randn(batch, heads, seq_len, dim, requires_grad = True)
    v = torch.randn(batch, heads, seq_len, dim, requires_grad = True)

    out = pizero_attend(
        q, k, v,
        scale = dim ** -0.5,
        prefix_len = prefix_len,
        mask = mask,
        ar_mask = ar_mask,
        knowledge_insulate = True
    )
    out.square().sum().backward()

    assert k.grad[:, :, :prefix_len].abs().max() == 0
    assert v.grad[:, :, :prefix_len].abs().max() == 0
    assert k.grad[:, :, prefix_len:].abs().sum() > 0
    assert v.grad[:, :, prefix_len:].abs().sum() > 0

def test_binned_value_targets_follow_the_value():
    from pi_zero_pytorch.pi_zero import BinnedValueLayer

    value_layer = BinnedValueLayer(dim = 4, min_value = -1., max_value = 0., num_bins = 5)

    values = torch.tensor([-1., -0.75, -0.5, -0.25, 0.])

    assert (value_layer.value_to_prob(values).argmax(dim = -1) == torch.arange(5)).all()
    assert (value_layer.value_to_prob(values, hard = True).argmax(dim = -1) == torch.arange(5)).all()

    logits = torch.randn(5, 5)
    loss_true = value_layer.loss_fn(logits, values)
    loss_const = value_layer.loss_fn(logits, torch.full((5,), -1.))
    loss_soft = value_layer.loss_fn(logits, values, hard_discretized_target = False)

    assert not torch.allclose(loss_true, loss_const)
    assert not torch.allclose(loss_true, loss_soft)

    grad_values = torch.tensor([-0.6, -0.2], requires_grad = True)
    (value_layer.value_to_prob(grad_values, hard = True) * torch.arange(5)).sum().backward()
    assert grad_values.grad.abs().sum() > 0

    # distributional projection, cdf, and quantile sampling

    from pi_zero_pytorch import sample_advantage_quantile

    next_probs = torch.tensor([
        [0.0, 0.2, 0.5, 0.3, 0.0],
        [0.1, 0.1, 0.2, 0.3, 0.3]
    ])
    rewards = torch.tensor([-0.15, -0.5])
    dones = torch.tensor([False, True])

    projected = value_layer.project_distribution(rewards, next_probs = next_probs, dones = dones, gamma = 0.8)

    assert torch.allclose(projected.sum(dim = -1), torch.ones(2), atol = 1e-6)
    assert torch.allclose((projected[0] * value_layer.bins).sum(), rewards[0] + 0.8 * (next_probs[0] * value_layer.bins).sum(), atol = 1e-5)
    assert torch.allclose(projected[1], torch.tensor([0., 0., 1., 0., 0.]), atol = 1e-6)

    scalar_targets = torch.tensor([-1., -0.625, 0.])
    scalar_proj = value_layer.project_distribution(scalar_targets)
    assert torch.allclose((scalar_proj * value_layer.bins).sum(dim = -1), scalar_targets, atol = 1e-6)

    cdf_layer = BinnedValueLayer(dim = 4, min_value = -1., max_value = 0., num_bins = 3)
    probs = torch.tensor([[0.2, 0.5, 0.3]]).expand(7, 3)
    queries = torch.tensor([-2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0])
    expected_cdf = torch.tensor([0.0, 0.0, 0.2, 0.45, 0.7, 0.85, 1.0])

    assert torch.allclose(cdf_layer.cdf(probs, queries, is_logits = False), expected_cdf, atol = 1e-6)

    torch.manual_seed(0)
    samples = torch.rand(200_000)
    sampled_q, weights = sample_advantage_quantile(samples, dropout_prob = 0.1)

    bc = sampled_q == 0.
    band = (sampled_q - 0.8).abs() <= 0.02

    assert abs(((samples[bc] * weights[bc]).sum() / weights[bc].sum()).item() - 0.5) < 0.02
    assert abs(((samples[band] * weights[band]).sum() / weights[band].sum()).item() - 0.9) < 0.02

def test_fpo_policy_loss_gradient_and_noised_actions(monkeypatch):
    from copy import deepcopy
    import torch.nn.functional as F

    torch.manual_seed(0)

    model = π0(
        dim = 32,
        depth = 2,
        dim_head = 8,
        heads = 4,
        dim_action_input = 4,
        dim_joint_state = 6,
        num_tokens = 64
    )
    old_actor = deepcopy(model)

    images = torch.randn(2, 5, 32)
    tokens = torch.randint(1, 64, (2, 8))
    joint = torch.randn(2, 6)
    actions = torch.randn(2, 6, 4)
    advantages = torch.tensor([1., -1.])

    seen_actions = []
    flow_losses = []

    orig_forward = model.forward

    def record_forward(*args, **kwargs):
        seen_actions.append((kwargs['actions'].detach(), kwargs['times'].detach()))
        return orig_forward(*args, **kwargs)

    def record_loss(pred, target, reduction = 'none'):
        loss = F.huber_loss(pred, target, reduction = reduction)
        flow_losses.append((loss, target.detach()))
        return loss

    monkeypatch.setattr(model, 'forward', record_forward)

    loss = model.forward_for_policy_loss(
        images,
        tokens,
        joint,
        actions,
        old_actor = old_actor,
        advantages = advantages,
        num_monte_carlo = 1,
        fpo_loss_fn = record_loss,
        reflow_weight = 0.
    )

    (flow_loss, target_flow), _ = flow_losses
    noised_actions, times = seen_actions[0]

    noise = actions - target_flow
    assert torch.allclose(noised_actions, noise.lerp(actions, rearrange(times, 'b -> b 1 1')), atol = 1e-6)

    params = [p for p in model.parameters() if p.requires_grad]
    normed_advantages = F.layer_norm(advantages, advantages.shape, eps = 1e-5)
    weighted_loss = (rearrange(normed_advantages, 'b -> b 1 1') * flow_loss).sum(dim = -1).mean()

    policy_grads = torch.autograd.grad(loss, params, retain_graph = True, allow_unused = True)
    expected_grads = torch.autograd.grad(weighted_loss, params, allow_unused = True)

    assert any(g is not None for g in policy_grads)

    for policy_grad, expected_grad in zip(policy_grads, expected_grads):
        assert (policy_grad is None) == (expected_grad is None)
        if policy_grad is not None:
            assert torch.allclose(policy_grad, expected_grad, atol = 1e-6)

@param('pi05', (False, True))
@param('knowledge_insulate', (False, True))
@param('has_value_expert', (False, True))
def test_explorative_modeling(pi05, knowledge_insulate, has_value_expert):
    torch.manual_seed(0)

    model = π0(
        dim = 32,
        depth = 2,
        dim_head = 8,
        heads = 4,
        dim_action_input = 4,
        dim_joint_state = 6,
        dim_internal_state = 10,
        num_tokens = 64,
        pi05 = pi05,
        has_value_expert = has_value_expert,
        xm_candidates = 4
    )

    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)

    images = torch.randn(2, 5, 32)
    tokens = torch.randint(1, 64, (2, 8))
    joint = torch.randn(2, 6)
    actions = torch.randn(2, 6, 4)
    internal = torch.randn(2, 3, 10)
    times = torch.full((2,), 0.4)
    noises = torch.randn(2, 4, 6, 4)

    extra = dict(returns = torch.tensor([-0.2, -0.8]), advantage_quantiles = torch.tensor([0.2, 0.9])) if has_value_expert else dict()
    if has_value_expert:
        model.eval()

    # cached-vlm forward xm (1x vlm + 3x action expert) matches 4 full passes + winner-take-all min

    loss_xm, breakdown_xm = model(
        images, tokens, joint, actions,
        times = times,
        noise = noises,
        internal_state_tokens = internal,
        knowledge_insulate = knowledge_insulate,
        **extra
    )
    flow_xm = breakdown_xm[2]

    ref_flows = []

    for k in range(4):
        _, breakdown_k = model(
            images, tokens, joint, actions,
            times = times,
            noise = noises[:, k],
            internal_state_tokens = internal,
            xm_candidates = 1,
            knowledge_insulate = knowledge_insulate,
            return_unreduced_loss = True,
            **extra
        )
        lang_ref, _, flow_k = breakdown_k[:3]
        val_ref = (breakdown_k[3] + breakdown_k[4]) if has_value_expert else None
        ref_flows.append(flow_k)

    flow_ref = torch.stack(ref_flows, dim = 1).amin(dim = -1).mean()
    loss_ref = lang_ref.mean() + flow_ref + (val_ref.mean() if has_value_expert else 0.)

    assert torch.allclose(flow_xm, flow_ref, atol = 1e-5)
    assert torch.allclose(loss_xm, loss_ref, atol = 1e-5)

    params = [p for p in model.parameters() if p.requires_grad]
    grads_xm = torch.autograd.grad(loss_xm, params, allow_unused = True)
    grads_ref = torch.autograd.grad(loss_ref, params, allow_unused = True)

    assert any(g is not None for g in grads_xm)

    for g_xm, g_ref in zip(grads_xm, grads_ref):
        assert (g_xm is None) == (g_ref is None)
        if g_xm is not None:
            assert torch.allclose(g_xm, g_ref, atol = 1e-4, rtol = 1e-4)

@param('xm_temperature', (None, 0.05, 0.))
def test_fpo_refpo_flow_dppo_and_xm(xm_temperature):
    from copy import deepcopy

    torch.manual_seed(0)

    model = π0(
        dim = 32,
        depth = 2,
        dim_head = 8,
        heads = 4,
        dim_action_input = 4,
        dim_joint_state = 6,
        num_tokens = 64
    )
    old_actor = deepcopy(model)

    images = torch.randn(2, 5, 32)
    tokens = torch.randint(1, 64, (2, 8))
    joint = torch.randn(2, 6)
    actions = torch.randn(2, 6, 4)
    advantages = torch.tensor([1., -1.])

    # antithetic probes (+z, -z) with shared timesteps + precomputed old velocities (refpo alg 1)

    times, noise, old_pred_flow = old_actor.compute_old_flow(
        images, tokens, joint, actions,
        num_monte_carlo = 4
    )

    assert torch.allclose(times[:, :2], times[:, 2:])
    assert torch.allclose(noise[:, :2], -noise[:, 2:])

    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)

    loss_precomputed = model.forward_for_policy_loss(
        images, tokens, joint, actions,
        advantages = advantages,
        times = times,
        noise = noise,
        old_pred_flow = old_pred_flow,
        xm_temperature = xm_temperature
    )

    loss_old_actor = model.forward_for_policy_loss(
        images, tokens, joint, actions,
        old_actor = old_actor,
        advantages = advantages,
        times = times,
        noise = noise,
        xm_temperature = xm_temperature
    )

    assert torch.allclose(loss_precomputed, loss_old_actor, atol = 1e-5)

    loss_precomputed.backward()

def test_soft_mask():
    from pi_zero_pytorch.pi_zero import create_soft_inpaint_mask

    soft_mask = create_soft_inpaint_mask(24, 5, 5)

    assert (soft_mask[:5] == 1.).all() and (soft_mask[-5:] == 0.).all()
    assert ((soft_mask[5:-5] > 0.) & (soft_mask[5:-5] < 1.)).all()

def test_self_contained_rtc_guidance():
    from pi_zero_pytorch import RTCGuidance

    model = π0(
        dim = 64,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 100,
        action_dit_norm_all_linears = True
    )

    vision = torch.randn(1, 32, 64)
    commands = torch.randint(0, 100, (1, 32))
    joint_state = torch.randn(1, 12)
    times = torch.rand(1,)
    actions = torch.randn(1, 32, 6)

    rtc_guidance = RTCGuidance()

    model_forward_with_guidance = rtc_guidance.with_model_and_frozen_actions(
        model,
        frozen_actions = actions,
        soft_mask = (24, 3, 5),
        input_time_arg_name = 'times',
        input_noised_actions_arg_name = 'actions',
        add_guidance_to_flow = True
    )

    flow_with_guidance = model_forward_with_guidance(vision, commands, joint_state, actions, times = times, return_actions_flow = True)

    assert flow_with_guidance.shape == actions.shape

@param('pi05', (False, True))
def test_rtc_guidance_in_sampling_goes_through_the_network(pi05):
    torch.manual_seed(0)

    model = π0(
        dim = 32,
        depth = 2,
        dim_head = 8,
        heads = 4,
        dim_action_input = 4,
        dim_joint_state = 6,
        num_tokens = 64,
        pi05 = pi05,
        sample_soft_mask_lens = (2, 1, 3),
        odeint_kwargs = dict(method = 'euler')
    )

    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)

    images = torch.randn(2, 5, 32)
    tokens = torch.randint(1, 64, (2, 8))
    joint = torch.randn(2, 6)
    frozen = torch.ones(2, 2, 4)

    seen = []

    def record(_, inputs, guidance):
        noise_actions, _, frozen_actions, times, soft_mask = inputs
        seen.append((noise_actions.detach().clone(), frozen_actions, times, soft_mask, guidance.detach()))

    handle = model.rtc_guidance.register_forward_hook(record)

    try:
        with torch.no_grad():
            sampled = model.sample_actions(images, tokens, joint, trajectory_length = 6, steps = 4, frozen_actions = frozen, show_pbar = False)
    finally:
        handle.remove()

    assert not sampled.requires_grad

    noised, frozen_padded, times, soft_mask, guidance = seen[1]

    noised = noised.clone().requires_grad_()
    flow = model(images, tokens, joint, noised, times = times, return_actions_flow = True)
    pred_actions = noised + flow * (1. - times)
    expected = model.rtc_guidance(noised, pred_actions, frozen_padded, times, soft_mask)

    assert torch.allclose(guidance, expected, atol = 1e-5)

@param('critic_use_discrete_bins', (False, True))
@param('value_clip', (False, True))
def test_value(
    critic_use_discrete_bins,
    value_clip
):

    model = π0(
        dim = 64,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 100,
        is_critic = True,
        critic_use_discrete_bins = critic_use_discrete_bins
    )

    vision = torch.randn(1, 32, 64)
    commands = torch.randint(0, 100, (1, 32))
    joint_state = torch.randn(1, 12)
    times = torch.rand(1,)
    actions = torch.randn(1, 32, 6)

    values, logits = model(vision, commands, joint_state, actions, times = times, return_actions_flow = True)

    assert values.shape == (1,)
    assert logits.shape == (1, 50)

    loss = model.forward_for_critic_loss(vision, commands, joint_state, actions, old_values = values, advantages = values, value_clip = value_clip)

    assert loss.numel() == 1

@param('manual_training', (False, True))
def test_pi_zero_six(
    manual_training
):
    from pi_zero_pytorch import π0, PiZeroSix

    from vit_pytorch import ViT
    from vit_pytorch.extractor import Extractor

    v = ViT(
        image_size = 256,
        patch_size = 32,
        num_classes = 1000,
        dim = 32,
        depth = 1,
        heads = 16,
        dim_head = 16,
        mlp_dim = 64,
        dropout = 0.1,
        emb_dropout = 0.1
    )

    v = Extractor(v, return_embeddings_only = True)

    model = π0(
        vit = v,
        vit_dim = 32,
        dim = 64,
        depth = 1,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 100,
        advantage_cond = True,
        num_tasks = 10
    )

    # you'll want to supply your own environment

    from pi_zero_pytorch.mock import Env
    mock_env = Env((256, 256), 2, 100, 32, 12)

    # pass your agent and environment to PiZeroSix for learning to be orchestrated

    pi_zero_six = PiZeroSix(model, cpu = True)

    # gather experiences from environment

    experience = pi_zero_six.gather_experience_from_env(mock_env, num_episodes = 3, steps = 4)

    # meta buffer

    meta_buffer = ReplayBuffer(
        './meta',
        max_episodes = 3,
        max_timesteps = 4,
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

    # initialize meta task ids
    meta_buffer.meta_data['task_id'][:] = -1

    # update buffer values and calculate returns in meta buffer
    pi_zero_six.update_buffer_values_(experience, destination_buffer = meta_buffer)
    pi_zero_six.calculate_return_or_advantages_(experience, destination_buffer = meta_buffer)

    # labeling

    pi_zero_six.set_episode_fail_(experience, episode_id = 1)
    pi_zero_six.set_episode_success_(experience, episode_id = 2)
    pi_zero_six.invalidate_(experience, 1)

    pi_zero_six.invalidate_by_value_threshold_(experience, -100., value_buffer = meta_buffer)

    # joined dataset for training

    joined_dataset = JoinedReplayDataset([pi_zero_six.dataset(experience)], meta_buffer)

    if manual_training:
        # now learn from the experience

        for batch in pi_zero_six.dataloader(joined_dataset):
            loss, *_ = model(**batch)
            loss.backward()
    else:
        pi_zero_six.train_value_network(joined_dataset, num_train_steps = 2)

    pi_zero_six.update_buffer_values_(experience, destination_buffer = meta_buffer)
    pi_zero_six.calculate_return_or_advantages_(experience, destination_buffer = meta_buffer)
    pi_zero_six.set_advantage_quantiles_(meta_buffer)

    pi_zero_six.train_policy_network(joined_dataset, num_train_steps = 2)

@param('mode,lookahead,expected', [
    ('pretrain', None, [0.25, 0.5, 1.]),  # configured full episode
    ('finetune', -1, [0.25, 0.5, 1.]),
    ('mc', None, [0.25, 0.5, 1.]),
    ('gae', None, [0.0625, 0.25, 1.]),
    ('finetune', 1, [0., 0., 1.])
])
def test_recap_return_horizon(tmp_path, mode, lookahead, expected):
    from pi_zero_pytorch import PiZeroSix

    model = π0(
        dim = 16,
        depth = 1,
        dim_head = 8,
        heads = 2,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 100,
        advantage_cond = True
    )
    trainer = PiZeroSix(model, cpu = True, workspace_folder = str(tmp_path / 'workspace'))
    experience = ReplayBuffer(
        tmp_path / 'experience',
        max_episodes = 1,
        max_timesteps = 3,
        fields = dict(value = 'float', reward = 'float', returns = 'float', advantages = 'float'),
        meta_fields = dict(task_id = 'int')
    )
    with experience.one_episode(task_id = torch.tensor(0)):
        for reward in (0., 0., 1.):
            experience.store(value = 0., reward = reward, returns = 0., advantages = 0.)

    trainer.calculate_return_or_advantages_(experience, mode = mode, lookahead = lookahead, gamma = 0.5, lam = 0.5)

    for key in ('returns', 'advantages'):
        assert experience.data[key][0].tolist() == pytest.approx(expected)

def test_invalidate_by_value_threshold_with_task_id(tmp_path):
    from pi_zero_pytorch import PiZeroSix

    model = π0(
        dim = 16,
        depth = 1,
        dim_head = 8,
        heads = 2,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 100,
        advantage_cond = True
    )

    pi_zero_six = PiZeroSix(model, cpu = True)

    experience = ReplayBuffer(
        tmp_path / 'experience',
        max_episodes = 3,
        max_timesteps = 2,
        fields = dict(value = 'float', invalidated = 'bool'),
        meta_fields = dict(task_id = 'int')
    )

    for task_id in (0, 1, 2):
        with experience.one_episode(task_id = torch.tensor(task_id)):
            for value in (-0.9, -0.1):
                experience.store(value = value, invalidated = False)

    # only the low value timestep of the selected task should be invalidated

    for task_id in (0, 1, 2):
        pi_zero_six.invalidate_by_value_threshold_(experience, -0.5, task_id = task_id)

        expected = torch.zeros((3, 2), dtype = torch.bool)
        expected[task_id, 0] = True

        assert torch.from_numpy(experience.data['invalidated'][:]).equal(expected)

@param('model_predict_output', ('flow', 'clean'))
def test_train_time_rtc(model_predict_output):
    from pi_zero_pytorch import π0

    model = π0(
        dim = 64,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 100,
        train_time_rtc = True,
        train_time_rtc_max_delay = 4,
        model_predict_output = model_predict_output
    )

    vision = torch.randn(2, 32, 64)
    commands = torch.randint(0, 100, (2, 32))
    joint_state = torch.randn(2, 12)
    actions = torch.randn(2, 32, 6)

    loss, _ = model(vision, commands, joint_state, actions)
    loss.backward()

    # after much training

    sampled_actions = model(vision, commands, joint_state, frozen_actions = actions[:, -3:], trajectory_length = 32) # (2, 32, 6)

    assert sampled_actions.shape == (2, 32 - 3, 6)
    assert not sampled_actions.requires_grad

@pytest.fixture
def pi_zero_six_workspace():
    from pathlib import Path
    workspace = Path('./test/workspace_pretrain')
    replay_folder = Path('./test/replay_buffer_pretrain')

    if workspace.exists():
        rmtree(workspace, ignore_error = True)

    if replay_folder.exists():
        rmtree(replay_folder, ignore_error = True)

    workspace.mkdir(exist_ok = True, parents = True)
    replay_folder.mkdir(exist_ok = True, parents = True)

    yield workspace, replay_folder

    if workspace.exists():
        rmtree(workspace)

    if replay_folder.exists():
        rmtree(replay_folder)

def test_pi_zero_six_recap(pi_zero_six_workspace):
    from pi_zero_pytorch import PiZeroSix
    from pi_zero_pytorch.mock import create_mock_replay_buffer
    from vit_pytorch import ViT
    from vit_pytorch.extractor import Extractor

    workspace, replay_folder = pi_zero_six_workspace

    # mocks
    v = ViT(
        image_size = 256,
        patch_size = 32,
        num_classes = 1000,
        dim = 32,
        depth = 1,
        heads = 4,
        dim_head = 8,
        mlp_dim = 64
    )

    v = Extractor(v, return_embeddings_only = True)

    model = π0(
        vit = v,
        vit_dim = 32,
        dim = 64, # small dim for speed
        depth = 1,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 1024,
        advantage_cond = True,
        num_tasks = 2
    )

    # mock buffer

    mock_pretrain = create_mock_replay_buffer(
        folder = replay_folder,
        max_episodes = 5,
        max_timesteps = 10,
        num_episodes = 2,
        max_task_id = 1,
        dim_action_input = 6,
        joint_dim = 12
    )

    # pi_zero_six

    pi_zero_six = PiZeroSix(
        model,
        pretrain_data = mock_pretrain,
        cpu = True,
        workspace_folder = str(workspace)
    )

    # run pretrain for generalist

    pi_zero_six.pretrain(
        num_train_steps_actor = 1, # minimum steps
        num_train_steps_critic = 1,
        batch_size = 2
    )

    # check assertions

    assert (workspace / 'pretrained-actor.pt').exists()
    assert (workspace / 'pretrained-critic.pt').exists()

    # sft stage

    task_id = next(iter(pi_zero_six.task_id_name))
    task_name = pi_zero_six.task_id_name[task_id]

    pi_zero_six.sft(
        task_id,
        num_train_steps_actor = 1, # minimum steps
        num_train_steps_critic = 1,
        batch_size = 2
    )

    # assert the finetuned actor critic from step 2 exists

    assert (workspace / task_name / "0" / "actor.pt").exists()
    assert (workspace / task_name / "0" / "critic.pt").exists()

    # rollout (both pure quantile and quantile + cfg)

    from pi_zero_pytorch.mock import Env
    mock_env = Env((256, 256), 2, 1024, 32, 12)

    pi_zero_six.gather_experience_from_env(mock_env, num_episodes = 3, task_id = task_id, cond_scale = 0.)

    # make sure experience is saved

    assert (workspace / task_name / "0" / "data.0").exists()

    # make sure can gather consecutive experiences

    pi_zero_six.gather_experience_from_env(mock_env, num_episodes = 3, task_id = task_id, cond_scale = 1.)

    assert (workspace / task_name / "0" / "data.1").exists()

    # complete one iteration of recap

    pi_zero_six.recap_finetune(
        task_id,
        num_train_steps_actor = 1, # minimum steps
        num_train_steps_critic = 1,
        batch_size = 2
    )

    assert (workspace / task_name / "1" / "actor.pt").exists()

def test_internal_state_parity():
    # 1. Initialize a small PiZero model
    model = π0(
        dim = 128,
        num_tokens = 1000,
        dim_action_input = 8,
        dim_joint_state = 16,
        depth = 2,
        heads = 4,
        dim_head = 32
    )
    model.eval()

    # 2. Dummy inputs
    batch = 1
    # vision tokens: (batch, seq, dim)
    visual_tokens = torch.randn(batch, 1, 64, 128)
    token_ids = torch.randint(0, 100, (batch, 32))
    joint_state = torch.randn(batch, 16)
    actions = torch.randn(batch, 10, 8)
    times = torch.rand(batch)

    # 3. Capture state logits from forward_only_vision_language
    with torch.no_grad():
        logits_vlm = model.forward_only_vision_language(
            images = visual_tokens,
            token_ids = token_ids
        )

    # 4. Capture state logits from full forward
    logits_full = []
    def h_full(m, i, o):
        logits_full.append(o.detach().clone())

    h = model.state_to_logits.register_forward_hook(h_full)

    with torch.no_grad():
        _ = model(
            None, # images is required positional
            visual_tokens = visual_tokens,
            token_ids = token_ids,
            joint_state = joint_state,
            actions = actions,
            times = times
        )
    h.remove()

    logits_full = logits_full[0]

    # 5. Compare (only the language tokens slice, as forward() only computes those)
    # visual_tokens seq len is 1 * 64
    logits_vlm_slice = logits_vlm[:, 64:]

    assert torch.allclose(logits_vlm_slice, logits_full, atol = 1e-3)


def test_pi_zero_unreduced_loss():
    from vit_pytorch import ViT
    from vit_pytorch.extractor import Extractor

    v = ViT(
        image_size = 128,
        patch_size = 32,
        num_classes = 1000,
        dim = 32,
        depth = 1,
        heads = 4,
        dim_head = 8,
        mlp_dim = 32
    ).to(device)

    v = Extractor(v, return_embeddings_only = True)

    batch_size = 4
    model = π0(
        dim = 32,
        vit = v,
        vit_dim = 32,
        depth = 1,
        dim_action_input = 6,
        dim_joint_state = 12,
        num_tokens = 256,
        predict_task_status_head = True
    ).to(device)

    images = torch.randn(batch_size, 3, 2, 128, 128)
    commands = torch.randint(0, 256, (batch_size, 16))
    joint_state = torch.randn(batch_size, 12)
    actions = torch.randn(batch_size, 32, 6)
    times = torch.rand(batch_size)
    noise = torch.randn_like(actions)

    loss_unreduced, breakdown = model(
        images,
        commands,
        joint_state,
        actions,
        times = times,
        noise = noise,
        return_unreduced_loss = True
    )

    assert loss_unreduced.shape == (batch_size,)
    for b in breakdown:
        if isinstance(b, torch.Tensor):
            assert b.shape == (batch_size,)

    loss_reduced, _ = model(
        images,
        commands,
        joint_state,
        actions,
        times = times,
        noise = noise,
        return_unreduced_loss = False
    )

    assert loss_reduced.ndim == 0
    assert torch.allclose(loss_unreduced.mean(), loss_reduced, atol = 1e-4)


class FakeFastTokenizer:
    vocab_size = 16

    def __init__(self, token_ids):
        self.token_ids = torch.tensor(token_ids)

    def __call__(self, actions):
        return [self.token_ids.clone() for _ in range(actions.shape[0])]


@param('has_value_expert', (False, True))
def test_pi_zero_fast_aux_is_isolated(monkeypatch, has_value_expert):
    from transformers import AutoProcessor

    torch.manual_seed(0)

    fast = FakeFastTokenizer([1, 2, 3])
    monkeypatch.setattr(AutoProcessor, 'from_pretrained', staticmethod(lambda *args, **kwargs: fast))

    model = π0(
        dim = 32,
        num_tokens = 64,
        dim_action_input = 4,
        dim_joint_state = 4,
        depth = 1,
        dim_head = 8,
        heads = 4,
        num_action_register_tokens = 2,
        predict_discretized_action_aux_loss = True,
        pi05 = True,
        has_value_expert = has_value_expert
    ).cpu().eval()

    images = torch.randn(2, 3, 32)
    commands = torch.randint(0, 64, (2, 6))
    joint_state = torch.randn(2, 4)
    actions = torch.randn(2, 5, 4)
    noise = torch.randn_like(actions)
    times = torch.full((2,), 0.5)
    value_kwargs = dict(returns = torch.tensor([-0.2, -0.7])) if has_value_expert else dict()

    def losses_for(fast_ids):
        fast.token_ids = torch.tensor(fast_ids)

        _, breakdown = model(
            images,
            commands,
            joint_state,
            actions,
            times = times,
            noise = noise,
            return_language_loss = False,
            return_action_flow_loss = True,
            **value_kwargs
        )

        return breakdown[2], ((breakdown[3] + breakdown[4]) if has_value_expert else None)

    base_flow, base_val = losses_for([1, 2, 3])

    for alt in ([4, 5, 6], [1, 2, 3, 4, 5, 6]):
        alt_flow, alt_val = losses_for(alt)
        assert torch.allclose(base_flow, alt_flow, atol = 1e-5)
        if has_value_expert:
            assert torch.allclose(base_val, alt_val, atol = 1e-5)

    model.predict_discretized_action_aux_loss = False
    no_fast_flow, no_fast_val = losses_for([1, 2, 3])
    assert torch.allclose(base_flow, no_fast_flow, atol = 1e-5)
    if has_value_expert:
        assert torch.allclose(base_val, no_fast_val, atol = 1e-5)

    model.predict_discretized_action_aux_loss = True

    class RaisingFastTokenizer:
        def __call__(self, actions):
            raise AssertionError('FAST tokens should not be built at inference')

    model.discretized_action_tokenizer = RaisingFastTokenizer()

    if has_value_expert:
        def fail_value(*_, **__):
            raise AssertionError('value expert invoked at inference')

        monkeypatch.setattr(model, '_forward_value_expert', fail_value)

    sampled = model(images, commands, joint_state, trajectory_length = 4, steps = 2, show_pbar = False)
    assert_shape(sampled, 'b na da', b = 2, na = 4, da = 4)


def manual_attention(q, k, v, mask, scale):
    sim = einsum(q * scale, k, 'b h i d, b h j d -> b h i j')
    sim = sim.masked_fill(~mask, max_neg_value(sim))
    attn = sim.softmax(dim = -1, dtype = torch.float32).to(sim.dtype)
    return einsum(attn, v, 'b h i j, b h j d -> b h i d')


def reference_attention(q, k, v, mask, scale, prefix_len):
    k_insulated = torch.cat((k[..., :prefix_len, :].detach(), k[..., prefix_len:, :]), dim = -2)
    v_insulated = torch.cat((v[..., :prefix_len, :].detach(), v[..., prefix_len:, :]), dim = -2)

    out = manual_attention(q, k, v, mask, scale)
    out_insulated = manual_attention(q, k_insulated, v_insulated, mask, scale)

    action_rows = torch.zeros(size(q, '... [n] d'), dtype = torch.bool, device = q.device)
    action_rows[prefix_len:] = True

    return torch.where(action_rows.view(1, 1, -1, 1), out_insulated, out)


def test_attend_grad_mask():
    torch.manual_seed(0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch, heads, seq_len, dim, prefix_len = 2, 3, 10, 16, 6
    scale = dim ** -0.5

    mask = torch.ones(batch, seq_len, dtype = torch.bool, device = device)
    mask[1, -1] = False

    ar_mask = torch.zeros(batch, seq_len, dtype = torch.int, device = device)
    ar_mask[:, prefix_len] = 1

    dense_mask = create_pizero_dense_attn_mask(seq_len, prefix_len, mask, ar_mask, 3, 2)

    row_stop = torch.zeros(seq_len, dtype = torch.bool, device = device)
    row_stop[prefix_len:] = True

    col_stop = torch.zeros(seq_len, dtype = torch.bool, device = device)
    col_stop[:prefix_len] = True

    grad_masks = (
        StopGradMask(rows = row_stop, cols = col_stop),
        ~(row_stop[:, None] & col_stop[None, :])
    )

    q0, k0, v0 = (torch.randn(batch, heads, seq_len, dim, device = device) for _ in range(3))

    flex_attn_fn = create_pizero_flex_attn_fn(
        batch, seq_len, prefix_len, mask,
        prefix_bidirectional_length = 3,
        discretized_action_length = 2,
        ar_mask = ar_mask,
        device = device
    ) if torch.cuda.is_available() else None

    backends = (None, flex_attn_fn) if torch.cuda.is_available() else (None,)

    def grads(fn, rows):
        q, k, v = (t.clone().requires_grad_() for t in (q0, k0, v0))
        out = fn(q, k, v)
        out[:, :, rows].square().sum().backward()
        return out, q.grad, k.grad, v.grad

    for grad_mask in grad_masks:
        for flex_fn in backends:
            fn = partial(
                attend,
                scale = scale,
                mask = dense_mask,
                grad_mask_k = grad_mask,
                grad_mask_v = grad_mask,
                flex_attn_fn = flex_fn,
                use_triton = False
            )

            # action loss must not reach state k/v
            out, gq, gk, gv = grads(fn, slice(prefix_len, None))
            ref_out, ref_gq, ref_gk, ref_gv = grads(
                lambda q, k, v: reference_attention(q, k, v, dense_mask, scale, prefix_len),
                slice(prefix_len, None)
            )

            assert gk[:, :, :prefix_len].abs().max() == 0
            assert gv[:, :, :prefix_len].abs().max() == 0
            assert gk[:, :, prefix_len:].abs().sum() > 0
            assert gv[:, :, prefix_len:].abs().sum() > 0

            # state loss must still train state k/v
            _, _, state_gk, state_gv = grads(fn, slice(None, prefix_len))
            assert state_gk[:, :, :prefix_len].abs().sum() > 0
            assert state_gv[:, :, :prefix_len].abs().sum() > 0

            for actual, expected in ((out, ref_out), (gq, ref_gq), (gk, ref_gk), (gv, ref_gv)):
                assert torch.allclose(actual, expected, atol = 1e-4, rtol = 1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = 'triton requires cuda')
@param('dtype', (torch.float32, torch.float16, torch.bfloat16))
@param('dim', (8, 24, 64))
@param('q_offset', (0, 6))
def test_triton_flash_attn_grad_mask(dtype, dim, q_offset):
    pytest.importorskip('triton')

    torch.manual_seed(0)

    batch, heads, kv_len, prefix_len = 2, 3, 18, 10
    q_len = kv_len - q_offset
    scale = dim ** -0.5

    mask = torch.ones(batch, kv_len, dtype = torch.bool, device = 'cuda')
    mask[1, -1] = False
    ar_mask = torch.zeros(batch, kv_len, dtype = torch.int, device = 'cuda')
    ar_mask[:, prefix_len] = 1

    dense_mask = create_pizero_dense_attn_mask(
        kv_len, prefix_len, mask,
        ar_mask = ar_mask,
        prefix_bidirectional_length = 3,
        discretized_action_length = 2,
        q_offset = q_offset,
        device = 'cuda'
    )

    row_stop = torch.arange(q_offset, kv_len, device = 'cuda') >= prefix_len
    col_stop = torch.arange(kv_len, device = 'cuda') < prefix_len
    grad_mask = StopGradMask(rows = row_stop, cols = col_stop)
    grad_mask_q = StopGradMask(rows = ~row_stop, cols = ~col_stop)

    q = torch.randn(batch, heads, q_len, dim, device = 'cuda', dtype = dtype)
    k = torch.randn(batch, heads, kv_len, dim, device = 'cuda', dtype = dtype)
    v = torch.randn(batch, heads, kv_len, dim, device = 'cuda', dtype = dtype)
    do = torch.randn_like(q)

    def grads(use_triton, gmq = None):
        q_, k_, v_ = (t.detach().clone().requires_grad_() for t in (q, k, v))
        out = attend(
            q_, k_, v_,
            scale = scale,
            mask = dense_mask,
            grad_mask_q = gmq,
            grad_mask_k = grad_mask,
            grad_mask_v = grad_mask,
            use_triton = use_triton
        )
        out.backward(do)
        return out, q_.grad, k_.grad, v_.grad

    tol = {torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 5e-2}[dtype]

    for gmq in (None, grad_mask_q):
        torch_out, torch_q, torch_k, torch_v = grads(False, gmq)
        triton_out, triton_q, triton_k, triton_v = grads(True, gmq)
        auto_out, auto_q, auto_k, auto_v = grads(None, gmq)

        for actual, expected in (
            (triton_out, torch_out), (triton_q, torch_q), (triton_k, torch_k), (triton_v, torch_v),
            (auto_out, torch_out), (auto_q, torch_q), (auto_k, torch_k), (auto_v, torch_v)
        ):
            assert torch.allclose(actual.float(), expected.float(), atol = tol, rtol = tol)


def test_value_expert_attn_mask():
    prefix_mask = torch.tensor([
        [True, True, True, True, True],
        [True, True, True, False, True],
    ])
    prefix_len, prefix_bidir = 5, 2

    # [prefix(5), joint(1), action(2), v(1), q(1)]
    seg_ids = torch.tensor([0, 0, 0, 0, 0, 1, 2, 2, 3, 4])
    key_mask = torch.cat((prefix_mask, torch.ones((2, 5), dtype = torch.bool)), dim = -1)

    mask = create_pizero_dense_attn_mask(
        10, prefix_len,
        mask = key_mask,
        prefix_bidirectional_length = prefix_bidir,
        seg_ids = seg_ids,
        seg_rules = VALUE_ATTN_RULES
    )

    assert_shape(mask, 'b 1 i j', b = 2, i = 10, j = 10)

    expected_prefix = create_pizero_dense_attn_mask(
        prefix_len, prefix_len,
        mask = prefix_mask,
        prefix_bidirectional_length = prefix_bidir
    )
    assert torch.equal(mask[:, :, :prefix_len, :prefix_len], expected_prefix)
    assert not mask[:, :, :prefix_len, prefix_len:].any()
    assert torch.equal(mask[:, 0, prefix_len:, :prefix_len], repeat(prefix_mask, 'b k -> b 5 k'))

    expected_suffix = torch.tensor([
        [True,  False, False, False, False], # joint  -> joint
        [True,  True,  True,  False, False], # a0     -> joint, actions
        [True,  True,  True,  False, False], # a1     -> joint, actions
        [True,  False, False, True,  False], # v      -> joint, v
        [True,  True,  True,  False, True],  # q      -> joint, actions, q
    ])
    assert torch.equal(mask[:, 0, prefix_len:, prefix_len:], repeat(expected_suffix, 'i j -> 2 i j'))

    cached_mask = create_pizero_dense_attn_mask(
        10, prefix_len,
        mask = key_mask,
        prefix_bidirectional_length = prefix_bidir,
        seg_ids = seg_ids,
        seg_rules = VALUE_ATTN_RULES,
        q_offset = prefix_len
    )
    assert torch.equal(cached_mask, mask[:, :, prefix_len:, :])

    # v-only and q-only slices match joint mask
    for keep in ([0, 1, 2, 3, 4, 5, 8], [0, 1, 2, 3, 4, 5, 6, 7, 9]):
        sub = create_pizero_dense_attn_mask(
            len(keep), prefix_len,
            mask = key_mask[:, keep],
            prefix_bidirectional_length = prefix_bidir,
            seg_ids = seg_ids[keep],
            seg_rules = VALUE_ATTN_RULES
        )
        assert torch.equal(sub, mask[:, :, keep][:, :, :, keep])


def test_pi1_value_expert_and_qgf(monkeypatch):
    from contextlib import contextmanager

    torch.manual_seed(42)

    config = dict(
        dim = 24,
        depth = 2,
        dim_head = 8,
        heads = 3,
        kv_heads = 1,
        dim_action_input = 2,
        dim_joint_state = 4,
        num_tokens = 16,
        pi05 = True,
        advantage_dropout_prob = 0.2
    )

    model = π0(
        **config,
        has_value_expert = True,
        value_expert_kwargs = dict(num_bins = 11)
    )

    model_plain = π0(**config, advantage_cond = True)
    model_plain.load_state_dict(model.state_dict(), strict = False)

    images = torch.randn(2, 3, 24)
    tokens = torch.randint(1, 16, (2, 5))
    tokens[1, -2:] = -1

    joint = torch.randn(2, 4)
    actions = torch.randn(2, 2, 2)
    other_actions = torch.randn(2, 2, 2) * 5. + 3.
    longer_actions = torch.randn(2, 4, 2)

    # v/q isolation, rotary parity, cached-prefix parity, and plain forward parity

    model.eval()
    model_plain.eval()

    with torch.no_grad():
        v_only = model.forward_value_expert(images, tokens, joint)
        q_only = model.forward_value_expert(images, tokens, joint, actions = actions, compute_v = False)
        vq_1 = model.forward_value_expert(images, tokens, joint, actions = actions)
        vq_2 = model.forward_value_expert(images, tokens, joint, actions = other_actions)
        vq_long = model.forward_value_expert(images, tokens, joint, actions = longer_actions)

        assert v_only.q is None and v_only.quantile is None
        assert q_only.v is None and q_only.quantile is None
        assert torch.allclose(v_only.v_logits, vq_1.v_logits, atol = 1e-5)
        assert torch.allclose(vq_1.v_logits, vq_2.v_logits, atol = 1e-5)
        assert torch.allclose(v_only.v_logits, vq_long.v_logits, atol = 1e-5)
        assert torch.allclose(q_only.q_logits, vq_1.q_logits, atol = 1e-5)
        assert not torch.allclose(vq_1.q_logits, vq_2.q_logits, atol = 1e-4)

        # cached-prefix Q-only parity (exact QGF path)
        prefix_tokens, _, prefix_mask, bidir_len = model.encode_state_prefix(images = images, token_ids = tokens)
        vq_full, _, prefix_kv = model._forward_value_expert(
            joint, prefix_mask,
            prefix_tokens = prefix_tokens,
            prefix_bidirectional_len = bidir_len,
            actions = actions
        )
        q_cached, *_ = model._forward_value_expert(
            joint, prefix_mask,
            cached_prefix_kv = prefix_kv,
            actions = actions,
            compute_v = False,
            compute_q = True
        )
        assert torch.allclose(q_cached.q_logits, vq_full.q_logits, atol = 1e-5)

        parity = dict(
            times = torch.full((2,), 0.4),
            noise = torch.randn_like(actions),
            advantage_quantiles = torch.tensor([0.2, 0.9]),
            return_unreduced_loss = True
        )

        _, (lang_ve, _, flow_ve, _, _) = model(
            images, tokens, joint, actions,
            returns = torch.tensor([-0.2, -0.8]),
            **parity
        )

        _, (lang_plain, _, flow_plain) = model_plain(
            images, tokens, joint, actions,
            **parity
        )

        assert torch.allclose(lang_ve, lang_plain, atol = 1e-5)
        assert torch.allclose(flow_ve, flow_plain, atol = 1e-5)

    # one-way gradient isolation across all layers

    model.train()

    captured = {}
    hook = model.final_value_norm.register_forward_hook(lambda _m, _i, out: captured.update(value_tokens = out))

    joint_req = joint.clone().requires_grad_()
    actions_req = actions.clone().requires_grad_()
    prefix_tokens, _, prefix_mask, bidir_len = model.encode_state_prefix(images = images, token_ids = tokens)
    out, prefix_out, _ = model._forward_value_expert(
        joint_req, prefix_mask,
        prefix_tokens = prefix_tokens,
        prefix_bidirectional_len = bidir_len,
        actions = actions_req
    )
    hook.remove()

    # packed layout: [joint(1), actions(2), v(1), q(1)]
    joint_embed = captured['value_tokens'][:, :1]
    action_embeds = captured['value_tokens'][:, 1:3]

    prefix_grads = torch.autograd.grad(prefix_out.square().sum(), (joint_req, actions_req, model.v_token, model.q_token), allow_unused = True, retain_graph = True)
    joint_grads = torch.autograd.grad(joint_embed.square().sum(), (actions_req, model.v_token, model.q_token), allow_unused = True, retain_graph = True)
    action_grads = torch.autograd.grad(action_embeds.square().sum(), (model.v_token, model.q_token), allow_unused = True, retain_graph = True)
    v_grads = torch.autograd.grad(out.v_logits.square().sum(), (joint_req, actions_req, model.v_token, model.q_token), allow_unused = True, retain_graph = True)
    q_grads = torch.autograd.grad(out.q_logits.square().sum(), (joint_req, actions_req, model.v_token, model.q_token), allow_unused = True)

    forbidden = (*prefix_grads, *joint_grads, *action_grads, v_grads[1], v_grads[3], q_grads[2])
    assert all(g is None or g.abs().max() == 0. for g in forbidden)

    required = (v_grads[0], v_grads[2], q_grads[0], q_grads[1], q_grads[3])
    assert all(g is not None and g.abs().sum() > 0. for g in required)

    # loss selection and skipping unused experts

    @contextmanager
    def forbid(*targets):
        with monkeypatch.context() as m:
            for obj, attr in targets:
                def _raise(*_, name = attr, **__):
                    raise AssertionError(f'{name} should not run')

                m.setattr(obj, attr, _raise)
            yield

    td = dict(
        rewards = torch.tensor([-0.2, -0.4]),
        next_value_probs = v_only.v_logits.softmax(dim = -1).detach(),
        dones = torch.tensor([False, True])
    )

    # neither loss

    with forbid((model, '_forward_value_expert')):
        _, breakdown = model(
            images, tokens, joint, actions,
            advantage_quantiles = torch.tensor([0.2, 0.8]),
            return_value_loss = False,
            return_q_loss = False
        )
        assert len(breakdown) == 3

        model(images, tokens, joint, actions, return_action_flow_loss = False)

        sampled_bc = model(images, tokens, joint, trajectory_length = 2, steps = 3, noise = actions, advantage_quantiles = 0.0, show_pbar = False)
        sampled_p90 = model(images, tokens, joint, trajectory_length = 2, steps = 3, noise = actions, advantage_quantiles = 0.9, show_pbar = False)
        sampled_cfg = model(images, tokens, joint, trajectory_length = 2, steps = 3, noise = actions, advantage_quantiles = 0.9, cond_scale = 1.5, show_pbar = False)

        assert not torch.allclose(sampled_bc, sampled_p90, atol = 1e-4)
        assert not torch.allclose(sampled_p90, sampled_cfg, atol = 1e-4)

    # v-only loss

    model.zero_grad()

    with forbid((model.to_value_actions, 'forward'), (model.to_q, 'forward'), (model.actions_to_pred_flow, 'forward')):
        loss, (_, _, _, v_loss, q_loss) = model(
            images, tokens, joint,
            **td,
            return_action_flow_loss = False,
            return_value_loss = True,
            return_q_loss = False
        )
        loss.backward()

    assert v_loss > 0.
    assert q_loss == 0.
    assert model.to_v.to_pred.weight.grad.abs().sum() > 0.
    assert model.to_q.to_pred.weight.grad is None
    assert model.q_token.grad is None

    # q-only loss

    model.zero_grad()

    with forbid((model.to_v, 'forward'), (model.actions_to_pred_flow, 'forward')):
        loss, (_, _, _, v_loss, q_loss) = model(
            images, tokens, joint, actions,
            **td,
            return_action_flow_loss = False,
            return_value_loss = False,
            return_q_loss = True
        )
        loss.backward()

    assert v_loss == 0.
    assert q_loss > 0.
    assert model.to_q.to_pred.weight.grad.abs().sum() > 0.
    assert model.to_v.to_pred.weight.grad is None
    assert model.v_token.grad is None

    # on-the-fly quantile, frozen value expert

    model.zero_grad()

    loss, _ = model(images, tokens, joint, actions)
    loss.backward()

    assert model.v_token.grad is None
    assert model.q_token.grad is None
    assert model.to_v.to_pred.weight.grad is None
    assert model.layers[0][0].to_value_qkv.weight.grad is None
    assert model.layers[0][0].to_value_qkv.weight.requires_grad

    # both losses + knowledge insulation + critic

    model.zero_grad()

    loss, (_, _, _, v_loss, q_loss) = model(
        images, tokens, joint, actions,
        **td,
        return_language_loss = False,
        knowledge_insulate = True
    )
    loss.backward()

    assert v_loss > 0.
    assert q_loss > 0.
    assert model.to_v.to_pred.weight.grad.abs().sum() > 0.
    assert model.to_q.to_pred.weight.grad.abs().sum() > 0.
    assert model.actions_to_pred_flow.weight.grad.abs().sum() > 0.
    assert model.token_emb.weight.grad is None or model.token_emb.weight.grad.abs().max() == 0.
    assert model.layers[0][0].to_qkv.weight.grad is None or model.layers[0][0].to_qkv.weight.grad.abs().max() == 0.

    critic = model.create_critic()
    assert critic.is_critic
    assert not critic.has_value_expert
    assert not critic.can_advantage_cond

    # freeze_vlm freezes the vlm backbone while keeping action, value expert, and critic trainable

    from pi_zero_pytorch import PiZeroSix

    model.zero_grad()

    with PiZeroSix._maybe_freeze_vlm(None, model, freeze_vlm = True) as trainable:
        assert not model.token_emb.weight.requires_grad
        assert not model.layers[0][0].to_qkv.weight.requires_grad
        assert model.v_token.requires_grad and model.actions_to_pred_flow.weight.requires_grad
        assert model.token_emb.weight not in set(trainable)

        loss, _ = model(images, tokens, joint, actions, returns = torch.tensor([-0.2, -0.8]))
        loss.backward()

    grads = {name: p.grad for name, p in model.named_parameters()}

    for name in (
        'v_token', 'q_token', 'to_v.to_pred.weight', 'to_q.to_pred.weight',
        'to_value_joint_state.weight', 'to_value_actions.weight',
        'layers.0.0.to_value_qkv.weight', 'actions_to_pred_flow.weight',
        'action_register_tokens', 'layers.0.0.actions_q_norm.weight'
    ):
        assert grads[name] is not None and grads[name].abs().sum() > 0., name

    for name in ('token_emb.weight', 'layers.0.0.to_qkv.weight', 'layers.0.1.proj_in.weight', 'final_norm.weight', 'state_to_logits.weight'):
        assert grads[name] is None, name

    assert all(p.requires_grad for p in model.parameters())

    with PiZeroSix._maybe_freeze_vlm(None, critic, freeze_vlm = True) as critic_trainable:
        assert not critic.token_emb.weight.requires_grad
        assert critic.to_critic_value.to_pred.weight.requires_grad
        assert critic.to_critic_value.to_pred.weight in set(critic_trainable)

    assert all(p.requires_grad for p in critic.parameters())

    # bimodal training and one-line QGF

    torch.manual_seed(42)

    optim = torch.optim.AdamW(model.parameters(), lr = 5e-3)

    batch_size = 16
    half = batch_size // 2

    train_images = images[:1].expand(batch_size, -1, -1)
    train_tokens = tokens[:1].expand(batch_size, -1)
    train_joint = joint[:1].expand(batch_size, -1)

    train_actions = torch.cat((
        torch.ones((half, 2, 2)),
        -torch.ones((half, 2, 2))
    ))

    train_returns = torch.cat((
        torch.zeros(half),
        -torch.ones(half)
    ))

    for _ in range(180):
        optim.zero_grad()

        loss, _ = model(
            train_images, train_tokens, train_joint, train_actions,
            returns = train_returns,
            return_language_loss = False,
            knowledge_insulate = True
        )

        loss.backward()
        optim.step()

    model.eval()

    with torch.no_grad():
        eval_actions = torch.cat((
            torch.ones((1, 2, 2)),
            -torch.ones((1, 2, 2))
        ))

        val = model.forward_value_expert(
            train_images[:2], train_tokens[:2], train_joint[:2],
            actions = eval_actions
        )

        assert val.q[0] > val.v[0] > val.q[1]
        assert val.quantile[0] > 0.85
        assert val.quantile[1] < 0.6

        eval_batch = 64
        eval_images, eval_tokens, eval_joint = (t[:1].expand(eval_batch, *t.shape[1:]) for t in (images, tokens, joint))
        noise = torch.randn(eval_batch, 2, 2)

        bc_actions = model(
            eval_images, eval_tokens, eval_joint,
            trajectory_length = 2,
            steps = 6,
            noise = noise,
            advantage_quantiles = 0.0,
            show_pbar = False
        )

        opt_actions = model(
            eval_images, eval_tokens, eval_joint,
            trajectory_length = 2,
            steps = 6,
            noise = noise,
            advantage_quantiles = 0.9,
            show_pbar = False
        )

        assert opt_actions.mean() > bc_actions.mean() + 0.3
        assert opt_actions.mean() > 0.5

        # one-line QGF

        qgf_actions = model(eval_images, eval_tokens, eval_joint, trajectory_length = 2, steps = 6, noise = noise, advantage_quantiles = 0.0, qgf_scale = 5., show_pbar = False)

        q_bc = model.forward_value_expert(eval_images, eval_tokens, eval_joint, actions = bc_actions).q.mean()
        q_qgf = model.forward_value_expert(eval_images, eval_tokens, eval_joint, actions = qgf_actions).q.mean()

        assert qgf_actions.mean() > bc_actions.mean()
        assert q_qgf > q_bc


def test_labeller_advantage_quantiles(tmp_path):
    import asyncio
    import numpy as np
    from pi_zero_pytorch.labeller.state import AppState
    from pi_zero_pytorch.labeller.store import EpisodeStore
    from pi_zero_pytorch.labeller.training import train_policy_network_thread

    buf = ReplayBuffer(
        str(tmp_path),
        max_episodes = 2,
        max_timesteps = 4,
        meta_fields = dict(
            task_id = ('int', (), -1),
            fail = 'bool',
            task_completed = ('int', (), -1),
            marked_timestep = ('int', (), -1),
            invalidated = 'bool',
            recap_step = ('int', (), -1),
            is_expert_intervention = 'bool'
        ),
        fields = dict(
            images = ('uint8', (3, 1, 32, 32)),
            text = ('int', (32,)),
            internal = ('float', (32,)),
            actions = ('float', (16, 6)),
            reward = 'float',
            returns = ('float', (), float('nan')),
            value = ('float', (), float('nan')),
            advantages = ('float', (), float('nan')),
            advantage_quantiles = ('float', (), float('nan')),
            expert_segment = 'bool'
        )
    )

    for _ in range(2):
        with buf.one_episode():
            for _ in range(3):
                buf.store(
                    images = torch.randint(0, 256, (3, 1, 32, 32), dtype = torch.uint8),
                    text = torch.zeros(32, dtype = torch.long),
                    internal = torch.randn(32),
                    actions = torch.randn(16, 6),
                    reward = 0.0
                )

    state = AppState()
    state.replay_buffer = buf
    state.video_to_episode = {'ep0': 0, 'ep1': 1}

    ep_store = EpisodeStore(state)

    buf.data['advantages'][0, :3] = [-2.0, 0.0, 2.0]
    buf.data['advantages'][1, :2] = [-1.0, 1.0]

    count = ep_store.compute_advantage_quantiles()
    assert count == 5

    labels = ep_store.all_labels()
    assert np.allclose(labels['ep0']['advantage_quantiles'][:3], [0.2, 0.6, 1.0])
    assert labels['ep0']['advantage_quantiles'][3] is None
    assert np.allclose(labels['ep1']['advantage_quantiles'][:2], [0.4, 0.8])

    # expert intervention pins quantile to 1.0

    ep_store.mark_intervention(0, 0)
    assert ep_store.all_labels()['ep0']['advantage_quantiles'][0] == 1.0

    # e2e policy finetuning directly on continuous quantiles

    loop = asyncio.new_event_loop()
    try:
        train_policy_network_thread(state, 'small', loop)
        loop.run_until_complete(asyncio.sleep(0))
    finally:
        loop.close()

    assert state.training_state['current_step'] > 0
    assert not state.training_state['is_training']

@param('mark_fn', ('set_episode_fail_', 'set_episode_success_'))
def test_marked_timestep_keeps_terminal_reward(mark_fn, tmp_path):
    from types import SimpleNamespace
    from pi_zero_pytorch.pi_zero import PiZeroSix

    buffer = ReplayBuffer(
        str(tmp_path / 'buffer'),
        max_episodes = 1,
        max_timesteps = 6,
        fields = dict(reward = 'float'),
        meta_fields = dict(fail = 'bool', task_completed = 'int', marked_timestep = 'int'),
        overwrite = True
    )

    buffer.episode_lens[0] = 6
    buffer.data['reward'][0] = 1.

    fake_agent = SimpleNamespace(task_fail_penalty = torch.tensor(-100.))
    getattr(PiZeroSix, mark_fn)(fake_agent, buffer, episode_id = 0, timestep = 3)

    # the marked timestep must still be inside the episode

    episode_len = int(buffer.episode_lens[0])
    assert episode_len == 4

    expected_reward = -100. if mark_fn == 'set_episode_fail_' else 0.
    assert buffer.data['reward'][0, episode_len - 1] == expected_reward

@param('model_predict_output', ('flow', 'clean'))
@param('detach_action_conc_features', (True, False))
@param('use_beta_readout', (True, False))
def test_beta_concentration_readout(
    model_predict_output,
    detach_action_conc_features,
    use_beta_readout,
    tmp_path
):
    from vit_pytorch import ViT
    from vit_pytorch.extractor import Extractor
    from pi_zero_pytorch.pi_zero import Agent, EFPO
    from pi_zero_pytorch.mock import Env

    torch.manual_seed(0)

    vit = Extractor(
        ViT(
            image_size = 64,
            patch_size = 16,
            num_classes = 100,
            dim = 32,
            depth = 1,
            heads = 2,
            dim_head = 8,
            mlp_dim = 16
        ),
        return_embeddings_only = True
    )

    model = π0(
        dim = 32,
        vit = vit,
        vit_dim = 32,
        depth = 1,
        dim_head = 8,
        heads = 2,
        dim_action_input = 4,
        dim_joint_state = 8,
        num_tokens = 128,
        model_predict_output = model_predict_output,
        predict_action_concentration = True,
        action_bounds = (-1., 1.),
        detach_action_conc_features = detach_action_conc_features
    ).to(device)

    images = torch.randn(2, 3, 2, 64, 64)
    commands = torch.randint(0, 128, (2, 16))
    joint_state = torch.randn(2, 8)
    actions = torch.rand(2, 6, 4) * 1.8 - 0.9

    # joint flow + beta concentration training

    loss, _ = model(images, commands, joint_state, actions)
    loss.backward()

    # single-pass beta readout sampling (stochastic and greedy)

    sampled = model.sample_actions(images, commands, joint_state, trajectory_length = 6, use_beta_readout = True)
    greedy = model.sample_actions(images, commands, joint_state, trajectory_length = 6, use_beta_readout = True, temperature = 0.)

    assert_shape(sampled, 'b na da', b = 2, na = 6, da = 4)
    assert_shape(greedy, 'b na da', b = 2, na = 6, da = 4)
    assert ((sampled >= -1.) & (sampled <= 1.)).all()
    assert ((greedy >= -1.) & (greedy <= 1.)).all()

    # e2e policy optimization (beta readout ppo and fpo(+) coexistence)

    epo = EFPO(
        Agent(model),
        cpu = True,
        replay_buffer_folder = tmp_path / 'efpo_beta_buf',
        use_beta_readout = use_beta_readout
    )

    memories = epo.gather_experience_from_env(Env((64, 64), 2, 128, 16, 8), steps = 4, trajectory_length = 6)
    epo.learn_agent(memories, epochs = 2, batch_size = 2)

@param('model_predict_output', ('flow', 'clean'))
def test_beta_concentration_recovery(model_predict_output):
    from mean_conc_beta import Beta as MeanConcBeta

    torch.manual_seed(42)

    beta = MeanConcBeta(bounds = (-1., 1.), unimodal = False)

    def sample_target(joint):
        mean = 0.25 + 0.50 * torch.sigmoid(torch.stack((joint[:, 0] - 0.5 * joint[:, 1], -0.5 * joint[:, 0] + joint[:, 1]), dim = -1))
        conc = 3.0 + 18.0 * torch.sigmoid(torch.stack((2. * joint[:, 0], -2. * joint[:, 1]), dim = -1))
        return beta.from_transformed((mean.unsqueeze(1), conc.unsqueeze(1)), apply_unimodal = False)

    model = π0(
        dim = 32,
        depth = 2,
        dim_head = 16,
        heads = 2,
        dim_action_input = 2,
        dim_joint_state = 2,
        num_tokens = 16,
        model_predict_output = model_predict_output,
        sample_times_fn = torch.rand,
        lm_loss_weight = 0.,
        predict_action_concentration = True,
        action_bounds = (-1., 1.),
        detach_action_conc_features = True
    )

    optim = torch.optim.Adam(model.parameters(), lr = 3e-3)
    images = torch.zeros(128, 1, 32)
    tokens = torch.ones(128, 2, dtype = torch.long)

    for _ in range(450):
        joint = torch.randn(128, 2)
        actions = sample_target(joint).sample()

        loss, _ = model(images, tokens, joint, actions, return_language_loss = False)
        optim.zero_grad()
        loss.backward()
        optim.step()

    model.eval()

    with torch.no_grad():
        eval_joint = torch.randn(256, 2)
        target_dist = sample_target(eval_joint)
        pred_dist = model.action_beta_dist(torch.zeros(256, 1, 32), torch.ones(256, 2, dtype = torch.long), eval_joint, 1)

        pred_std = pred_dist.variance.sqrt()
        target_std = target_dist.variance.sqrt()

        assert (pred_dist.mean - target_dist.mean).abs().mean() < 0.10
        assert (pred_std - target_std).abs().mean() < 0.08
        assert torch.corrcoef(torch.stack((pred_std.flatten(), target_std.flatten())))[0, 1] > 0.75
