from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from click.testing import CliRunner
from fastapi.testclient import TestClient
from memmap_replay_buffer import ReplayBuffer

from pi_zero_pytorch import PiZero, PiZeroSix
from pi_zero_pytorch.labeller.app import create_app
from pi_zero_pytorch.labeller.config import load_recap_config
from pi_zero_pytorch.labeller.sim_engine import _synthesize_episode_video
from pi_zero_pytorch.labeller.state import AppState
from pi_zero_pytorch.labeller.storage import init_replay_buffer
from pi_zero_pytorch.recap import (
    VALUE_NETWORK_CONFIGS,
    AnnotationStore,
    MultiViewValueNetwork,
    NormStats,
    PiZeroEnvWrapper,
    Reacher2DRecapEnv,
    RecapProject,
    SimpleInstructionTokenizer,
    TaskSpec,
    TrainHyperparams,
    adapter_registry,
    build_pizero_replay_buffer,
    calculate_nstep_advantages,
    collect_rollout_batch,
    compute_advantage_quantiles,
    compute_advantages,
    compute_mc_returns,
    compute_sparse_time_rewards,
    create_pizero_model,
    create_pizero_six,
    load_critic_checkpoint,
    load_instruction_tokenizer,
    load_pretrained_pizero,
    save_critic_checkpoint,
)
from pi_zero_pytorch.recap.cli import cli

# rl signal math & per-task continuous quantiles

def test_sparse_rewards_and_returns_consistency():
    rewards = compute_sparse_time_rewards(
        marked_timestep = 4,
        episode_length = 8,
        success = True,
        fail_penalty = -20.0,
        max_duration = 10.0,
    )
    assert rewards[:4].tolist() == pytest.approx([-0.1, -0.1, -0.1, -0.1])
    assert rewards[4] == pytest.approx(0.0)
    assert rewards[5:].tolist() == pytest.approx([0.0, 0.0, 0.0])

    returns = compute_mc_returns(rewards, marked_timestep = 4, gamma = 1.0)
    assert returns[:5].tolist() == pytest.approx([-0.4, -0.3, -0.2, -0.1, 0.0])
    assert np.isnan(returns[5:]).all()

    fail_rewards = compute_sparse_time_rewards(
        marked_timestep = 3,
        episode_length = 6,
        success = False,
        fail_penalty = -5.0,
        max_duration = 10.0,
    )
    fail_returns = compute_mc_returns(fail_rewards, marked_timestep = 3, gamma = 1.0)
    assert fail_returns[:4].tolist() == pytest.approx([-0.8, -0.7, -0.6, -0.5])


def test_nstep_mc_and_gae_advantages():
    rewards = torch.tensor([-0.1, -0.1, -0.1, 0.0])
    values = torch.tensor([-0.3, -0.2, -0.1, 0.0])

    adv_mc, ret_mc = calculate_nstep_advantages(rewards, values, lookahead = -1, gamma = 1.0)
    assert torch.allclose(adv_mc, torch.zeros_like(adv_mc), atol = 1e-5)
    assert torch.allclose(ret_mc, values, atol = 1e-5)

    perturbed_v = torch.tensor([-0.5, -0.2, -0.1, 0.0])
    adv_2, _ = compute_advantages(rewards, perturbed_v, mode = 'nstep', lookahead = 2, gamma = 1.0)
    assert adv_2[0].item() == pytest.approx(0.2, abs = 1e-5)


def test_per_task_quantiles_with_expert_and_invalidation():
    advs = np.array([
        [-1.0, 0.0, 1.0],
        [100.0, 200.0, 300.0],
        [-50.0, -50.0, -50.0],
    ], dtype = np.float32)
    task_ids = np.array([0, 1, 0], dtype = np.int64)
    expert_mask = np.array([
        [True, False, False],
        [False, False, False],
        [True, False, False],
    ], dtype = bool)
    invalidated = np.array([False, False, True], dtype = bool)

    q = compute_advantage_quantiles(
        advs,
        expert_mask = expert_mask,
        task_ids = task_ids,
        invalidated_mask = invalidated,
    )
    assert q[0, 0] == pytest.approx(1.0)
    assert q[0, 1] == pytest.approx(2.0 / 3.0)
    assert q[0, 2] == pytest.approx(1.0)
    assert q[1].tolist() == pytest.approx([1.0 / 3.0, 2.0 / 3.0, 1.0])
    assert np.isnan(q[2]).all()


def test_instruction_tokenizer_determinism():
    tok = SimpleInstructionTokenizer(vocab_size = 256, max_len = 32)
    a = tok.encode('pick up red mug')
    b = tok.encode('pick up red mug')
    c = tok.encode('fold the blue shirt')
    empty = tok.encode('')
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert (empty == 0).all()
    assert a[0] == tok.BOS_ID

# universal adapters, dynamic schema, & persistence

def test_named_multiview_dynamic_schema_and_label_persistence(tmp_path: Path):
    data_dir = tmp_path / 'franka_demos'
    data_dir.mkdir()
    _synthesize_episode_video(data_dir / 'demo_0.overhead.mp4', episode_idx = 0, view_idx = 0, num_frames = 10, fps = 10)
    _synthesize_episode_video(data_dir / 'demo_0.wrist.mp4', episode_idx = 0, view_idx = 1, num_frames = 10, fps = 10)
    np.savez(
        data_dir / 'demo_0.npz',
        proprio = np.random.randn(10, 14).astype(np.float32),
        actions = np.random.randn(10, 8, 7).astype(np.float32),
    )
    (data_dir / 'demo_0.json').write_text(json.dumps(dict(
        instruction = 'grasp red block',
        action_names = ['x', 'y', 'z', 'rx', 'ry', 'rz', 'grip'],
        proprio_names = [f'q{i}' for i in range(14)],
    )))

    state = AppState(
        cache_dir = tmp_path / 'cache',
        buffer_dir = tmp_path / 'buf1',
        recap_config = load_recap_config(),
        device = torch.device('cpu'),
    )
    state.value_network = MultiViewValueNetwork(**VALUE_NETWORK_CONFIGS['mock'])
    state.video_dirs = [data_dir]
    init_replay_buffer(state, [data_dir])

    assert state.schema.num_views == 2
    assert set(state.schema.view_names) == {'overhead', 'wrist'}
    assert state.schema.action_dim == 7
    assert state.schema.action_horizon == 8
    assert state.schema.proprio_dim == 14
    assert 'actions_last_step' in state.replay_buffer.data
    assert 'terminated' in state.replay_buffer.data
    assert 'invalidated_episode' in state.replay_buffer.meta_data

    client = TestClient(create_app(state))

    assert client.post('/api/label', json = dict(filename = 'demo_0', timestep = 8, success = True)).status_code == 200
    seg_res = client.post(
        '/api/label/intervention/segment',
        json = dict(filename = 'demo_0', start_timestep = 3, end_timestep = 6, value = True),
    )
    assert seg_res.status_code == 200
    assert seg_res.json()['expert_segments'] == [[3, 6]]

    act_7d = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 1.0]
    assert client.post(
        '/api/video/demo_0/action/2',
        json = dict(filename = 'demo_0', timestep = 2, action = act_7d, chunk_offset = 0),
    ).status_code == 200

    assert client.post(
        '/api/episode/instruction',
        json = dict(filename = 'demo_0', instruction = 'pick and place cube'),
    ).status_code == 200

    # undo & redo

    assert client.post('/api/label/undo').status_code == 200
    assert client.get('/api/labels').json()['demo_0']['instruction'] == 'grasp red block'
    assert client.post('/api/label/redo').status_code == 200
    assert client.get('/api/labels').json()['demo_0']['instruction'] == 'pick and place cube'

    # persist across full server restart

    assert (data_dir / AnnotationStore.FILENAME).exists()
    state_restarted = AppState(
        cache_dir = tmp_path / 'cache2',
        buffer_dir = tmp_path / 'buf2',
        recap_config = load_recap_config(),
        device = torch.device('cpu'),
    )
    init_replay_buffer(state_restarted, [data_dir])
    client2 = TestClient(create_app(state_restarted))
    labels2 = client2.get('/api/labels').json()['demo_0']
    assert labels2['task_completed'] == 1
    assert labels2['marked_timestep'] == 8
    assert labels2['instruction'] == 'pick and place cube'
    assert [2, 6] in labels2['expert_segments']
    assert client2.get('/api/video/demo_0/action/2').json()['action'] == pytest.approx(act_7d, abs = 1e-5)

    # export to PiZeroSix-ready ReplayBuffer & re-mount

    export_dir = tmp_path / 'exported_pizero_rb'
    exp_res = client2.post('/api/export/replay_buffer', json = dict(dest_path = str(export_dir)))
    assert exp_res.status_code == 200
    assert exp_res.json()['num_episodes'] == 1
    assert exp_res.json()['action_shape'] == [8, 7]

    rb = ReplayBuffer.from_folder(export_dir, read_only = True)
    assert int(rb.num_episodes) == 1
    assert 'actions_last_step' in rb.data
    assert 'expert_segment' in rb.data
    assert bool(rb.data['expert_segment'][0, 3]) is True

    bundle = adapter_registry.load_paths([export_dir])
    assert len(bundle.episodes) == 1
    assert bundle.schema.source_format == 'replay_buffer'
    assert bundle.schema.action_dim == 7

# direct PiZeroSix + PiZeroEnvWrapper + create_labeller_app

def test_direct_pizero_six_attached_labeller_and_cancel(tmp_path: Path):
    ws_dir = tmp_path / 'direct_pizero_ws'
    demo_dir = tmp_path / 'seed_demos'

    env = Reacher2DRecapEnv(max_steps = 10, num_views = 2)
    try:
        collect_rollout_batch(
            output_dir = demo_dir,
            env = env,
            num_episodes = 2,
            policy_mode = 'heuristic',
            task_name = 'reach_target',
            auto_label = True,
        )
    finally:
        env.close()

    pretrain_buf, _ = build_pizero_replay_buffer(
        data_dirs = [demo_dir],
        dest_dir = tmp_path / 'pretrain_rb',
        task_names = ['reach_target'],
        image_size = 32,
        action_dim = 2,
        action_horizon = 8,
        joint_dim = 6,
    )

    model, spec = create_pizero_model(
        preset = 'nano',
        dim_action_input = 2,
        dim_joint_state = 6,
        num_tokens = 256,
        use_value_expert = True,
        value_num_bins = 51,
    )
    pi_zero_six = PiZeroSix(
        model,
        pretrain_data = pretrain_buf,
        config = dict(
            tasks = dict(
                reach_target = dict(
                    max_episode_length = 10,
                    pretrain = dict(advantage_lookahead = -1, positive_data_fraction = 0.4, percentile_cutoff = 60),
                    finetune = dict(advantage_lookahead = 5, positive_data_fraction = 0.4, percentile_cutoff = 60),
                )
            ),
            task_fail_penalty = -10.0,
        ),
        cpu = True,
        workspace_folder = str(ws_dir),
    )

    # cancellation event

    cancel = threading.Event()
    cancel.set()
    cancel_res = pi_zero_six.train_value_network(pretrain_buf, num_train_steps = 5, batch_size = 2, cancel_event = cancel)
    assert cancel_res['cancelled'] is True
    assert cancel_res['steps'] == 0

    # critic checkpoint roundtrip

    critic_ckpt = tmp_path / 'pizero_critic.pt'
    save_critic_checkpoint(critic_ckpt, pi_zero_six.unwrapped_critic, 'nano', spec = spec, metrics = dict(final_loss = 0.42))
    reloaded_critic, ckpt_meta = load_critic_checkpoint(critic_ckpt)
    assert isinstance(reloaded_critic, PiZero)
    assert reloaded_critic.is_critic is True
    assert ckpt_meta['config_name'] == 'nano'

    # uncertainty, expert segment pinning, and per-task quantiles

    uncertainties = pi_zero_six.update_buffer_values_(pretrain_buf, batch_size = 4, return_uncertainties = True)
    assert len(uncertainties) == 2
    assert all(val >= 0.0 for val in uncertainties.values())

    pi_zero_six.calculate_return_or_advantages_(pretrain_buf, type = 'advantages', mode = 'finetune')
    pi_zero_six.set_expert_segment_(pretrain_buf, episode_id = 0, start_timestep = 1, end_timestep = 3, value = True)
    pi_zero_six.set_advantage_quantiles_(pretrain_buf)
    assert pretrain_buf.data['advantage_quantiles'][0, 1:4].tolist() == pytest.approx([1.0, 1.0, 1.0])

    # attach studio directly via pi_zero_six.create_labeller_app

    live_env = Reacher2DRecapEnv(max_steps = 10, num_views = 2)
    try:
        app = pi_zero_six.create_labeller_app(
            env = live_env,
            cache_dir = tmp_path / 'app_cache',
            buffer_dir = tmp_path / 'app_buf',
        )
        client = TestClient(app)

        sys_info = client.get('/api/system/info').json()
        assert sys_info['engine'] == 'PiZeroSix'
        assert sys_info['attached_pizero_six'] is True
        assert sys_info['has_attached_env'] is True

        # stage 1 pretrain, stage 2 sft, stage 3 collect, full recap iterate

        assert client.post('/api/recap/pretrain', json = dict(config = 'nano', epochs = 1, batch_size = 4)).status_code == 200
        assert (ws_dir / 'pretrained-actor.pt').exists()
        assert (ws_dir / 'pretrained-critic.pt').exists()

        assert client.post('/api/recap/specialize', json = dict(task_name = 'reach_target', config = 'nano', epochs = 1, batch_size = 4)).status_code == 200
        assert (ws_dir / 'reach_target' / '0' / 'actor.pt').exists()
        assert (ws_dir / 'reach_target' / '0' / 'critic.pt').exists()

        col_res = client.post(
            '/api/recap/collect',
            json = dict(task_name = 'reach_target', iter_id = 0, num_episodes = 2, max_steps = 8, auto_label = True),
        )
        assert col_res.status_code == 200, col_res.text
        data_id = col_res.json()['data_id']
        data_dir = ws_dir / 'reach_target' / '0' / data_id
        assert (data_dir / 'episode_0.0.mp4').exists()
        assert (data_dir / 'batch_metrics.json').exists()

        # mount rollouts, mark expert segment, verify disk buffer sync

        app_state = app.state.labeller
        init_replay_buffer(app_state, [data_dir])
        assert client.post(
            '/api/label/intervention/segment',
            json = dict(filename = 'episode_0', start_timestep = 0, end_timestep = 2, value = True),
        ).status_code == 200

        disk_rb = ReplayBuffer.from_folder(data_dir, read_only = True)
        assert bool(disk_rb.data['expert_segment'][0, 1]) is True

        # batch pipeline using live PiZeroSix critic

        pipe = client.post('/api/pipeline/run_all', json = dict(mode = 'nstep', lookahead = 4, gamma = 1.0, lam = 0.95))
        assert pipe.status_code == 200, pipe.text
        assert pipe.json()['episodes_processed'] == 2
        vids = client.get('/api/videos').json()
        assert all(v['uncertainty'] is not None for v in vids)

        # full recap iteration 0 -> 1

        it_res = client.post(
            '/api/recap/iterate',
            json = dict(task_name = 'reach_target', iter_id = 0, mode = 'full_recap', config = 'nano', epochs = 1, batch_size = 4),
        )
        assert it_res.status_code == 200, it_res.text
        assert it_res.json()['new_iteration'] == 1
        assert (ws_dir / 'reach_target' / '1' / 'actor.pt').exists()
        assert (ws_dir / 'reach_target' / '1' / 'critic.pt').exists()

        pi_zero_six.load(ws_dir / 'reach_target' / '1')

        hist = client.get('/api/recap/metrics/reach_target')
        assert hist.status_code == 200
        iters = hist.json()['iterations']
        assert len(iters) == 2
        assert iters[1]['policy_loss'] is not None
        assert iters[1]['critic_loss'] is not None
    finally:
        live_env.close()

# PiZeroEnvWrapper standalone & RecapProject + CLI

def test_pizero_env_wrapper_native_gather(tmp_path: Path):
    ws_dir = tmp_path / 'wrapper_ws'
    recap, _ = create_pizero_six(
        workspace = ws_dir,
        config = dict(
            tasks = dict(
                reach = dict(
                    max_episode_length = 6,
                    pretrain = dict(advantage_lookahead = -1, positive_data_fraction = 0.4, percentile_cutoff = 60),
                    finetune = dict(advantage_lookahead = 3, positive_data_fraction = 0.4, percentile_cutoff = 60),
                )
            ),
            task_fail_penalty = -10.0,
        ),
        preset = 'nano',
        dim_action_input = 2,
        dim_joint_state = 6,
        device = 'cpu',
    )

    wrapper = PiZeroEnvWrapper(Reacher2DRecapEnv(max_steps = 6, num_views = 2), image_size = 32, joint_dim = 6)
    try:
        out_dir = tmp_path / 'native_rollout'
        exp_buf = recap.gather_experience_from_env(
            wrapper,
            num_episodes = 2,
            steps = 6,
            trajectory_length = 8,
            flow_sampling_steps = 2,
            experience_store_path = out_dir,
            task_id = -1,
        )
        assert int(exp_buf.num_episodes) == 2
        metrics = wrapper.save_recorded_rollouts(out_dir, experience_buffer = exp_buf, task_name = 'reach', auto_label = True)
        assert metrics['num_episodes'] == 2
        assert (out_dir / 'episode_0.0.mp4').exists()
        assert (out_dir / 'episode_0.1.mp4').exists()
        assert (out_dir / 'viewpoints.json').exists()
    finally:
        wrapper.close()


def test_recap_cli_end_to_end_with_pizero_six(tmp_path: Path):
    runner = CliRunner()
    ws_path = tmp_path / 'cli_ws'
    res_init = runner.invoke(
        cli,
        ['init', str(ws_path), '--task', 'demo_reach', '--env', 'reacher2d', '--max-steps', '8', '--seed-demos', '2'],
    )
    assert res_init.exit_code == 0, res_init.output
    assert (ws_path / 'recap_config.json').exists()
    assert (ws_path / 'pretrained_data' / 'episode_0.0.mp4').exists()

    res_status = runner.invoke(cli, ['status', '--workspace', str(ws_path)])
    assert res_status.exit_code == 0, res_status.output
    parsed = json.loads(res_status.output)
    assert parsed['enabled'] is True
    assert parsed['engine'] == 'PiZeroSix'
    assert parsed['tasks'][0]['name'] == 'demo_reach'

    res_pre = runner.invoke(cli, ['pretrain', '--workspace', str(ws_path), '--preset', 'mock', '--epochs', '1', '--batch-size', '2'])
    assert res_pre.exit_code == 0, res_pre.output
    assert (ws_path / 'pretrained-actor.pt').exists()

    res_sft = runner.invoke(cli, ['sft', '--workspace', str(ws_path), '--task', 'demo_reach', '--preset', 'mock', '--epochs', '1', '--batch-size', '2'])
    assert res_sft.exit_code == 0, res_sft.output
    assert (ws_path / 'demo_reach' / '0' / 'actor.pt').exists()

    proj = RecapProject(ws_path, device = 'cpu')
    proj.upsert_task('second_task', TaskSpec(max_episode_length = 12, instruction = 'second task', env_id = 'reacher2d'))
    assert 'second_task' in proj.config.tasks

# pretrained checkpoint -> direct SFT (freeze_vlm + grad_accum + norm_stats) -> multi-iter RECAP E2E

def test_pretrained_checkpoint_recap_finetuning_e2e(tmp_path: Path):
    # 1. save a pretrained nano PiZero checkpoint with padded dims (4D action, 8D state > 2D/6D env)

    ckpt_dir = tmp_path / 'pretrained_nano_ckpt'
    ckpt_dir.mkdir()
    base_model, base_spec = create_pizero_model(
        preset = 'nano',
        dim_action_input = 4,
        dim_joint_state = 8,
        num_tokens = 256,
        use_value_expert = True,
        value_num_bins = 51,
    )
    torch.save(dict(state_dict = base_model.state_dict(), spec = base_spec), ckpt_dir / 'pretrained-actor.pt')

    # 2. verify vit is deep-copied (not aliased) between actor and critic

    loaded_model, _ = load_pretrained_pizero(ckpt_dir)
    assert loaded_model.vit is not None
    critic_clone = loaded_model.create_critic(critic_use_discrete_bins = True)
    assert loaded_model.vit is not critic_clone.vit

    with torch.no_grad():
        before = loaded_model.vit.pos_embed.clone()
        critic_clone.vit.pos_embed.add_(1.0)
        assert torch.equal(loaded_model.vit.pos_embed, before)

    # 3. verify NormStats roundtrip & padded-dim safety + custom tokenizer hook

    raw_s = np.array([[10., -5., 2.], [14., -3., 6.]], dtype = np.float32)
    raw_a = np.array([[100., -20.], [120., -10.]], dtype = np.float32)
    stats = NormStats.from_arrays(raw_s, raw_a)
    stats_path = tmp_path / 'norm_stats.json'
    stats.save(stats_path)
    reloaded_stats = NormStats.load(stats_path)
    assert reloaded_stats is not None

    padded_a = np.array([[110., -15., 0., 0.]], dtype = np.float32)
    norm_a = reloaded_stats.normalize_action(padded_a)
    assert norm_a[0, 2:].tolist() == pytest.approx([0., 0.])
    assert np.allclose(reloaded_stats.unnormalize_action(norm_a), padded_a, atol = 1e-4)

    custom_tok = load_instruction_tokenizer(lambda txt: [7, 8, 9], max_len = 8)
    assert custom_tok.encode('hello')[:4].tolist() == [7, 8, 9, 0]

    # 4. initialize RECAP workspace pointing directly at pretrained checkpoint (NO Stage 1 pretrain!)

    runner = CliRunner()
    ws_dir = tmp_path / 'pretrained_recap_ws'
    res_init = runner.invoke(
        cli,
        [
            'init', str(ws_dir),
            '--checkpoint', str(ckpt_dir),
            '--task', 'reach_target',
            '--env', 'reacher2d',
            '--max-steps', '10',
            '--seed-demos', '4',
        ],
    )
    assert res_init.exit_code == 0, res_init.output

    # 5. Stage 2 SFT directly from pretrained checkpoint with freeze_vlm=True & grad_accum_steps=2

    proj = RecapProject(ws_dir, device = 'cpu')
    assert proj.has_pretrained_model is True
    assert not proj.pretrained_actor_path.exists()

    recap = proj.ensure_pizero_six()
    assert recap.unwrapped_actor.vit is not recap.unwrapped_critic.vit

    vlm_emb_before = recap.unwrapped_actor.token_emb.weight.detach().clone()
    action_head_before = recap.unwrapped_actor.actions_to_pred_flow.weight.detach().clone()

    sft_hp = TrainHyperparams(
        config = 'nano',
        epochs = 1,
        max_steps = 4,
        batch_size = 4,
        lr = 1e-3,
        grad_accum_steps = 2,
        freeze_vlm = True,
    )
    sft_res = proj.specialize('reach_target', sft_hp)
    assert sft_res['iter_id'] == 0
    assert (ws_dir / 'norm_stats.json').exists()
    assert (ws_dir / 'pretrained-actor.pt').exists()
    assert (ws_dir / 'reach_target' / '0' / 'actor.pt').exists()

    # VLM backbone stayed bit-for-bit frozen while action expert updated!
    assert torch.equal(recap.unwrapped_actor.token_emb.weight.detach(), vlm_emb_before)
    assert not torch.equal(recap.unwrapped_actor.actions_to_pred_flow.weight.detach(), action_head_before)

    # 6. Collect Iter 0 closed-loop rollouts using NormStats + PiZeroEnvWrapper

    col0 = proj.collect('reach_target', iter_id = 0, num_episodes = 2, max_steps = 8, auto_label = True)
    data0_dir = ws_dir / 'reach_target' / '0' / col0['data_id']
    assert (data0_dir / 'episode_0.0.mp4').exists()

    # 7. Human-in-the-loop Labeller: mark expert segment + run value/advantage/quantile pipeline

    app = recap.create_labeller_app(
        env = Reacher2DRecapEnv(max_steps = 10, num_views = 2),
        cache_dir = tmp_path / 'studio_cache',
        buffer_dir = tmp_path / 'studio_buf',
    )
    client = TestClient(app)
    init_replay_buffer(app.state.labeller, [data0_dir])

    assert client.post(
        '/api/label/intervention/segment',
        json = dict(filename = 'episode_0', start_timestep = 0, end_timestep = 2, value = True),
    ).status_code == 200
    assert client.post(
        '/api/pipeline/run_all',
        json = dict(mode = 'nstep', lookahead = 4, gamma = 1., lam = 0.95),
    ).status_code == 200

    # 8. Multi-iteration RECAP fine-tuning: Iter 0 -> Iter 1 -> Collect -> Iter 2

    iter_hp = TrainHyperparams(config = 'nano', epochs = 1, max_steps = 6, batch_size = 4, lr = 1e-3)
    it1 = proj.iterate('reach_target', iter_id = 0, mode = 'full_recap', hyperparams = iter_hp)
    assert it1['new_iteration'] == 1
    assert (ws_dir / 'reach_target' / '1' / 'actor.pt').exists()

    col1 = proj.collect('reach_target', iter_id = 1, num_episodes = 2, max_steps = 8, auto_label = True)
    assert (ws_dir / 'reach_target' / '1' / col1['data_id'] / 'batch_metrics.json').exists()

    it2 = proj.iterate('reach_target', iter_id = 1, mode = 'full_recap', hyperparams = iter_hp)
    assert it2['new_iteration'] == 2
    assert (ws_dir / 'reach_target' / '2' / 'actor.pt').exists()

    # 9. Verify real loss convergence on the task buffer (critic + actor losses drop)

    torch.manual_seed(0)
    recap.load(ws_dir / 'reach_target' / '2')
    pre_buf = recap.pretrain_data
    assert pre_buf is not None
    recap.calculate_return_or_advantages_(pre_buf, type = 'returns', mode = 'pretrain')

    val_conv = recap.train_value_network(
        pre_buf,
        num_train_steps = 25,
        batch_size = 8,
        lr = 1e-3,
        dl_kwargs = dict(shuffle = True),
    )
    assert np.mean(val_conv['loss_history'][-5:]) < np.mean(val_conv['loss_history'][:5])

    pol_conv = recap.train_policy_network(
        pre_buf,
        num_train_steps = 25,
        advantage_quantile = 1.,
        batch_size = 8,
        lr = 1e-3,
        dl_kwargs = dict(shuffle = True),
    )
    assert np.mean(pol_conv['loss_history'][-5:]) < np.mean(pol_conv['loss_history'][:5])

    # 10. Verify history tracks all 3 iterations (SFT Iter 0, RECAP Iter 1, RECAP Iter 2)

    history = proj.get_task_history('reach_target')
    assert [it['iter_id'] for it in history['iterations']] == [0, 1, 2]

