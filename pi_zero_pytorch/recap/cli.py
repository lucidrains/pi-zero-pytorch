from __future__ import annotations

import json
import logging
from pathlib import Path

import click

from .engine import RecapProject
from .env import collect_rollout_batch, env_registry
from .schema import TaskSpec, TrainHyperparams

@click.group(help = 'RECAP: RL with Experience and Corrections powered by PiZeroSix.')
def cli():
    logging.basicConfig(level = logging.INFO, format = '%(levelname)s %(name)s: %(message)s')

@cli.command('init', help = 'Initialize a RECAP workspace.')
@click.argument('workspace', type = click.Path(path_type = Path))
@click.option('--task', 'task_name', default = 'reach_target', show_default = True)
@click.option('--instruction', default = 'move end effector to green target zone', show_default = True)
@click.option('--env', 'env_id', default = 'reacher2d', show_default = True)
@click.option('--max-steps', default = 48, show_default = True, type = int)
@click.option('--seed-demos', default = 4, show_default = True, type = int)
@click.option('--checkpoint', default = None, help = 'Pretrained PiZero checkpoint path or HF repo id (skip Stage 1 pretraining).')
@click.option('--tokenizer', 'tokenizer_name', default = None, help = 'HuggingFace tokenizer name (e.g. google/paligemma-3b-pt-224).')
@click.option('--mixed-precision', default = None, type = click.Choice(['no', 'fp16', 'bf16']))
def cmd_init(
    workspace: Path,
    task_name: str,
    instruction: str,
    env_id: str,
    max_steps: int,
    seed_demos: int,
    checkpoint: str | None,
    tokenizer_name: str | None,
    mixed_precision: str | None
):
    proj = RecapProject(workspace, checkpoint = checkpoint)
    proj.config.tasks = {}
    proj.config.default_env_id = env_id
    if tokenizer_name:
        proj.config.tokenizer_name = tokenizer_name
    if mixed_precision:
        proj.config.mixed_precision = mixed_precision

    proj.upsert_task(
        task_name,
        TaskSpec(
            max_episode_length = max_steps,
            instruction = instruction,
            env_id = env_id
        )
    )

    if seed_demos > 0:
        env = env_registry.create(env_id)
        try:
            metrics = collect_rollout_batch(
                output_dir = proj.pretrained_data_dir,
                env = env,
                num_episodes = seed_demos,
                policy_mode = 'heuristic',
                task_name = task_name,
                instruction = instruction,
                max_steps = max_steps,
                auto_label = True,
                device = proj.device
            )
            click.echo(f"Seeded {seed_demos} demos in {proj.pretrained_data_dir} (success_rate={metrics['success_rate']:.0%})")
        finally:
            env.close()

    click.echo(f'Initialized PiZeroSix RECAP workspace at {proj.root.resolve()}')
    click.echo(f'Launch studio UI with: recap serve --workspace {proj.root}')

@cli.command('envs', help = 'List registered environments.')
def cmd_envs():
    for item in env_registry.list_envs():
        click.echo(f"  {item['id']:<26} [{item['action_type']}, {item['default_views']} view(s)]  {item['description']}")

@cli.command('status', help = 'Show RECAP workspace status and iteration metrics.')
@click.option('--workspace', required = True, type = click.Path(path_type = Path))
def cmd_status(workspace: Path):
    click.echo(json.dumps(RecapProject(workspace).get_state(), indent = 2))

@cli.command('pretrain', help = 'Stage 1: PiZeroSix.pretrain() generalist critic & policy.')
@click.option('--workspace', required = True, type = click.Path(path_type = Path))
@click.option('--preset', default = 'nano', show_default = True)
@click.option('--epochs', default = 3, show_default = True, type = int)
@click.option('--batch-size', default = 8, show_default = True, type = int)
@click.option('--lr', default = 3e-4, show_default = True, type = float)
@click.option('--value-expert/--no-value-expert', default = False)
def cmd_pretrain(
    workspace: Path,
    preset: str,
    epochs: int,
    batch_size: int,
    lr: float,
    value_expert: bool
):
    hp = TrainHyperparams(
        config = preset,
        epochs = epochs,
        batch_size = batch_size,
        lr = lr,
        use_value_expert = value_expert
    )
    click.echo(json.dumps(RecapProject(workspace).pretrain(hp), indent = 2))

@cli.command('sft', help = 'Stage 2: PiZeroSix.sft() task specialization (Iteration 0).')
@click.option('--workspace', required = True, type = click.Path(path_type = Path))
@click.option('--task', 'task_name', required = True)
@click.option('--checkpoint', default = None, help = 'Optional pretrained PiZero checkpoint path or HF repo id.')
@click.option('--preset', default = 'nano', show_default = True)
@click.option('--epochs', default = 3, show_default = True, type = int)
@click.option('--batch-size', default = 8, show_default = True, type = int)
@click.option('--lr', default = 3e-4, show_default = True, type = float)
@click.option('--grad-accum', default = 1, show_default = True, type = int)
@click.option('--freeze-vlm/--no-freeze-vlm', default = False)
def cmd_sft(
    workspace: Path,
    task_name: str,
    checkpoint: str | None,
    preset: str,
    epochs: int,
    batch_size: int,
    lr: float,
    grad_accum: int,
    freeze_vlm: bool
):
    hp = TrainHyperparams(
        config = preset,
        epochs = epochs,
        batch_size = batch_size,
        lr = lr,
        grad_accum_steps = grad_accum,
        freeze_vlm = freeze_vlm
    )
    proj = RecapProject(workspace, checkpoint = checkpoint)
    click.echo(json.dumps(proj.specialize(task_name, hp), indent = 2))

@cli.command('collect', help = 'Collect rollouts via PiZeroSix.gather_experience_from_env().')
@click.option('--workspace', required = True, type = click.Path(path_type = Path))
@click.option('--task', 'task_name', required = True)
@click.option('--iter-id', default = 0, show_default = True, type = int)
@click.option('--episodes', default = 4, show_default = True, type = int)
@click.option('--env', 'env_id', default = None)
@click.option('--policy-mode', default = 'auto', type = click.Choice(['auto', 'checkpoint', 'heuristic', 'random']))
@click.option('--quantile', default = 0.9, show_default = True, type = float)
@click.option('--cond-scale', default = 1., show_default = True, type = float)
@click.option('--qgf-scale', default = 0., show_default = True, type = float)
@click.option('--auto-label/--no-auto-label', default = False)
def cmd_collect(
    workspace: Path,
    task_name: str,
    iter_id: int,
    episodes: int,
    env_id: str | None,
    policy_mode: str,
    quantile: float,
    cond_scale: float,
    qgf_scale: float,
    auto_label: bool
):
    res = RecapProject(workspace).collect(
        task_name = task_name,
        iter_id = iter_id,
        num_episodes = episodes,
        env_id = env_id,
        policy_mode = policy_mode,
        advantage_quantile = quantile,
        cond_scale = cond_scale,
        qgf_scale = qgf_scale,
        auto_label = auto_label
    )
    click.echo(json.dumps(res, indent = 2))

@cli.command('iterate', help = 'Stage 3: PiZeroSix.recap_finetune() iteration k -> k+1.')
@click.option('--workspace', required = True, type = click.Path(path_type = Path))
@click.option('--task', 'task_name', required = True)
@click.option('--iter-id', default = 0, show_default = True, type = int)
@click.option('--mode', default = 'full_recap', type = click.Choice(['full_recap', 'promote']), show_default = True)
@click.option('--preset', default = 'nano', show_default = True)
@click.option('--epochs', default = 3, show_default = True, type = int)
@click.option('--batch-size', default = 8, show_default = True, type = int)
@click.option('--lr', default = 3e-4, show_default = True, type = float)
@click.option('--grad-accum', default = 1, show_default = True, type = int)
@click.option('--freeze-vlm/--no-freeze-vlm', default = False)
@click.option('--value-expert/--no-value-expert', default = False)
def cmd_iterate(
    workspace: Path,
    task_name: str,
    iter_id: int,
    mode: str,
    preset: str,
    epochs: int,
    batch_size: int,
    lr: float,
    grad_accum: int,
    freeze_vlm: bool,
    value_expert: bool
):
    hp = TrainHyperparams(
        config = preset,
        epochs = epochs,
        batch_size = batch_size,
        lr = lr,
        grad_accum_steps = grad_accum,
        freeze_vlm = freeze_vlm,
        use_value_expert = value_expert
    )
    res = RecapProject(workspace).iterate(
        task_name,
        iter_id,
        mode = mode,
        hyperparams = hp
    )
    click.echo(json.dumps(res, indent = 2))

@cli.command('serve', help = 'Launch the interactive RECAP Studio & Trajectory Labeller UI.')
@click.option('--workspace', default = None, type = click.Path(path_type = Path))
@click.option('--folder', 'folders', multiple = True)
@click.option('--host', default = '0.0.0.0', show_default = True)
@click.option('--port', default = 8000, show_default = True, type = int)
@click.option('--config', 'config_path', default = None)
def cmd_serve(
    workspace: Path | None,
    folders: tuple[str, ...],
    host: str,
    port: int,
    config_path: str | None
):
    from pi_zero_pytorch.labeller.main import launch_server

    launch_server(
        host = host,
        port = port,
        folders = folders,
        recap_workspace = str(workspace) if workspace else None,
        config_path = config_path
    )

if __name__ == '__main__':
    cli()
