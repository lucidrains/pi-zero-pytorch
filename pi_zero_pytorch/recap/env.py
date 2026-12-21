from __future__ import annotations

import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from torch import Tensor, from_numpy, is_tensor, tensor
from einops import rearrange

from .ops import NormStats, load_instruction_tokenizer
from .schema import AnnotationStore, EpisodeAnnotation, atomic_write_json, default, exists

try:
    import gymnasium as gym
except ImportError:
    gym = None

# helpers

def _select_view(frames: list[np.ndarray], view_idx: int) -> np.ndarray:
    return frames[view_idx] if view_idx < len(frames) else frames[0]

def build_rollout_metrics(
    env_id: str,
    task_name: str | None,
    policy_mode: str,
    num_episodes: int,
    success_count: int,
    rewards: list[float],
    lengths: list[int],
    advantage_quantile: float = 0.9,
    cond_scale: float = 1.,
    qgf_scale: float = 0.,
    auto_labelled: bool = False
) -> dict[str, Any]:
    return dict(
        env_id = env_id,
        task_name = task_name,
        policy_mode = policy_mode,
        num_episodes = int(num_episodes),
        success_count = int(success_count),
        success_rate = float(success_count / max(1, num_episodes)),
        mean_return = float(np.mean(rewards)) if rewards else 0.,
        mean_length = float(np.mean(lengths)) if lengths else 0.,
        advantage_quantile = float(advantage_quantile),
        cond_scale = float(cond_scale),
        qgf_scale = float(qgf_scale),
        auto_labelled = bool(auto_labelled),
        timestamp = time.time()
    )

# env protocol

class BaseRecapEnv(ABC):
    env_id: str = 'custom'
    action_dim: int = 2
    action_type: str = 'continuous'
    num_discrete_actions: int | None = None
    obs_dim: int = 4
    num_views: int = 1
    max_steps: int = 128
    instruction: str = ''

    @property
    def view_names(self) -> list[str]:
        return [f'camera_{i}' for i in range(self.num_views)]

    @property
    def action_names(self) -> list[str]:
        return [f'Action {i}' for i in range(self.action_dim)]

    @property
    def proprio_names(self) -> list[str]:
        return [f'State {i}' for i in range(self.obs_dim)]

    @abstractmethod
    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]: ...

    @abstractmethod
    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]: ...

    @abstractmethod
    def render(self) -> list[np.ndarray]: ...

    @abstractmethod
    def close(self): ...

    def sample_random_action(self) -> np.ndarray:
        return np.random.uniform(-1., 1., size = (self.action_dim,)).astype(np.float32)

    def heuristic_action(self, obs: np.ndarray, noise_std: float = 0.2) -> np.ndarray:
        return self.sample_random_action()

    def is_success(
        self,
        info: dict[str, Any],
        terminated: bool,
        truncated: bool,
        total_reward: float
    ) -> bool:
        for key in ('is_success', 'success'):
            if key in info:
                return bool(info[key])

        return bool(total_reward > 0.)

    def decode_policy_action(self, action_vec: np.ndarray) -> Any:
        return np.asarray(action_vec, dtype = np.float32).reshape(-1)[: self.action_dim]

# built-in 2-view visual reaching benchmark

class Reacher2DRecapEnv(BaseRecapEnv):
    env_id = 'reacher2d'
    action_dim = 2
    action_type = 'continuous'
    obs_dim = 6
    num_views = 2
    instruction = 'move end effector to green target zone'

    def __init__(
        self,
        max_steps: int = 48,
        goal_radius: float = 0.14,
        step_size: float = 0.12,
        frame_width: int = 320,
        frame_height: int = 180,
        num_views: int = 2
    ):
        self.max_steps = int(max_steps)
        self.goal_radius = float(goal_radius)
        self.step_size = float(step_size)
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.num_views = max(1, min(2, int(num_views)))

        self._rng = np.random.default_rng()
        self._ee = np.zeros(2, dtype = np.float32)
        self._goal = np.zeros(2, dtype = np.float32)
        self._trail: list[tuple[float, float]] = []
        self._step_count = 0

    @property
    def view_names(self) -> list[str]:
        return ['overhead', 'wrist_cam'][: self.num_views]

    @property
    def action_names(self) -> list[str]:
        return ['dx', 'dy']

    @property
    def proprio_names(self) -> list[str]:
        return ['ee_x', 'ee_y', 'goal_x', 'goal_y', 'err_x', 'err_y']

    def _obs(self) -> np.ndarray:
        delta = self._goal - self._ee
        return np.array([*self._ee, *self._goal, *delta], dtype = np.float32)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if exists(seed):
            self._rng = np.random.default_rng(seed)

        self._ee = self._rng.uniform(-0.75, -0.25, size = (2,)).astype(np.float32)
        self._goal = self._rng.uniform(0.2, 0.75, size = (2,)).astype(np.float32)
        self._trail = [(float(self._ee[0]), float(self._ee[1]))]
        self._step_count = 0

        dist = float(np.linalg.norm(self._goal - self._ee))
        return self._obs(), dict(distance = dist, is_success = False)

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype = np.float32).reshape(-1)[:2], -1., 1.)
        if act.size < 2:
            act = np.pad(act, (0, 2 - act.size))

        self._ee = np.clip(self._ee + act * self.step_size, -0.95, 0.95)
        self._trail.append((float(self._ee[0]), float(self._ee[1])))
        self._step_count += 1

        dist = float(np.linalg.norm(self._goal - self._ee))
        success = dist <= self.goal_radius
        terminated = success
        truncated = (not terminated) and (self._step_count >= self.max_steps)

        reward = 0. if success else -1. / max(1, self.max_steps)
        if truncated and not success:
            reward -= 0.25

        info = dict(distance = dist, is_success = success)
        return self._obs(), float(reward), terminated, truncated, info

    def heuristic_action(self, obs: np.ndarray, noise_std: float = 0.25) -> np.ndarray:
        delta = np.asarray(obs[4:6], dtype = np.float32)
        direction = delta / max(float(np.linalg.norm(delta)), 1e-5)
        noise = self._rng.normal(0., noise_std, size = (2,)).astype(np.float32)
        return np.clip(direction + noise, -1., 1.)

    def _to_px(
        self,
        pos: np.ndarray,
        cx: float = 0.,
        cy: float = 0.,
        zoom: float = 1.
    ) -> tuple[int, int]:
        u = ((float(pos[0]) - cx) * zoom + 1.) * 0.5
        v = (1. - (float(pos[1]) - cy) * zoom) * 0.5
        px = int(round(u * (self.frame_width - 24) + 12))
        py = int(round(v * (self.frame_height - 24) + 12))
        return px, py

    def _render_view(self, wrist: bool = False) -> np.ndarray:
        width = self.frame_width
        height = self.frame_height

        canvas = np.zeros((height, width, 3), dtype = np.uint8)
        canvas[:, :] = (20, 32, 38) if wrist else (24, 28, 40)

        cx = float(self._ee[0]) if wrist else 0.
        cy = float(self._ee[1]) if wrist else 0.
        zoom = 1.8 if wrist else 1.

        # grid

        for gx in np.linspace(-1., 1., 9):
            p0 = self._to_px(np.array([gx, -1.]), cx, cy, zoom)
            p1 = self._to_px(np.array([gx, 1.]), cx, cy, zoom)
            cv2.line(canvas, p0, p1, (38, 44, 60), 1)

        for gy in np.linspace(-1., 1., 7):
            p0 = self._to_px(np.array([-1., gy]), cx, cy, zoom)
            p1 = self._to_px(np.array([1., gy]), cx, cy, zoom)
            cv2.line(canvas, p0, p1, (38, 44, 60), 1)

        # target zone

        goal_px = self._to_px(self._goal, cx, cy, zoom)
        goal_r = max(8, int(round(self.goal_radius * zoom * min(width, height) * 0.45)))
        cv2.circle(canvas, goal_px, goal_r, (34, 175, 95), -1)
        cv2.circle(canvas, goal_px, goal_r, (134, 239, 172), 2)

        # trail

        if len(self._trail) > 1:
            pts = [self._to_px(np.array(p), cx, cy, zoom) for p in self._trail[-24:]]
            for i in range(1, len(pts)):
                cv2.line(canvas, pts[i - 1], pts[i], (96, 165, 250), 2, cv2.LINE_AA)

        # arm & end-effector

        base_px = self._to_px(np.array([-0.95, -0.95]), cx, cy, zoom)
        elbow = np.array([(self._ee[0] - 0.95) * 0.45, (self._ee[1] - 0.95) * 0.65], dtype = np.float32)
        elbow_px = self._to_px(elbow, cx, cy, zoom)
        ee_px = self._to_px(self._ee, cx, cy, zoom)

        cv2.line(canvas, base_px, elbow_px, (148, 163, 184), 4, cv2.LINE_AA)
        cv2.line(canvas, elbow_px, ee_px, (203, 213, 225), 3, cv2.LINE_AA)
        cv2.circle(canvas, elbow_px, 5, (100, 116, 139), -1)

        dist = float(np.linalg.norm(self._goal - self._ee))
        ee_color = (74, 222, 128) if dist <= self.goal_radius else (249, 115, 22)
        cv2.circle(canvas, ee_px, 9, ee_color, -1)
        cv2.circle(canvas, ee_px, 9, (255, 255, 255), 1, cv2.LINE_AA)

        label = 'WRIST' if wrist else 'OVERHEAD'
        tag = f'{label} | T={self._step_count:03d} | d={dist:.2f}'
        cv2.putText(canvas, tag, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (226, 232, 240), 1, cv2.LINE_AA)
        return canvas

    def render(self) -> list[np.ndarray]:
        views = [self._render_view(wrist = False)]
        if self.num_views > 1:
            views.append(self._render_view(wrist = True))
        return views

    def close(self):
        pass

# gymnasium wrapper

class GymRecapEnv(BaseRecapEnv):
    def __init__(
        self,
        env_name: str = 'CartPole-v1',
        num_views: int = 1,
        max_steps: int = 200,
        success_reward_threshold: float | None = None
    ):
        if not exists(gym):
            raise ImportError('gymnasium is required for GymRecapEnv (`pip install gymnasium`).')

        self.env_id = env_name
        self.env_name = env_name
        self.num_views = max(1, int(num_views))
        self.max_steps = int(max_steps)
        self.env = gym.make(env_name, render_mode = 'rgb_array')
        self.instruction = f"solve {env_name.lower().replace('-', ' ')}"
        self.success_reward_threshold = success_reward_threshold

        obs_space = self.env.observation_space
        act_space = self.env.action_space

        self.obs_dim = int(np.prod(obs_space.shape)) if getattr(obs_space, 'shape', None) else 1

        if hasattr(act_space, 'n'):
            self.action_type = 'discrete'
            self.num_discrete_actions = int(act_space.n)
            self.action_dim = int(act_space.n)
        else:
            self.action_type = 'continuous'
            self.num_discrete_actions = None
            self.action_dim = int(np.prod(act_space.shape)) if getattr(act_space, 'shape', None) else 1

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed = seed)
        return np.asarray(obs, dtype = np.float32).reshape(-1), info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs_flat = np.asarray(obs, dtype = np.float32).reshape(-1)
        return obs_flat, float(reward), bool(terminated), bool(truncated), info

    def render(self) -> list[np.ndarray]:
        raw = self.env.render()
        frame = np.zeros((180, 320, 3), dtype = np.uint8) if not exists(raw) else np.asarray(raw, dtype = np.uint8)

        frames = [frame]
        if self.num_views > 1:
            frames.append(np.flip(frame, axis = 1).copy())
            frames.extend(frame.copy() for _ in range(2, self.num_views))

        return frames

    def close(self):
        self.env.close()

    def sample_random_action(self) -> np.ndarray:
        raw = self.env.action_space.sample()

        if self.action_type == 'discrete':
            vec = np.zeros((self.action_dim,), dtype = np.float32)
            vec[int(raw)] = 1.
            return vec

        return np.asarray(raw, dtype = np.float32).reshape(-1)

    def decode_policy_action(self, action_vec: np.ndarray) -> Any:
        vec = np.asarray(action_vec, dtype = np.float32).reshape(-1)

        if self.action_type == 'discrete':
            return int(np.argmax(vec[: self.action_dim]))

        act_space = self.env.action_space
        clipped = np.clip(vec[: self.action_dim], act_space.low.reshape(-1), act_space.high.reshape(-1))
        return clipped.reshape(act_space.shape)

    def is_success(
        self,
        info: dict[str, Any],
        terminated: bool,
        truncated: bool,
        total_reward: float
    ) -> bool:
        if 'is_success' in info:
            return bool(info['is_success'])

        if exists(self.success_reward_threshold):
            return total_reward >= self.success_reward_threshold

        if self.env_name.startswith('CartPole'):
            return truncated or total_reward >= min(195., float(self.max_steps) * 0.9)

        if self.env_name.startswith('LunarLander'):
            return total_reward >= 200.

        return total_reward > 0.

# env registry

@dataclass
class EnvRegistration:
    env_id: str
    factory: Callable[..., BaseRecapEnv]
    description: str
    action_type: str = 'continuous'
    default_views: int = 1

class EnvRegistry:
    def __init__(self):
        self._registry: dict[str, EnvRegistration] = {}

    def register(
        self,
        env_id: str,
        factory: Callable[..., BaseRecapEnv],
        description: str = '',
        action_type: str = 'continuous',
        default_views: int = 1
    ):
        self._registry[env_id] = EnvRegistration(
            env_id = env_id,
            factory = factory,
            description = description,
            action_type = action_type,
            default_views = default_views
        )

    def create(self, env_id: str, **kwargs) -> BaseRecapEnv:
        if env_id in self._registry:
            return self._registry[env_id].factory(**kwargs)

        if exists(gym):
            return GymRecapEnv(env_name = env_id, **kwargs)

        raise KeyError(f'Unknown environment {env_id!r}. Registered: {sorted(self._registry)}')

    def list_envs(self) -> list[dict[str, Any]]:
        return [
            dict(
                id = reg.env_id,
                description = reg.description,
                action_type = reg.action_type,
                default_views = reg.default_views
            )
            for reg in self._registry.values()
        ]

env_registry = EnvRegistry()

env_registry.register(
    'reacher2d',
    lambda **kw: Reacher2DRecapEnv(**kw),
    description = '2D multi-view visual reaching benchmark (fast CPU)',
    action_type = 'continuous',
    default_views = 2
)

if exists(gym):
    _GYM_ENVS = (
        ('CartPole-v1', 'Gymnasium CartPole-v1 (discrete 2-action balance)', 'discrete'),
        ('Pendulum-v1', 'Gymnasium Pendulum-v1 (continuous 1D torque)', 'continuous'),
        ('LunarLanderContinuous-v3', 'Gymnasium LunarLanderContinuous-v3 (continuous 2D thrusters)', 'continuous'),
        ('LunarLander-v3', 'Gymnasium LunarLander-v3 (discrete 4-action lander)', 'discrete')
    )

    for gid, desc, atype in _GYM_ENVS:
        env_registry.register(
            gid,
            (lambda name: (lambda **kw: GymRecapEnv(env_name = name, **kw)))(gid),
            description = desc,
            action_type = atype,
            default_views = 1
        )

def register_env(
    env_id: str,
    factory: Callable[..., BaseRecapEnv],
    description: str = '',
    action_type: str = 'continuous',
    default_views: int = 1
):
    env_registry.register(
        env_id,
        factory,
        description = description,
        action_type = action_type,
        default_views = default_views
    )

# video encoding & rollouts

def write_h264_video(
    output_path: Path,
    rgb_frames: list[np.ndarray],
    fps: float = 20.
):
    if not rgb_frames:
        return

    output_path.parent.mkdir(parents = True, exist_ok = True)
    frame_height, frame_width, _ = rgb_frames[0].shape

    raw_path = output_path.with_suffix('.raw.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(raw_path), fourcc, float(fps), (frame_width, frame_height))

    try:
        for frame in rgb_frames:
            cur_h, cur_w, _ = frame.shape
            if (cur_h, cur_w) != (frame_height, frame_width):
                frame = cv2.resize(frame, (frame_width, frame_height), interpolation = cv2.INTER_AREA)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()

    try:
        subprocess.run(
            [
                'ffmpeg', '-y', '-i', str(raw_path),
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(output_path),
                '-hide_banner', '-loglevel', 'error'
            ],
            check = True,
            capture_output = True
        )
        raw_path.unlink(missing_ok = True)
    except Exception:
        shutil.move(str(raw_path), str(output_path))

def save_rollout_videos(
    output_dir: Path,
    episode_idx: int,
    multi_view_frames: list[list[np.ndarray]],
    fps: float = 20.,
    view_names: list[str] | None = None
):
    output_dir.mkdir(parents = True, exist_ok = True)
    names = view_names or [f'camera_view_{i}' for i in range(len(multi_view_frames))]

    meta_path = output_dir / 'viewpoints.json'
    if not meta_path.exists():
        viewpoints = {str(i): names[i] for i in range(len(multi_view_frames))}
        atomic_write_json(meta_path, dict(viewpoints = viewpoints))

    for view_idx, frames in enumerate(multi_view_frames):
        if frames:
            out_path = output_dir / f'episode_{episode_idx}.{view_idx}.mp4'
            write_h264_video(out_path, frames, fps = fps)

@dataclass
class RolloutEpisodeResult:
    multi_view_frames: list[list[np.ndarray]]
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    success: bool
    total_reward: float
    num_steps: int

def run_single_episode(
    env: BaseRecapEnv,
    policy: torch.nn.Module | None = None,
    policy_mode: str = 'heuristic',
    instruction: str = '',
    max_steps: int | None = None,
    heuristic_noise: float = 0.25,
    device: torch.device = torch.device('cpu'),
    seed: int | None = None
) -> RolloutEpisodeResult:
    limit = int(default(max_steps, env.max_steps))
    obs, info = env.reset(seed = seed)

    all_views: list[list[np.ndarray]] = [[] for _ in range(env.num_views)]
    obs_list = []
    act_list = []
    rew_list = []
    term_list = []

    terminated = False
    truncated = False

    for _ in range(limit):
        frames = env.render()
        for v in range(env.num_views):
            all_views[v].append(_select_view(frames, v))

        obs_list.append(obs.copy())

        if policy_mode == 'heuristic':
            action_vec = env.heuristic_action(obs, noise_std = heuristic_noise)
        elif policy_mode == 'checkpoint' and exists(policy):
            with torch.no_grad():
                obs_t = from_numpy(obs).float().unsqueeze(0).to(device)
                action_vec = policy(obs_t).cpu().numpy().reshape(-1)
        else:
            action_vec = env.sample_random_action()

        action_vec = np.asarray(action_vec, dtype = np.float32).reshape(-1)
        if action_vec.size < env.action_dim:
            action_vec = np.pad(action_vec, (0, env.action_dim - action_vec.size))
        action_vec = action_vec[: env.action_dim]

        next_obs, reward, terminated, truncated, info = env.step(env.decode_policy_action(action_vec))

        act_list.append(action_vec)
        rew_list.append(float(reward))
        term_list.append(bool(terminated or truncated))
        obs = next_obs

        if terminated or truncated:
            break

    rew_arr = np.asarray(rew_list, dtype = np.float32)
    total_reward = float(rew_arr.sum()) if rew_arr.size else 0.

    return RolloutEpisodeResult(
        multi_view_frames = all_views,
        observations = np.asarray(obs_list, dtype = np.float32),
        actions = np.asarray(act_list, dtype = np.float32),
        rewards = rew_arr,
        terminated = np.asarray(term_list, dtype = bool),
        success = env.is_success(info, terminated, truncated, total_reward),
        total_reward = total_reward,
        num_steps = len(act_list)
    )

def collect_rollout_batch(
    output_dir: Path,
    env: BaseRecapEnv,
    num_episodes: int = 4,
    policy: torch.nn.Module | None = None,
    policy_mode: str = 'heuristic',
    task_name: str | None = None,
    instruction: str = '',
    max_steps: int | None = None,
    advantage_quantile: float = 0.9,
    cond_scale: float = 1.,
    qgf_scale: float = 0.,
    auto_label: bool = False,
    fail_penalty: float = -10.,
    reward_mode: str = 'sparse_time',
    device: torch.device = torch.device('cpu'),
    fps: float = 15.
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)

    ann_store = AnnotationStore(output_dir)
    annotations = ann_store.load_all() if auto_label else {}
    prompt = instruction or env.instruction

    successes = 0
    rewards = []
    lengths = []

    for ep_idx in range(num_episodes):
        ep = run_single_episode(
            env,
            policy = policy,
            policy_mode = policy_mode,
            instruction = prompt,
            max_steps = max_steps,
            device = device
        )

        ep_name = f'episode_{ep_idx}'

        save_rollout_videos(
            output_dir,
            ep_idx,
            ep.multi_view_frames,
            fps = fps,
            view_names = env.view_names
        )

        np.savez(
            output_dir / f'{ep_name}.npz',
            proprio = ep.observations,
            actions = ep.actions,
            rewards = ep.rewards,
            terminated = ep.terminated
        )

        atomic_write_json(
            output_dir / f'{ep_name}.json',
            dict(
                episode_name = ep_name,
                env_id = env.env_id,
                task = task_name,
                instruction = prompt,
                success = ep.success,
                total_reward = ep.total_reward,
                num_steps = ep.num_steps,
                action_dim = env.action_dim,
                action_type = env.action_type,
                action_names = env.action_names,
                proprio_dim = env.obs_dim,
                proprio_names = env.proprio_names,
                view_names = env.view_names
            )
        )

        if auto_label and ep.num_steps > 0:
            annotations[ep_name] = EpisodeAnnotation(
                task_id = task_name,
                instruction = prompt,
                task_completed = 1 if ep.success else 0,
                marked_timestep = ep.num_steps - 1,
                fail = not ep.success,
                penalty = float(fail_penalty),
                reward_mode = 'native_dense' if reward_mode == 'native_dense' else 'sparse_time'
            )

        successes += int(ep.success)
        rewards.append(ep.total_reward)
        lengths.append(ep.num_steps)

    if auto_label:
        ann_store.save_all(annotations)

    metrics = build_rollout_metrics(
        env_id = env.env_id,
        task_name = task_name,
        policy_mode = policy_mode,
        num_episodes = num_episodes,
        success_count = successes,
        rewards = rewards,
        lengths = lengths,
        advantage_quantile = advantage_quantile,
        cond_scale = cond_scale,
        qgf_scale = qgf_scale,
        auto_labelled = auto_label
    )

    atomic_write_json(output_dir / 'batch_metrics.json', metrics)
    return metrics

# bridge: BaseRecapEnv -> native PiZeroSix.gather_experience_from_env

@dataclass
class _RecordedEpisode:
    multi_view_frames: list[list[np.ndarray]]
    total_reward: float = 0.
    num_steps: int = 0
    success: bool = False

class PiZeroEnvWrapper:
    def __init__(
        self,
        base_env: BaseRecapEnv,
        image_size: int = 64,
        instruction: str = '',
        max_text_len: int = 32,
        vocab_size: int = 256,
        joint_dim: int | None = None,
        tokenizer = None,
        norm_stats: NormStats | None = None
    ):
        self.base_env = base_env
        self.image_shape = (int(image_size), int(image_size))
        self.num_images = int(base_env.num_views)
        self.max_text_len = int(max_text_len)
        self.joint_dim = int(default(joint_dim, max(1, int(base_env.obs_dim))))
        self.instruction = instruction or base_env.instruction
        self.norm_stats = norm_stats

        tok = load_instruction_tokenizer(tokenizer, vocab_size = vocab_size, max_len = self.max_text_len)
        self._text_tensor = from_numpy(tok.encode(self.instruction)).long()

        self.recorded_episodes: list[_RecordedEpisode] = []
        self._current_ep: _RecordedEpisode | None = None

    def _encode_state(
        self,
        obs: np.ndarray,
        frames: list[np.ndarray]
    ) -> tuple[Tensor, Tensor, Tensor]:
        target_height, target_width = self.image_shape
        views = []

        for v in range(self.num_images):
            frame = _select_view(frames, v)
            cur_h, cur_w, _ = frame.shape

            if (cur_h, cur_w) != (target_height, target_width):
                frame = cv2.resize(frame, (target_width, target_height), interpolation = cv2.INTER_AREA)

            img_t = rearrange(from_numpy(frame), 'h w c -> c h w').float().div_(127.5).sub_(1.)
            views.append(img_t)

        obs_flat = np.asarray(obs, dtype = np.float32).reshape(-1)
        internal = np.zeros((self.joint_dim,), dtype = np.float32)
        copy_dim = min(self.joint_dim, obs_flat.size)
        internal[:copy_dim] = obs_flat[:copy_dim]

        if exists(self.norm_stats):
            internal = self.norm_stats.normalize_state(internal)

        images = torch.stack(views, dim = 1)
        return images, self._text_tensor.clone(), from_numpy(internal)

    def reset(self, seed: int | None = None):
        obs, _ = self.base_env.reset(seed = seed)
        frames = self.base_env.render()

        ep = _RecordedEpisode(
            multi_view_frames = [[_select_view(frames, v)] for v in range(self.num_images)]
        )
        self.recorded_episodes.append(ep)
        self._current_ep = ep

        return self._encode_state(obs, frames)

    def step(self, sampled_actions: Tensor | np.ndarray):
        if is_tensor(sampled_actions):
            act_arr = sampled_actions.detach().cpu().numpy()
        else:
            act_arr = np.asarray(sampled_actions, dtype = np.float32)

        if act_arr.ndim == 3:
            action_vec = act_arr[0, 0]
        elif act_arr.ndim == 2:
            action_vec = act_arr[0]
        else:
            action_vec = act_arr.reshape(-1)

        if exists(self.norm_stats):
            action_vec = self.norm_stats.unnormalize_action(action_vec)

        decoded = self.base_env.decode_policy_action(action_vec)
        next_obs, reward, terminated, truncated, info = self.base_env.step(decoded)
        frames = self.base_env.render()

        ep = self._current_ep
        if exists(ep):
            ep.total_reward += float(reward)
            ep.num_steps += 1

            if terminated or truncated:
                ep.success = self.base_env.is_success(info, bool(terminated), bool(truncated), ep.total_reward)
            else:
                for v in range(self.num_images):
                    ep.multi_view_frames[v].append(_select_view(frames, v))

        next_state = self._encode_state(next_obs, frames)
        reward_t = tensor(float(reward), dtype = torch.float32)
        return next_state, reward_t, bool(truncated), bool(terminated)

    def save_recorded_rollouts(
        self,
        output_dir: Path,
        experience_buffer = None,
        task_name: str | None = None,
        auto_label: bool = False,
        fail_penalty: float = -10.,
        advantage_quantile: float = 0.9,
        cond_scale: float = 1.,
        qgf_scale: float = 0.,
        policy_mode: str = 'pizero_six',
        fps: float = 15.
    ) -> dict[str, Any]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents = True, exist_ok = True)

        ann_store = AnnotationStore(output_dir)
        annotations = ann_store.load_all() if auto_label else {}

        successes = 0
        rewards = []
        lengths = []

        for ep_idx, ep in enumerate(self.recorded_episodes):
            save_rollout_videos(
                output_dir,
                ep_idx,
                ep.multi_view_frames,
                fps = fps,
                view_names = self.base_env.view_names
            )

            successes += int(ep.success)
            rewards.append(ep.total_reward)
            lengths.append(ep.num_steps)

            if not (auto_label and ep.num_steps > 0):
                continue

            marked_t = ep.num_steps - 1

            annotations[f'episode_{ep_idx}'] = EpisodeAnnotation(
                task_id = task_name,
                instruction = self.instruction,
                task_completed = 1 if ep.success else 0,
                marked_timestep = marked_t,
                fail = not ep.success,
                penalty = float(fail_penalty),
                reward_mode = 'sparse_time'
            )

            if exists(experience_buffer) and ep_idx < experience_buffer.num_episodes:
                experience_buffer.store_meta_datapoint(ep_idx, 'task_completed', 1 if ep.success else 0)
                experience_buffer.store_meta_datapoint(ep_idx, 'fail', not ep.success)
                experience_buffer.store_meta_datapoint(ep_idx, 'marked_timestep', marked_t)

                if not ep.success:
                    last_t = min(marked_t, int(experience_buffer.episode_lens[ep_idx]) - 1)
                    experience_buffer.store_datapoint(
                        ep_idx,
                        last_t,
                        'reward',
                        tensor(float(fail_penalty), dtype = torch.float32)
                    )

        if auto_label:
            ann_store.save_all(annotations)
            if exists(experience_buffer):
                experience_buffer.flush()

        metrics = build_rollout_metrics(
            env_id = self.base_env.env_id,
            task_name = task_name,
            policy_mode = policy_mode,
            num_episodes = len(self.recorded_episodes),
            success_count = successes,
            rewards = rewards,
            lengths = lengths,
            advantage_quantile = advantage_quantile,
            cond_scale = cond_scale,
            qgf_scale = qgf_scale,
            auto_labelled = auto_label
        )

        atomic_write_json(output_dir / 'batch_metrics.json', metrics)
        return metrics

    def close(self):
        self.base_env.close()
