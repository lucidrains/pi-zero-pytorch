from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pi_zero_pytorch.recap.env import Reacher2DRecapEnv, collect_rollout_batch, write_h264_video

def _synthesize_episode_video(output_path: Path, episode_idx: int, view_idx: int, num_frames: int = 36, fps: int = 12):
    width, height = 320, 180
    frames = []
    for frame_idx in range(num_frames):
        progress = frame_idx / max(1, num_frames - 1)
        canvas = np.zeros((height, width, 3), dtype = np.uint8)
        canvas[:, :] = (24, 28, 38) if view_idx == 0 else (30, 26, 40)

        cv2.rectangle(canvas, (0, 130), (width, height), (42, 48, 62), -1)
        for gx in range(0, width, 32):
            cv2.line(canvas, (gx, 130), (gx, height), (58, 66, 84), 1)

        goal_x = 240 if view_idx == 0 else 80
        start_x = 64 if view_idx == 0 else 256
        cv2.rectangle(canvas, (goal_x - 24, 114), (goal_x + 24, 132), (46, 160, 88), -1)

        agent_x = int(round(start_x + (goal_x - start_x) * progress))
        arc_y = int(round(92 - 34 * np.sin(np.pi * progress) + 12 * np.sin((episode_idx + 1) * progress * 3)))
        cv2.line(canvas, (width // 2, 18), (agent_x, arc_y), (148, 163, 184), 3)
        cv2.circle(canvas, (agent_x, arc_y), 12, (235, 130, 66), -1)
        cv2.circle(canvas, (agent_x, arc_y), 12, (255, 255, 255), 1)
        cv2.putText(canvas, f'EP {episode_idx} | T={frame_idx:03d}', (width - 118, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (226, 232, 240), 1, cv2.LINE_AA)
        frames.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    write_h264_video(output_path, frames, fps = float(fps))

def generate_trajectories(folder, num_episodes = 2, steps = 48, env_id = 'reacher2d', auto_label = False):
    target_dir = Path(folder)
    target_dir.mkdir(parents = True, exist_ok = True)
    env = Reacher2DRecapEnv(max_steps = min(int(steps), 64), num_views = 2)
    try:
        return collect_rollout_batch(target_dir, env, num_episodes = num_episodes, policy_mode = 'heuristic', max_steps = min(int(steps), 64), auto_label = auto_label)
    finally:
        env.close()
