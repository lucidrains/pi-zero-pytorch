import logging
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from pi_zero_pytorch.mock import create_mock_replay_buffer

logger = logging.getLogger(__name__)


def _find_sample_video_dir() -> Path | None:
    candidates = [
        Path("video-rollout"),
        Path(__file__).resolve().parent.parent.parent / "video-rollout",
    ]
    for candidate in candidates:
        if candidate.exists() and any(candidate.glob("episode_*.mp4")):
            return candidate
    return None


def _synthesize_episode_video(output_path: Path, episode_idx: int, view_idx: int, num_frames: int = 36, fps: int = 12):
    """Synthesize a clean, browser-playable synthetic robotics rollout MP4."""
    frame_width, frame_height = 320, 180
    raw_path = output_path.with_suffix(".raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_path), fourcc, float(fps), (frame_width, frame_height))

    try:
        for frame_idx in range(num_frames):
            progress = frame_idx / max(1, num_frames - 1)
            canvas = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
            canvas[:, :] = (24, 28, 38) if view_idx == 0 else (30, 26, 40)

            # Subtle grid floor
            cv2.rectangle(canvas, (0, 130), (frame_width, frame_height), (42, 48, 62), -1)
            for grid_x in range(0, frame_width, 32):
                cv2.line(canvas, (grid_x, 130), (grid_x, frame_height), (58, 66, 84), 1)

            # Target goal zone
            goal_x = 240 if view_idx == 0 else 80
            cv2.rectangle(canvas, (goal_x - 24, 114), (goal_x + 24, 132), (46, 160, 88), -1)

            # Animated end-effector / agent arm
            start_x = 64 if view_idx == 0 else 256
            agent_x = int(round(start_x + (goal_x - start_x) * progress))
            arc_y = int(round(92 - 34 * np.sin(np.pi * progress) + 12 * np.sin((episode_idx + 1) * progress * 3)))
            cv2.line(canvas, (frame_width // 2, 18), (agent_x, arc_y), (148, 163, 184), 3)
            cv2.circle(canvas, (agent_x, arc_y), 12, (235, 130, 66), -1)
            cv2.circle(canvas, (agent_x, arc_y), 12, (255, 255, 255), 1)

            label = f"EP {episode_idx} | T={frame_idx:03d}"
            cv2.putText(canvas, label, (frame_width - 118, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (226, 232, 240), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()

    # Re-encode to H.264 for guaranteed HTML5 <video> compatibility if ffmpeg is available
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_path),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(output_path),
                "-hide_banner", "-loglevel", "error",
            ],
            check=True,
            capture_output=True,
        )
        raw_path.unlink(missing_ok=True)
    except Exception:
        shutil.move(str(raw_path), str(output_path))


def generate_trajectories(folder, num_episodes=2, steps=128):
    """Generate multi-view rollout videos and mock replay buffer for RECAP testing/demo."""
    target_dir = Path(folder)
    target_dir.mkdir(parents=True, exist_ok=True)

    source_dir = _find_sample_video_dir()
    if source_dir is not None:
        vids = sorted(source_dir.glob("episode_*.mp4"))
        for vid in vids[: num_episodes * 2]:
            shutil.copy(vid, target_dir / vid.name)
        vp_json = source_dir / "viewpoints.json"
        if vp_json.exists() and not (target_dir / "viewpoints.json").exists():
            shutil.copy(vp_json, target_dir / "viewpoints.json")
    else:
        logger.info("sample video-rollout dir not found; synthesizing %d multi-view episodes in %s", num_episodes, target_dir)
        for ep_idx in range(num_episodes):
            for view_idx in range(2):
                _synthesize_episode_video(
                    target_dir / f"episode_{ep_idx}.{view_idx}.mp4",
                    episode_idx=ep_idx,
                    view_idx=view_idx,
                    num_frames=min(steps, 48),
                )

    return create_mock_replay_buffer(
        folder=target_dir,
        max_episodes=num_episodes,
        max_timesteps=steps,
        num_episodes=num_episodes,
        cleanup_if_exists=False,
    )
