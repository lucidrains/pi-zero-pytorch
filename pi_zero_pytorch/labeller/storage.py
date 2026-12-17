import hashlib
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from memmap_replay_buffer import ReplayBuffer

from .errors import ApiError
from .state import AppState

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = (".mp4", ".webm", ".avi", ".mov")
PROPRIO_KEYS = ("proprio", "joint_state", "qpos", "robot_state", "state")
ACTION_KEYS = ("actions", "action")


def safe_child_path(base: Path, *parts: str) -> Path:
    """Resolve `base / parts` and reject path traversal escaping `base`."""
    resolved_base = base.resolve()
    for part in parts:
        if not part or "\x00" in part or part in (".", "..") or "/" in part or "\\" in part:
            raise ApiError(f"Invalid path component: {part!r}", status_code=400)
    candidate = (resolved_base.joinpath(*parts)).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise ApiError("Path escapes allowed directory", status_code=400) from exc
    return candidate


def frame_cache_key(video_path: Path) -> str:
    """Unique, collision-free cache folder name keyed on resolved path, mtime, and size."""
    resolved = video_path.resolve()
    try:
        stat = resolved.stat()
        fingerprint = f"{resolved}:{stat.st_mtime_ns}:{stat.st_size}"
    except OSError:
        fingerprint = str(resolved)
    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:12]
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in video_path.stem)
    return f"{safe_stem}_{digest}"


def get_frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return max(0, length)


def extract_frames(video_path: Path, cache_path: Path):
    """Extract resized JPEG preview frames for a video into `cache_path`."""
    complete_marker = cache_path / ".complete"
    if complete_marker.exists() and any(cache_path.glob("*.jpg")):
        return

    shutil.rmtree(cache_path, ignore_errors=True)
    cache_path.mkdir(parents=True, exist_ok=True)

    output_pattern = str(cache_path / "frame_%04d.jpg")
    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", "scale=min(480\\,iw):-2",
        "-q:v", "5",
        output_pattern,
        "-hide_banner",
        "-loglevel", "warning",
    ]
    extracted_with_ffmpeg = False
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        extracted_with_ffmpeg = any(cache_path.glob("*.jpg"))
    except Exception:
        extracted_with_ffmpeg = False

    if not extracted_with_ffmpeg:
        cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_height, frame_width, _ = frame.shape
            if frame_width > 480:
                scale = 480.0 / frame_width
                target_height = max(2, int(round(frame_height * scale)) // 2 * 2)
                frame = cv2.resize(frame, (480, target_height), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(cache_path / f"frame_{frame_idx:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            frame_idx += 1
        cap.release()

    if any(cache_path.glob("*.jpg")):
        complete_marker.touch()


def get_video_path(state: AppState, filename: str) -> Optional[Path]:
    """Look up a registered video file or episode primary view without allowing arbitrary paths."""
    if filename in state.video_to_path:
        return state.video_to_path[filename]

    if filename in state.video_to_views and state.video_to_views[filename]:
        return state.video_to_views[filename][0]

    # Reject path traversal characters on fallback lookups
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return None

    for vdir in state.video_dirs:
        candidate = vdir / filename
        if candidate.exists():
            return candidate

    candidate = state.data_dir / filename
    return candidate if candidate.exists() else None


def _episode_from_name(filename: str) -> Tuple[str, int]:
    """Split a video filename into (episode_name, view_idx).

    Supports:
      - episode_0.0.mp4 / episode_0.1.mp4  -> ("episode_0", 0) / ("episode_0", 1)
      - episode_0.mp4                      -> ("episode_0", 0)
    """
    stem = filename.rsplit(".", 1)[0]
    parts = stem.rsplit(".", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0], int(parts[1])
    return stem, 0


def _scan_episodes(video_dirs: List[Path]) -> Dict[str, Dict[int, Path]]:
    """Discover episodes (multi-view grouped videos) under the given directories.

    When multiple root folders contain colliding episode stems, names are prefixed
    with the folder name to avoid silently dropping episodes.
    """
    per_dir_episodes: List[Tuple[Path, Dict[str, Dict[int, Path]]]] = []
    name_occurrences: Dict[str, int] = {}

    for data_dir in video_dirs:
        logger.info("scanning %s for videos", data_dir)
        dir_eps: Dict[str, Dict[int, Path]] = {}
        for ext in VIDEO_EXTENSIONS:
            for video_file in sorted(data_dir.rglob(f"*{ext}")):
                if video_file.stat().st_size == 0:
                    continue
                ep_name, view_idx = _episode_from_name(video_file.name)
                dir_eps.setdefault(ep_name, {})[view_idx] = video_file

        if not dir_eps:
            logger.warning("no videos found in %s", data_dir)
        for ep_name in dir_eps:
            name_occurrences[ep_name] = name_occurrences.get(ep_name, 0) + 1
        per_dir_episodes.append((data_dir, dir_eps))

    episodes: Dict[str, Dict[int, Path]] = {}
    for dir_idx, (data_dir, dir_eps) in enumerate(per_dir_episodes):
        prefix = data_dir.name or f"dir_{dir_idx}"
        for ep_name, views in dir_eps.items():
            final_name = f"{prefix}__{ep_name}" if name_occurrences[ep_name] > 1 else ep_name
            if final_name in episodes:
                final_name = f"{prefix}_{dir_idx}__{ep_name}"
            episodes[final_name] = views
    return episodes


def _scan_npz_metadata(state: AppState, video_dirs: List[Path]) -> Tuple[int, Dict[str, np.ndarray]]:
    """Load proprioception and optional action arrays from companion .npz files."""
    proprio_dim = 0
    episode_actions: Dict[str, np.ndarray] = {}

    for data_dir in video_dirs:
        for npz_file in sorted(data_dir.rglob("*.npz")):
            try:
                data = np.load(npz_file, allow_pickle=True)
                ep_name = npz_file.stem

                for key in PROPRIO_KEYS:
                    if key in data:
                        proprio_array = np.asarray(data[key], dtype=np.float32)
                        if proprio_array.ndim >= 1:
                            state.video_to_proprio[ep_name] = proprio_array.tolist()
                            if proprio_array.ndim == 1:
                                proprio_dim = max(proprio_dim, 1)
                            else:
                                proprio_dim = max(proprio_dim, int(proprio_array.shape[-1]))
                            logger.info("loaded proprio for %s: shape=%s", ep_name, proprio_array.shape)
                        break

                for key in ACTION_KEYS:
                    if key in data:
                        action_array = np.asarray(data[key], dtype=np.float32)
                        if action_array.ndim >= 2:
                            episode_actions[ep_name] = action_array
                            logger.info("loaded actions for %s: shape=%s", ep_name, action_array.shape)
                        break
            except Exception:
                logger.exception("failed to load metadata from %s", npz_file)

    logger.info("detected proprio_dim: %d", proprio_dim)
    return proprio_dim, episode_actions


def _format_action_step(ep_actions: Optional[np.ndarray], timestep_idx: int, horizon: int = 16, action_dim: int = 6) -> torch.Tensor:
    """Return an action chunk of shape (horizon, action_dim) for timestep `timestep_idx`."""
    if ep_actions is None or len(ep_actions) == 0:
        return torch.zeros(horizon, action_dim, dtype=torch.float32)

    if ep_actions.ndim == 3:
        clamped_t = min(timestep_idx, ep_actions.shape[0] - 1)
        chunk = ep_actions[clamped_t]
    else:
        # 2D (T, D): build chunk starting at timestep_idx, repeating last step if needed
        end_t = min(timestep_idx + horizon, ep_actions.shape[0])
        chunk = ep_actions[timestep_idx:end_t]
        if chunk.shape[0] < horizon:
            pad_count = horizon - chunk.shape[0]
            pad_row = ep_actions[-1:] if ep_actions.shape[0] > 0 else np.zeros((1, action_dim), dtype=np.float32)
            chunk = np.concatenate([chunk, np.repeat(pad_row, pad_count, axis=0)], axis=0)

    out = np.zeros((horizon, action_dim), dtype=np.float32)
    copy_h = min(horizon, chunk.shape[0])
    copy_d = min(action_dim, chunk.shape[-1])
    out[:copy_h, :copy_d] = chunk[:copy_h, :copy_d]
    return torch.from_numpy(out)


def _format_proprio_step(ep_proprio: Optional[torch.Tensor], timestep_idx: int, proprio_dim: int) -> torch.Tensor:
    if ep_proprio is None or ep_proprio.numel() == 0:
        return torch.zeros(proprio_dim, dtype=torch.float32)

    clamped_t = min(timestep_idx, ep_proprio.shape[0] - 1)
    row = ep_proprio[clamped_t]
    if row.ndim == 0:
        row = row.unsqueeze(0)
    row = row.float().reshape(-1)
    if row.numel() == proprio_dim:
        return row
    padded = torch.zeros(proprio_dim, dtype=torch.float32)
    copy_dim = min(proprio_dim, row.numel())
    padded[:copy_dim] = row[:copy_dim]
    return padded


def _store_episode(
    state: AppState,
    view_paths: List[Path],
    ep_name: str,
    ep_proprio: Optional[torch.Tensor],
    ep_actions: Optional[np.ndarray],
    num_views: int,
    proprio_dim: int,
    frame_height: int,
    frame_width: int,
    channels: int,
    max_frames: int,
):
    padded_views = [view_paths[v] if v < len(view_paths) else view_paths[0] for v in range(num_views)]

    if state.fast_mock:
        start_mock = time.time()
        mock_steps = min(32, max_frames)
        with state.replay_buffer.one_episode(task_id=torch.tensor(-1)):
            for timestep_idx in range(mock_steps):
                store_kwargs = dict(
                    images=torch.randint(0, 256, (channels, num_views, frame_height, frame_width), dtype=torch.uint8),
                    text=torch.zeros(32, dtype=torch.long),
                    internal=torch.randn(32),
                    actions=_format_action_step(ep_actions, timestep_idx) if ep_actions is not None else torch.randn(16, 6),
                    reward=0.0,
                )
                if proprio_dim > 0:
                    store_kwargs["proprio"] = _format_proprio_step(ep_proprio, timestep_idx, proprio_dim)
                state.replay_buffer.store(**store_kwargs)
        logger.info("fast_mock: episode %s stored in %.4fs", ep_name, time.time() - start_mock)
        return

    caps = [cv2.VideoCapture(str(path)) for path in padded_views]
    try:
        with state.replay_buffer.one_episode(task_id=torch.tensor(-1)):
            timestep_idx = 0
            while timestep_idx < max_frames:
                frames = []
                for cap in caps:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    cur_height, cur_width, _ = frame.shape
                    if (cur_height, cur_width) != (frame_height, frame_width):
                        frame = cv2.resize(frame, (frame_width, frame_height), interpolation=cv2.INTER_AREA)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).contiguous()
                    frames.append(frame_tensor)

                if len(frames) < len(caps):
                    break

                store_kwargs = dict(
                    images=torch.stack(frames, dim=1),
                    text=torch.zeros(32, dtype=torch.long),
                    internal=torch.zeros(32, dtype=torch.float32),
                    actions=_format_action_step(ep_actions, timestep_idx),
                    reward=0.0,
                )
                if proprio_dim > 0:
                    store_kwargs["proprio"] = _format_proprio_step(ep_proprio, timestep_idx, proprio_dim)

                state.replay_buffer.store(**store_kwargs)
                timestep_idx += 1
    finally:
        for cap in caps:
            cap.release()


def init_replay_buffer(
    state: AppState,
    video_dirs: Union[List[Path], Path],
    expected_generation: Optional[int] = None,
):
    """Build the ReplayBuffer from video files; safe to invoke from a background thread."""
    with state.conversion_lock:
        if expected_generation is not None and state.conversion_status.get("generation") != expected_generation:
            logger.info("skipping superseded replay buffer load (gen=%s)", expected_generation)
            return

        state.video_to_episode.clear()
        state.video_to_path.clear()
        state.video_to_views.clear()
        state.video_to_proprio.clear()
        state.replay_buffer = None

        logger.info("init_replay_buffer started with %s", video_dirs)
        state.conversion_status.update({
            "is_converting": True,
            "progress": 0,
            "total": 0,
            "current_video": "",
            "error": None,
        })

        try:
            buffer_dir = state.buffer_dir
            if buffer_dir.exists():
                shutil.rmtree(buffer_dir)
            buffer_dir.mkdir(parents=True, exist_ok=True)

            if isinstance(video_dirs, Path):
                video_dirs = [video_dirs]

            episodes = _scan_episodes(video_dirs)
            episode_names = sorted(episodes.keys())

            if not episode_names:
                logger.warning("no valid video files found")
                return

            ordered_views: Dict[str, List[Path]] = {}
            num_views = 1
            for ep_name in episode_names:
                view_map = episodes[ep_name]
                ordered = [view_map[k] for k in sorted(view_map.keys())]
                ordered_views[ep_name] = ordered
                num_views = max(num_views, len(ordered))

            state.num_views = num_views
            logger.info("detected %d episodes with %d view(s)", len(episode_names), num_views)

            proprio_dim, episode_actions = _scan_npz_metadata(state, video_dirs)

            frame_height: Optional[int] = None
            frame_width: Optional[int] = None
            channels: Optional[int] = None
            for ep_name in episode_names:
                first_video = ordered_views[ep_name][0]
                cap = cv2.VideoCapture(str(first_video))
                ret, frame = cap.read()
                cap.release()
                if ret:
                    frame_height, frame_width, channels = frame.shape
                    break

            if frame_height is None or frame_width is None or channels is None:
                state.conversion_status["error"] = "Could not decode frames from any video file"
                logger.warning("could not read any video files")
                return

            max_frames = 1
            for ep_name in episode_names:
                for vf in ordered_views[ep_name]:
                    max_frames = max(max_frames, get_frame_count(vf))

            fields = dict(
                images=("uint8", (channels, num_views, frame_height, frame_width)),
                text=("int", (32,)),
                internal=("float", (32,)),
                actions=("float", (16, 6)),
                reward="float",
                returns=("float", (), float("nan")),
                value=("float", (), float("nan")),
                advantages=("float", (), float("nan")),
                advantage_quantiles=("float", (), float("nan")),
                expert_segment="bool",
            )
            if proprio_dim > 0:
                fields["proprio"] = ("float", (proprio_dim,))

            state.replay_buffer = ReplayBuffer(
                str(buffer_dir),
                max_episodes=len(episode_names),
                max_timesteps=max_frames,
                meta_fields=dict(
                    task_id=("int", (), -1),
                    fail="bool",
                    task_completed=("int", (), -1),
                    marked_timestep=("int", (), -1),
                    invalidated="bool",
                    recap_step=("int", (), -1),
                    is_expert_intervention="bool",
                ),
                fields=fields,
            )

            state.conversion_status["total"] = len(episode_names)

            for ep_idx, ep_name in enumerate(episode_names):
                state.conversion_status["current_video"] = ep_name
                state.conversion_status["progress"] = ep_idx

                views = ordered_views[ep_name]
                state.video_to_episode[ep_name] = ep_idx
                state.video_to_views[ep_name] = views
                state.video_to_path[ep_name] = views[0]
                for view_idx, path in enumerate(views):
                    state.video_to_path[path.name] = path
                    # Preserve legacy `{ep_name}.{view_idx}.mp4` lookup alias
                    state.video_to_path[f"{ep_name}.{view_idx}{path.suffix}"] = path

                raw_proprio = state.video_to_proprio.get(ep_name)
                ep_proprio = torch.tensor(raw_proprio, dtype=torch.float32) if raw_proprio is not None else None
                ep_actions = episode_actions.get(ep_name)

                _store_episode(
                    state=state,
                    view_paths=views,
                    ep_name=ep_name,
                    ep_proprio=ep_proprio,
                    ep_actions=ep_actions,
                    num_views=num_views,
                    proprio_dim=proprio_dim,
                    frame_height=frame_height,
                    frame_width=frame_width,
                    channels=channels,
                    max_frames=max_frames,
                )
        except Exception as exc:
            state.conversion_status["error"] = str(exc)
            logger.exception("init_replay_buffer failed")
        finally:
            state.conversion_status["is_converting"] = False
            state.conversion_status["progress"] = len(state.video_to_episode) if state.replay_buffer is not None else 0
            logger.info("ReplayBuffer initialization complete (%d episodes)", len(state.video_to_episode))
