import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from pi_zero_pytorch.labeller.app import create_app
from pi_zero_pytorch.labeller.config import load_recap_config
from pi_zero_pytorch.labeller.networks import VALUE_NETWORK_CONFIGS, SmallValueNetwork
from pi_zero_pytorch.labeller.sim_engine import _synthesize_episode_video
from pi_zero_pytorch.labeller.state import AppState
from pi_zero_pytorch.labeller.storage import frame_cache_key, init_replay_buffer


def _make_sample_folder(base: Path, num_episodes: int = 2, num_views: int = 2, with_proprio: bool = True) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    for ep in range(num_episodes):
        for view in range(num_views):
            _synthesize_episode_video(base / f"episode_{ep}.{view}.mp4", episode_idx=ep, view_idx=view, num_frames=12, fps=10)
        if with_proprio:
            t_len = 12
            proprio = np.stack([
                np.sin(np.linspace(0, np.pi, t_len) + j) for j in range(4)
            ], axis=-1).astype(np.float32)
            actions = np.linspace(-0.5, 0.5, t_len * 6, dtype=np.float32).reshape(t_len, 6)
            np.savez(base / f"episode_{ep}.npz", proprio=proprio, actions=actions)
    (base / "viewpoints.json").write_text(json.dumps({"viewpoints": {"0": "overhead", "1": "wrist"}}))
    return base


def _make_app_state(tmp_path: Path, video_dir: Path | None = None, recap_workspace: Path | None = None) -> AppState:
    state = AppState(
        cache_dir=tmp_path / "cache",
        buffer_dir=tmp_path / "buffer",
        recap_workspace=recap_workspace,
        recap_config=load_recap_config(workspace=recap_workspace),
        device=torch.device("cpu"),
        fast_mock=False,
    )
    state.value_network = SmallValueNetwork(**VALUE_NETWORK_CONFIGS["mock"]).to(state.device)
    state.active_value_network_name = "mock-init"
    if video_dir is not None:
        state.video_dirs = [video_dir]
        init_replay_buffer(state, [video_dir])
    return state


def test_app_instance_isolation_and_system_endpoints(tmp_path):
    vdir = _make_sample_folder(tmp_path / "videos", num_episodes=2, num_views=2)
    state = _make_app_state(tmp_path, video_dir=vdir)
    client = TestClient(create_app(state))

    info = client.get("/api/system/info").json()
    assert info["mode"] == "standalone"
    assert info["num_views"] == 2
    assert info["has_value_network"] is True

    configs = client.get("/api/training/configs").json()
    assert any(c["id"] == "mock" for c in configs["value"])
    assert any(c["id"] == "small" for c in configs["policy"])

    videos = client.get("/api/videos").json()
    assert len(videos) == 2
    assert videos[0]["num_views"] == 2
    assert len(videos[0]["view_urls"]) == 2
    assert videos[0]["frames"] == 12

    # Serving both views by index works cleanly
    for url in videos[0]["view_urls"]:
        resp = client.get(url)
        assert resp.status_code == 200
        assert len(resp.content) > 0

    # Viewpoints & proprio loaded properly
    vp = client.get("/api/viewpoints").json()
    assert vp["viewpoints"]["0"] == "overhead"
    proprio = client.get("/api/video/episode_0/proprio").json()
    assert proprio["num_dims"] == 4
    assert len(proprio["proprio"]) == 12


def test_labelling_pipeline_bounds_and_export(tmp_path):
    vdir = _make_sample_folder(tmp_path / "videos", num_episodes=2, num_views=1)
    state = _make_app_state(tmp_path, video_dir=vdir)
    client = TestClient(create_app(state))

    # Out-of-bounds timestep returns clean 400
    bad = client.post("/api/label", json={"filename": "episode_0", "timestep": 999, "success": True})
    assert bad.status_code == 400

    # Invalidate before advantages raises 409
    inv_early = client.post("/api/episode/invalidate", json={"filename": "episode_0", "cutoff": 0.0})
    assert inv_early.status_code == 409

    # Assign task & label failure first, then re-label success (verifies stale reward cleared)
    assert client.post("/api/episode/task", json={"filename": "episode_0", "task_id": "mock_task"}).status_code == 200
    fail_res = client.post("/api/label", json={"filename": "episode_0", "timestep": 5, "success": False, "penalty": -20.0})
    assert fail_res.status_code == 200
    fail_returns = fail_res.json()["returns"]
    assert fail_returns[5] < 0.0

    succ_res = client.post("/api/label", json={"filename": "episode_0", "timestep": 8, "success": True, "penalty": -20.0})
    assert succ_res.status_code == 200
    succ_returns = succ_res.json()["returns"]
    assert succ_returns[8] == pytest.approx(0.0)
    # Old failure reward at t=5 was cleared
    assert float(state.replay_buffer.data["reward"][0, 5]) == pytest.approx(0.0)

    # Value -> Advantage -> Quantiles -> Invalidate
    val_res = client.post("/api/episode/value/calculate", json={"filename": "episode_0"})
    assert val_res.status_code == 200
    assert len(val_res.json()["value"]) == 9

    adv_res = client.post("/api/episode/advantage/calculate", json={"filename": "episode_0", "gamma": 0.99, "lam": 0.95})
    assert adv_res.status_code == 200
    advs = adv_res.json()["advantages"]
    assert len(advs) == 9

    q_res = client.post("/api/advantage/quantiles")
    assert q_res.status_code == 200
    assert q_res.json()["count"] == 9

    # Intervention pins prefix quantiles to 1.0, and clearing removes expert flag
    int_res = client.post("/api/label/intervention", json={"filename": "episode_0", "timestep": 3})
    assert int_res.status_code == 200
    assert int_res.json()["advantage_quantiles"][:4] == [1.0, 1.0, 1.0, 1.0]

    clear_res = client.post("/api/label/intervention/clear", json={"filename": "episode_0"})
    assert clear_res.status_code == 200
    assert clear_res.json()["is_expert_intervention"] is False

    # Action read/write validation
    act_get = client.get("/api/video/episode_0/action/2").json()
    assert len(act_get["action"]) == 6
    assert client.post("/api/video/episode_0/action/2", json={"filename": "episode_0", "timestep": 2, "action": [1.0, 2.0]}).status_code == 400
    assert client.post("/api/video/episode_0/action/2", json={"filename": "episode_0", "timestep": 2, "action": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}).status_code == 200
    assert client.get("/api/video/episode_0/action/2").json()["action"] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], abs=1e-5)

    # Streaming ZIP export
    exp = client.get("/api/export")
    assert exp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exp.content)) as zf:
        assert set(zf.namelist()) == {"data.npz", "meta_data.npz", "metadata.json"}
        meta_json = json.loads(zf.read("metadata.json"))
        assert "episode_0" in meta_json["video_to_index"]

    # Reset clears everything including reward
    assert client.post("/api/label/reset", json={"filename": "episode_0"}).status_code == 200
    labels = client.get("/api/labels").json()
    assert labels["episode_0"]["task_completed"] == -1
    assert np.all(state.replay_buffer.data["reward"][0] == 0.0)


def test_frame_extraction_cache_isolation_and_path_traversal(tmp_path):
    dir_a = _make_sample_folder(tmp_path / "batch_a", num_episodes=1, num_views=1, with_proprio=False)
    dir_b = _make_sample_folder(tmp_path / "batch_b", num_episodes=1, num_views=1, with_proprio=False)

    # Identical filenames in different folders must get distinct cache keys
    assert frame_cache_key(dir_a / "episode_0.0.mp4") != frame_cache_key(dir_b / "episode_0.0.mp4")

    ws = tmp_path / "ws"
    ws.mkdir()
    state = _make_app_state(tmp_path, video_dir=dir_a, recap_workspace=ws)
    client = TestClient(create_app(state))

    # Frames endpoint extracts & serves valid JPEGs; unknown video returns 404
    frames_res = client.get("/api/video/episode_0/frames")
    assert frames_res.status_code == 200
    frames = frames_res.json()["frames"]
    assert len(frames) > 0
    assert client.get(frames[0][0]).status_code == 200
    assert client.get("/api/video/does_not_exist/frames").status_code == 404

    # Path traversal blocked across all workspace/video endpoints
    assert client.post("/api/value/networks/load", json={"filename": "../../etc/passwd"}).status_code == 400
    assert client.post("/api/recap/specialize", json={"task_name": "../escape"}).status_code == 400
    assert client.post("/api/recap/load_data", json={"task_name": "mock_task", "iter_id": 0, "data_id": "../secret"}).status_code == 400


def test_recap_lifecycle_and_training_error_recovery(tmp_path):
    ws = tmp_path / "recap_ws"
    ws.mkdir()
    custom_cfg = {
        "tasks": {
            "custom_pick": {"max_episode_length": 100},
        },
        "task_fail_penalty": -25,
    }
    (ws / "recap_config.json").write_text(json.dumps(custom_cfg))

    vdir = _make_sample_folder(tmp_path / "vids", num_episodes=1, num_views=1, with_proprio=False)
    state = _make_app_state(tmp_path, video_dir=vdir, recap_workspace=ws)
    client = TestClient(create_app(state))

    # Workspace-level recap_config.json takes precedence
    tasks = client.get("/api/tasks").json()
    assert [t["id"] for t in tasks] == ["custom_pick"]

    # Training small value network with ZERO labelled episodes must NOT hang is_training=True
    assert client.post("/api/value/train", json={"config": "small"}).status_code == 200
    for _ in range(50):
        status = client.get("/api/training/status").json()
        if not status["is_training"]:
            break
        time.sleep(0.05)
    assert status["is_training"] is False
    assert status["completed"] is False
    assert status["error"] is not None

    # Full RECAP API lifecycle
    assert client.post("/api/recap/pretrain").status_code == 200
    assert client.post("/api/recap/specialize", json={"task_name": "custom_pick"}).status_code == 200
    assert client.post("/api/recap/collect", json={"task_name": "custom_pick", "iter_id": 0}).status_code == 200
    assert client.post("/api/recap/iterate", json={"task_name": "custom_pick", "iter_id": 0}).status_code == 200

    recap_state = client.get("/api/recap/state").json()
    assert recap_state["pretrained"]["actor"] is True
    assert len(recap_state["tasks"][0]["iterations"]) == 2


def test_server_hardening_health_caching_concurrency_and_ws(tmp_path):
    ws = tmp_path / "hardened_ws"
    ws.mkdir()
    vdir = _make_sample_folder(tmp_path / "vids", num_episodes=2, num_views=2)
    state = _make_app_state(tmp_path, video_dir=vdir, recap_workspace=ws)
    app = create_app(state)

    with TestClient(app) as client:
        # 1. Health endpoint + security & observability headers
        health = client.get("/api/health")
        assert health.status_code == 200
        hbody = health.json()
        assert hbody["status"] == "ok"
        assert hbody["mode"] == "recap"
        assert hbody["uptime_s"] >= 0.0
        assert hbody["active_job"] is None
        assert health.headers["x-content-type-options"] == "nosniff"
        assert health.headers["referrer-policy"] == "same-origin"
        assert len(health.headers["x-request-id"]) == 12
        assert float(health.headers["x-process-time-ms"]) >= 0.0

        # 2. Smart Cache-Control & video range headers
        ui_res = client.get("/ui/styles.css")
        assert ui_res.status_code == 200
        assert ui_res.headers.get("cache-control") == "no-cache"

        frames_res = client.get("/api/video/episode_0/frames")
        assert frames_res.status_code == 200
        first_frame_url = frames_res.json()["frames"][0][0]
        cache_res = client.get(first_frame_url)
        assert cache_res.status_code == 200
        assert "immutable" in cache_res.headers.get("cache-control", "")

        vid_res = client.get("/videos/episode_0/view/0")
        assert vid_res.status_code == 200
        assert vid_res.headers.get("accept-ranges") == "bytes"

        # 3. GZip compression on large JSON payload
        labels_res = client.get("/api/labels", headers={"Accept-Encoding": "gzip"})
        assert labels_res.status_code == 200
        assert "episode_0" in labels_res.json()

        # 4. Exclusive recap_lock prevents concurrent GPU/MPS job collisions with 409
        state.recap_lock.acquire()
        state.active_job = {"op": "iterate", "label": "RECAP -> I1", "status": "running"}
        try:
            conflict = client.post("/api/recap/pretrain")
            assert conflict.status_code == 409
            cbody = conflict.json()
            assert "already running" in cbody["error"]
            assert "request_id" in cbody
        finally:
            state.active_job = None
            state.recap_lock.release()

        # 5. Fast .meta.json sidecar value network listing (no torch.load required)
        vn_dir = ws / "value_networks"
        vn_dir.mkdir(parents=True, exist_ok=True)
        (vn_dir / "nano_20260101_000000.pt").write_bytes(b"placeholder-not-unpickled")
        (vn_dir / "nano_20260101_000000.meta.json").write_text(json.dumps({
            "config_name": "nano",
            "epochs": 5,
            "final_loss": 0.1234,
            "val_loss": 0.15,
            "timestamp": "20260101_000000",
        }))
        nets = client.get("/api/value/networks/list").json()
        assert len(nets) == 1
        assert nets[0]["config_name"] == "nano"
        assert nets[0]["final_loss"] == pytest.approx(0.1234)

        # 6. WebSocket snapshot + ping/pong heartbeat
        with client.websocket_connect("/ws/training") as ws_conn:
            snap = json.loads(ws_conn.receive_text())
            assert snap["type"] == "snapshot"
            assert "training_state" in snap
            assert "conversion_status" in snap

            ws_conn.send_text('{"type":"ping"}')
            pong = json.loads(ws_conn.receive_text())
            assert pong["type"] == "pong"
