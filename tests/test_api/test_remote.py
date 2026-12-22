"""Chế độ remote: máy chủ web xếp hàng, worker GPU (src/worker.py) nhận việc qua API, gửi kết quả theo phần."""

import io
import json
import zipfile

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from src.config import get_settings
from src.main import app
from src.services import nuscenes_data, privacy, projects, remote, users
from src.services.chunked import ChunkedUploads, UploadError
from src.services.projects import ProjectError, ProjectManager, ProjectOptions
from src.services.users import UserStore
from src.worker import Worker, fatal_gpu_error
from tests.test_services.test_projects import demo_image

TOKEN = "tok-123"


@pytest.fixture
def cfg(config):
    c = config.model_copy(deep=True)
    c.detection.detectors = ["demo"]
    return c


@pytest.fixture
def server(tmp_path, cfg, monkeypatch):
    """Máy chủ ở chế độ remote: không tự xử lý, chỉ xếp hàng."""
    s = get_settings()
    monkeypatch.setattr(s, "processing_mode", "remote")
    monkeypatch.setattr(s, "worker_token", TOKEN)
    monkeypatch.setattr(s, "worker_lease_s", 600)
    m = ProjectManager(tmp_path / "server", lambda: cfg, mm3d_python=str(tmp_path / "no-mm3d"), remote=True)
    monkeypatch.setattr(projects, "_manager", m)
    monkeypatch.setattr(users, "_store", UserStore(tmp_path / "users.json"))
    return m


@pytest.fixture
def worker(tmp_path, cfg, monkeypatch):
    """Worker chạy trong cùng tiến trình, gọi API qua TestClient (không mạng)."""
    w = Worker("http://testserver", TOKEN, tmp_path / "worker", "pc-test", poll_s=0, client=TestClient(app))
    monkeypatch.setattr(w, "manager", lambda: ProjectManager(w.root, lambda: cfg))
    return w


@pytest_asyncio.fixture
async def api(server):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


def _images(tmp_path, n=3) -> list[bytes]:
    out = []
    for i in range(n):
        f = tmp_path / f"in{i}.jpg"
        demo_image(f, with_car=i != 1)
        out.append(f.read_bytes())
    return out


async def _chunked(api, name: str, data: bytes, chunk: int) -> str:
    r = await api.post("/api/v1/uploads", json={"name": name, "size": len(data)})
    assert r.status_code == 200, r.text
    uid = r.json()["id"]
    for i in range(0, len(data), chunk):
        assert (await api.put(f"/api/v1/uploads/{uid}/{i // chunk}", content=data[i : i + chunk])).status_code == 200
    return uid


@pytest.mark.asyncio
async def test_project_runs_on_worker_end_to_end(api, server, worker, tmp_path):
    imgs = _images(tmp_path)
    # Ảnh đầu tải theo phần (file lớn), hai ảnh còn lại tải thường
    uid = await _chunked(api, "a.jpg", imgs[0], chunk=1000)
    r = await api.post("/api/v1/projects", data={"name": "Thử remote", "upload_ids": [uid], "sequential": "false"},
                       files=[("files", ("b.jpg", imgs[1], "image/jpeg")), ("files", ("c.jpg", imgs[2], "image/jpeg"))])  # fmt: skip
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["status"] == "queued" and not server._queued  # máy chủ không tự chạy
    assert "chờ máy xử lý" in p["message"]
    assert sorted(p["uploads"]) == ["a.jpg", "b.jpg", "c.jpg"]

    assert worker.run_once() is True
    p = server.get(p["id"])
    assert p.status == "ready" and p.kind == "images" and p.worker == {}
    assert [s.status for s in p.steps] == ["done", "done"]
    frames = (await api.get(f"/p/{p.id}/api/v1/frames")).json()
    assert len(frames) == 3
    assert worker.run_once() is False  # hết việc
    assert (worker.root / f"{p.id}.sync.json").exists()  # worker giữ bản sao để lần sau chỉ tải file đổi


@pytest.mark.asyncio
async def test_worker_api_requires_token_and_remote_mode(api, server, monkeypatch):
    assert (await api.post("/api/v1/worker/claim", json={})).status_code == 401
    bad = {"Authorization": "Bearer nope"}
    assert (await api.post("/api/v1/worker/claim", json={}, headers=bad)).status_code == 401
    ok = {"Authorization": f"Bearer {TOKEN}"}
    assert (await api.post("/api/v1/worker/claim", json={}, headers=ok)).status_code == 204  # chưa có việc
    monkeypatch.setattr(get_settings(), "processing_mode", "local")
    assert (await api.post("/api/v1/worker/claim", json={}, headers=ok)).status_code == 404


def test_lease_expiry_reassigns_and_rejects_old_worker(server, tmp_path, monkeypatch):
    f = tmp_path / "x.jpg"
    demo_image(f)
    p = server.create("Lease", [f])
    server.enqueue(p.id)
    first = remote.claim(server, "pc-1", lease_s=600)
    assert first.id == p.id and remote.claim(server, "pc-2", lease_s=600) is None  # đang có người giữ
    old = first.worker["lease"]
    monkeypatch.setattr(remote, "_now", lambda: first.worker["heartbeat_at"] + 601)
    second = remote.claim(server, "pc-2", lease_s=600)
    assert second.worker["id"] == "pc-2" and second.worker["lease"] != old
    with pytest.raises(ProjectError) as e:
        remote.heartbeat(server, p.id, old, {"progress": 0.5})
    assert e.value.code == "LEASE_LOST"
    remote.fail(server, p.id, second.worker["lease"], "hết VRAM")
    p = server.get(p.id)
    assert p.status == "error" and "hết VRAM" in p.message
    # Chạy lại: xếp hàng lại; đang xử lý thì không cho xếp việc khác
    server.enqueue(p.id)
    remote.claim(server, "pc-3", lease_s=600)
    with pytest.raises(ProjectError):
        server.enqueue(p.id, task="relabel")


def _zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in entries.items():
            z.writestr(k, v)
    return buf.getvalue()


def test_result_rejects_unsafe_paths_and_keeps_server_settings(server, tmp_path):
    f = tmp_path / "x.jpg"
    demo_image(f)
    p = server.create("Kết quả", [f])
    server.enqueue(p.id)
    lease = remote.claim(server, "pc", 600).worker["lease"]
    ws = server.dir(p.id) / "workspace"
    ws.mkdir(parents=True)
    (ws / "settings.json").write_text('{"propagation.max_keyframes": 25}')  # người dùng đổi cài đặt lúc đang chờ
    for bad in ({"../evil.txt": b"x"}, {"upload/x.jpg": b"x"}):
        z = tmp_path / "bad.zip"
        z.write_bytes(_zip(bad))
        with pytest.raises(ProjectError) as e:
            remote.apply_result(server, p.id, lease, z)
        assert e.value.code == "BAD_RESULT"
    assert not (tmp_path / "evil.txt").exists() and (server.dir(p.id) / "upload" / "x.jpg").exists()
    z = tmp_path / "ok.zip"
    z.write_bytes(_zip({"workspace/settings.json": b"{}", "workspace/frames/a.json": b"{}",
                        "project.json": json.dumps({"status": "ready", "message": None}).encode()}))  # fmt: skip
    p = remote.apply_result(server, p.id, lease, z)
    assert p.status == "ready" and p.worker == {}
    assert (ws / "frames" / "a.json").exists() and json.loads((ws / "settings.json").read_text())  # bản máy chủ


@pytest.mark.asyncio
async def test_relabel_goes_to_worker(api, server, worker, tmp_path):
    files = []
    for i, data in enumerate(_images(tmp_path, 2)):
        f = tmp_path / f"r{i}.jpg"
        f.write_bytes(data)
        files.append(f)
    p = server.create("Áp dụng lại", files, options=ProjectOptions(sequential=False))
    server.enqueue(p.id)
    assert worker.run_once()
    assert (await api.get(f"/p/{p.id}/api/v1/relabel")).json()["state"] == "idle"
    r = (await api.post(f"/p/{p.id}/api/v1/relabel")).json()
    assert r["state"] == "running" and server.get(p.id).task == "relabel"
    assert worker.run_once()
    st = (await api.get(f"/p/{p.id}/api/v1/relabel")).json()
    assert st["state"] == "done" and server.get(p.id).status == "ready"


@pytest.mark.asyncio
async def test_relabel_on_worker_uses_clicker_settings_and_frames(api, server, worker, tmp_path, monkeypatch):
    from src.api import routes
    from src.services import relabel, ui_settings
    from src.services.users import Collab

    files = []
    for i, data in enumerate(_images(tmp_path, 2)):
        f = tmp_path / f"u{i}.jpg"
        f.write_bytes(data)
        files.append(f)
    p = server.create("Của ai nấy làm", files, options=ProjectOptions(sequential=False))
    server.enqueue(p.id)
    assert worker.run_once()
    store = server.store(p.id)
    a, b = sorted(f.frame_id for f in store.list_frames())
    Collab(store.root).assign([a], "u1")
    Collab(store.root).assign([b], "u2")
    ui_settings.save_user(store.root, "u1", {"propagation.max_keyframes": 35})
    seen = {}
    real = relabel.relabel_auto_frames

    def spy(store, config, *args, **kw):
        seen["min_score"], seen["user"] = config.propagation.max_keyframes, kw.get("user")
        return real(store, config, *args, **kw)

    monkeypatch.setattr(relabel, "relabel_auto_frames", spy)
    monkeypatch.setattr(routes, "_user_id", lambda request: "u1")
    assert (await api.post(f"/p/{p.id}/api/v1/relabel")).json()["state"] == "running"
    assert server.get(p.id).task_args == {"user": "u1", "settings": {"propagation.max_keyframes": 35}}
    monkeypatch.setattr(routes, "_user_id", lambda request: "u2")
    r = await api.post(f"/p/{p.id}/api/v1/relabel")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "RELABEL_BUSY"
    st = (await api.get(f"/p/{p.id}/api/v1/relabel")).json()
    assert st["state"] == "running" and st["other_user"]
    assert worker.run_once()
    assert seen == {"min_score": 35, "user": "u1"}
    assert (await api.get(f"/p/{p.id}/api/v1/relabel")).json()["state"] == "idle"  # xong việc của u1
    monkeypatch.setattr(routes, "_user_id", lambda request: "u1")
    st = (await api.get(f"/p/{p.id}/api/v1/relabel")).json()
    assert st["state"] == "done" and st["result"]["skipped"]["other_user"] == 1


@pytest.mark.asyncio
async def test_env_reports_gpu_worker_status(api, server, worker, tmp_path):
    """Trang Dự án: máy GPU đang nối / đang xử lý dự án nào."""
    assert (await api.get("/api/v1/projects/env")).json()["gpu"] == []
    f = tmp_path / "g.jpg"
    f.write_bytes(_images(tmp_path, 1)[0])
    p = server.create("Có GPU", [f], options=ProjectOptions(sequential=False))
    server.enqueue(p.id)
    assert worker.run_once()
    env = (await api.get("/api/v1/projects/env")).json()
    assert len(env["gpu"]) == 1 and env["gpu"][0]["online"] and env["busy"] == []


def test_chunked_uploads_checks_owner_size_and_completeness(tmp_path):
    up = ChunkedUploads(tmp_path, max_bytes=100)
    with pytest.raises(UploadError):
        up.create("a.mp4", 101, "u1")
    uid = up.create("../a.mp4", 10, "u1")["id"]
    with pytest.raises(UploadError) as e:
        up.put(uid, 0, b"12345", "u2")
    assert e.value.code == "NOT_YOURS"
    up.put(uid, 0, b"12345", "u1")
    with pytest.raises(UploadError) as e:
        up.finish(uid, "u1", tmp_path / "out")
    assert e.value.code == "INCOMPLETE"
    with pytest.raises(UploadError):
        up.put(uid, 1, b"1234567", "u1")  # vượt kích thước khai báo
    up.put(uid, 1, b"67890", "u1")
    out = up.finish(uid, "u1", tmp_path / "out")
    assert out == tmp_path / "out" / "a.mp4" and out.read_bytes() == b"1234567890"  # tên file không ra ngoài thư mục
    with pytest.raises(UploadError):
        up.put("u-../../x", 0, b"", "u1")


@pytest.mark.asyncio
async def test_login_required_isolates_projects_between_accounts(api, server, monkeypatch, tmp_path):
    monkeypatch.setattr(get_settings(), "auth_required", True)
    monkeypatch.setattr(get_settings(), "auth_open_signup", True)
    admin = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    a = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    b = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    async with admin, a, b:
        for c, email in ((admin, "admin@x.vn"), (a, "a@x.vn"), (b, "b@x.vn")):
            assert (
                await c.post("/api/v1/auth/register", json={"email": email, "password": "secret1"})
            ).status_code == 200
        img = _images(tmp_path, 1)[0]
        r = await a.post("/api/v1/projects", data={"name": "Của A"}, files=[("files", ("a.jpg", img, "image/jpeg"))])
        pid = r.json()["id"]
        assert [p["id"] for p in (await a.get("/api/v1/projects")).json()] == [pid]
        assert (await b.get("/api/v1/projects")).json() == []
        for path in (f"/api/v1/projects/{pid}", f"/p/{pid}/api/v1/frames", f"/api/v1/projects/{pid}/members"):
            assert (await b.get(path)).status_code == 403, path
            assert (await a.get(path)).status_code == 200, path
            assert (await admin.get(path)).status_code == 200, path
        assert (await b.delete(f"/api/v1/projects/{pid}")).status_code == 403
        # Workspace chung: chỉ admin
        assert (await b.get("/api/v1/frames")).status_code == 403
        assert (await admin.get("/api/v1/frames")).status_code != 403
        # Phiên tải lên của A, B không dùng được
        r = await a.post("/api/v1/uploads", json={"name": "v.mp4", "size": 4})
        assert (await b.put(f"/api/v1/uploads/{r.json()['id']}/0", content=b"1234")).status_code == 403


def test_blur_cache_key_follows_content_not_path(tmp_path, config):
    cfg = config.privacy.model_copy(update={"enabled": True})
    a, b = tmp_path / "m1" / "x.jpg", tmp_path / "m2" / "deep" / "y.jpg"
    for p in (a, b):
        p.parent.mkdir(parents=True)
        demo_image(p)
    assert privacy._key(a, cfg) == privacy._key(b, cfg)  # máy xử lý và máy chủ cùng khoá
    demo_image(b, with_car=False)
    assert privacy._key(a, cfg) != privacy._key(b, cfg)


def test_warm_store_blurs_every_served_image(server, cfg, tmp_path):
    files = []
    for i, data in enumerate(_images(tmp_path, 2)):
        f = tmp_path / f"w{i}.jpg"
        f.write_bytes(data)
        files.append(f)
    m = ProjectManager(tmp_path / "local", lambda: cfg)
    p = m.run(m.create("Làm mờ", files, options=ProjectOptions(sequential=False)).id)
    store = m.store(p.id)
    pcfg = cfg.privacy.model_copy(update={"enabled": True})
    paths = privacy.project_images(store, m.dataset(p.id)[0])
    assert len(paths) == 2
    seen = []
    assert privacy.warm_store(store, m.dataset(p.id)[0], pcfg, lambda d, t: seen.append((d, t))) == 2
    assert seen[-1] == (2, 2) and len(list((store.root / "anon").glob("*.jpg"))) == 2
    for f in (store.root / "anon").glob("*.jpg"):
        f.unlink()
    assert privacy.warm_store(store, m.dataset(p.id)[0], pcfg, workers=3) == 2  # chạy song song cho cùng kết quả
    assert len(list((store.root / "anon").glob("*.jpg"))) == 2


@pytest.mark.asyncio
async def test_status_does_not_warn_about_blur_libs_in_remote_mode(api, server, monkeypatch):
    from src.services import privacy as priv

    monkeypatch.setattr(priv, "readiness", lambda cfg: {"enabled": True, "fail_closed": True, "ready": False,
                                                         "missing": ["open-image-models"]})  # fmt: skip
    r = (await api.get("/api/v1/status")).json()["privacy"]
    assert r["ready"] and r["by_worker"] and r["missing"] == []
    monkeypatch.setattr(get_settings(), "processing_mode", "local")
    assert (await api.get("/api/v1/status")).json()["privacy"]["ready"] is False


async def _ready_project(server, worker, tmp_path, n=2):
    files = []
    for i, data in enumerate(_images(tmp_path, n)):
        f = tmp_path / f"t{i}.jpg"
        f.write_bytes(data)
        files.append(f)
    p = server.create("Việc nền", files, options=ProjectOptions(sequential=False))
    server.enqueue(p.id)
    assert worker.run_once()
    assert server.get(p.id).status == "ready"
    return p.id


@pytest.mark.asyncio
async def test_gpu_propagation_goes_to_worker_and_locks_frames(api, server, worker, tmp_path, monkeypatch):
    from src.models.schemas import PropagateResponse
    from src.services import sequence

    worker._caps = {"dam4sam": ["thiếu repo DAM4SAM"]}  # máy GPU chưa cài: không cho chọn, nói rõ lý do
    pid = await _ready_project(server, worker, tmp_path)
    eng = {e["id"]: e for e in (await api.get(f"/p/{pid}/api/v1/propagation/engines")).json()}
    assert not eng["dam4sam"]["available"] and "thiếu repo DAM4SAM" in eng["dam4sam"]["reason"]
    worker._caps = {"dam4sam": []}
    worker.run_once()  # hỏi việc (không có) kèm khả năng mới
    store = server.store(pid)
    fid = store.frame_ids()[0]
    f = store.load_frame(fid)
    f.status = "approved"
    store.save_frame(f)
    # DAM4SAM không cài trên máy chủ web vẫn chọn được: worker GPU đã cài
    eng = {e["id"]: e for e in (await api.get(f"/p/{pid}/api/v1/propagation/engines")).json()}
    assert eng["dam4sam"]["available"]
    r = await api.post(f"/p/{pid}/api/v1/frames/{fid}/propagate", json={"engine": "dam4sam"})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "USE_BACKGROUND"
    r = (await api.post(f"/p/{pid}/api/v1/frames/{fid}/propagate-async", json={"engine": "dam4sam"})).json()
    p = server.get(pid)
    assert r["state"] == "running" and p.task == "propagate" and p.task_args["engine"] == "dam4sam"
    seen = {}

    def fake_propagate(store, source, cfg, frame_id, max_frames):
        seen.update(flow=cfg.propagation.flow, frame_id=frame_id)
        others = [x for x in store.frame_ids() if x != frame_id]
        for x in (frame_id, others[0]):  # worker ghi lại cả frame người dùng đang sửa và một frame khác
            f = store.load_frame(x)
            f.status = "approved"
            store.save_frame(f)
        seen["other"] = others[0]
        mine = server.store(pid).load_frame(frame_id)  # người dùng sửa trên máy chủ trong lúc worker đang chạy
        mine.status = "rejected"
        server.store(pid).save_frame(mine)
        return PropagateResponse(keyframe_id=frame_id, frames_updated=["x"], objects_propagated=3)

    monkeypatch.setattr(sequence, "propagate_from", fake_propagate)
    # Việc nền đang chờ worker: vẫn sửa frame được (kết quả gộp từng file, giữ phần người dùng sửa)
    r = await api.post(f"/p/{pid}/api/v1/frames/{fid}/reopen")
    assert r.status_code == 200, r.text
    assert worker.run_once()
    assert seen["flow"] == sequence.ENGINES["dam4sam"]["flow"] and seen["frame_id"] == fid
    st = (await api.get(f"/p/{pid}/api/v1/propagation/job")).json()
    assert st["state"] == "done" and st["result"]["objects_propagated"] == 3 and st["result"]["engine"] == "dam4sam"
    p = server.get(pid)
    assert p.stats.get("kept_user_edits") == 1
    assert server.store(pid).load_frame(fid).status == "rejected"  # bản người dùng sửa trong lúc chạy thắng
    assert server.store(pid).load_frame(seen["other"]).status == "approved"  # frame khác lấy bản worker


@pytest.mark.asyncio
async def test_eval_and_build3d_go_to_worker(api, server, worker, tmp_path, monkeypatch):
    import src.api.routes3d as r3d
    from src.services import temporal_eval

    pid = await _ready_project(server, worker, tmp_path, n=1)
    monkeypatch.setattr(temporal_eval, "gt_frames", lambda store: 5)
    monkeypatch.setattr(nuscenes_data, "NuScenesMini", lambda root, version: object())  # ảnh rời: không có bảng
    monkeypatch.setattr(temporal_eval, "evaluate", lambda *a, **k: {"fake": True})
    monkeypatch.setattr(temporal_eval, "summary_rows", lambda out: {"rows": [1, 2]})
    r = (await api.post(f"/p/{pid}/api/v1/eval-temporal")).json()
    assert r["state"] == "running" and server.get(pid).task == "eval_temporal"
    assert worker.run_once()
    assert (await api.get(f"/p/{pid}/api/v1/eval-temporal")).json()["job"]["result"] == {"rows": [1, 2]}

    # Mô hình 3D: chỉ nhận mô hình dự án có dự đoán; worker chạy build_model3d với ProjectManager của worker
    assert (await api.post(f"/p/{pid}/api/v1/3d/models/pointpillars/build")).status_code == 404
    preds = server.dir(pid) / "work3d" / "preds" / "pointpillars" / "pred_instances_3d" / "results_nusc.json"
    preds.parent.mkdir(parents=True)
    preds.write_text('{"results": {}}')
    r = (await api.post(f"/p/{pid}/api/v1/3d/models/pointpillars/build")).json()
    assert r["state"] == "running" and server.get(pid).task_args == {"model": "pointpillars"}
    seen = {}

    def fake_build(store, config, model, raw_file, combo, root, version, pid_, progress, manager=None):
        seen.update(model=model, raw=raw_file.exists(), worker_root=manager.root == worker.root)
        progress(0.5, "giữa chừng")
        return {"frames": 0}

    monkeypatch.setattr(r3d, "build_model3d", fake_build)
    assert worker.run_once()
    assert seen == {"model": "pointpillars", "raw": True, "worker_root": True}
    st = (await api.get(f"/p/{pid}/api/v1/3d/models/build")).json()
    assert st["state"] == "done" and st["result"] == {"frames": 0}


@pytest.mark.asyncio
async def test_worker_task_error_is_reported(api, server, worker, tmp_path, monkeypatch):
    from src.services import temporal_eval

    pid = await _ready_project(server, worker, tmp_path, n=1)

    def boom(*a, **k):
        raise RuntimeError("thiếu GT")

    monkeypatch.setattr(temporal_eval, "gt_frames", lambda store: 5)
    monkeypatch.setattr(nuscenes_data, "NuScenesMini", lambda root, version: object())  # ảnh rời: không có bảng
    monkeypatch.setattr(temporal_eval, "evaluate", boom)
    await api.post(f"/p/{pid}/api/v1/eval-temporal")
    assert worker.run_once()
    st = (await api.get(f"/p/{pid}/api/v1/eval-temporal")).json()["job"]
    assert st["state"] == "error" and "thiếu GT" in st["message"]


@pytest.mark.asyncio
async def test_env_reports_worker_not_server_libs(api, server, worker):
    # Máy chủ web không cài torch / ultralytics là bình thường: trang Dự án báo theo worker đang nối
    env = (await api.get("/api/v1/projects/env")).json()
    assert env["remote"] and env["workers"] == 0 and env["missing_2d"] == []
    worker._caps = {"dam4sam": ["x"], "missing_2d": ["ultralytics"], "mm3d": False}
    worker.run_once()
    env = (await api.get("/api/v1/projects/env")).json()
    assert env["workers"] == 1 and env["missing_2d"] == ["ultralytics"] and env["mm3d"] is False
    worker._caps = None  # tự tính trên máy này (detector demo không cần thư viện)
    worker.run_once()
    env = (await api.get("/api/v1/projects/env")).json()
    assert env["missing_2d"] == [] and "python" not in env  # không lộ đường dẫn máy chủ cho client


def test_video_label_step_reports_progress(tmp_path, cfg):
    # Video: bước Gán nhãn 2D cập nhật tiến độ theo từng keyframe (trước đây đứng ở 0% tới khi xong)
    from src.services import video as video_service

    seen = []
    orig = video_service._process_video

    def spy(store, ens, config, vid, progress=None):
        def cb(done, total):
            seen.append((done, total))
            progress(done, total)

        return orig(store, ens, config, vid, progress=cb)

    import unittest.mock as um

    m = ProjectManager(tmp_path / "local", lambda: cfg)
    files = []
    for i, data in enumerate(_images(tmp_path, 3)):
        f = tmp_path / f"v{i}.jpg"
        f.write_bytes(data)
        files.append(f)
    p = m.create("Tiến độ", files, options=ProjectOptions(sequential=True))
    with um.patch.object(video_service, "_process_video", spy):
        m.run(p.id)
    p = m.get(p.id)
    assert p.status == "ready" and seen and seen[-1][0] == seen[-1][1]


@pytest.mark.asyncio
async def test_labels_sent_before_blurring_the_rest(api, server, worker, tmp_path, cfg, monkeypatch):
    # Video: worker làm mờ ảnh keyframe, gửi nhãn lên (người dùng duyệt / sửa được ngay), rồi mới làm mờ ảnh còn lại
    cfg.privacy.enabled = True
    files = []
    for i, data in enumerate(_images(tmp_path, 12)):
        f = tmp_path / f"s{i:02d}.jpg"
        f.write_bytes(data)
        files.append(f)
    p = server.create("Gửi sớm", files, options=ProjectOptions(sequential=True))
    server.enqueue(p.id)
    real = privacy.warm_store
    during = {}

    def spy(store, dataroot, pcfg, progress=lambda d, t: None, paths=None, workers=1):
        during.setdefault("calls", []).append(len(paths or []))
        if len(during["calls"]) == 2:  # đang làm mờ phần còn lại: máy chủ đã có nhãn
            q = server.get(p.id)
            during["status"], during["ready"] = q.status, q.worker.get("labels_ready")
            during["frames"] = len(server.store(p.id).frame_ids())
        return real(store, dataroot, pcfg, progress, paths=paths, workers=workers)

    monkeypatch.setattr(privacy, "warm_store", spy)
    assert worker.run_once()
    q = server.get(p.id)
    st = server.store(p.id)
    info = (during, q.kind, q.status, q.message, len(privacy.keyframe_images(st, server.dataset(p.id)[0])),
            len(privacy.project_images(st, server.dataset(p.id)[0])))  # fmt: skip
    assert len(during["calls"]) == 2, info
    assert during["status"] == "processing" and during["ready"] and during["frames"] > 0
    assert during["calls"][1] > 0  # có ảnh ngoài keyframe
    q = server.get(p.id)
    assert q.status == "ready" and q.worker == {}
    store = server.store(p.id)
    served = privacy.project_images(store, server.dataset(p.id)[0])
    anon = {x.name for x in (store.root / "anon").glob("*.jpg")}
    assert len(anon) == len({privacy._key(x, cfg.privacy) for x in served})  # đủ mọi ảnh, kể cả phần gửi sau


def test_edit_allowed_once_labels_are_back(server, tmp_path):
    from src.api.auth_middleware import busy_on_worker

    f = tmp_path / "x.jpg"
    demo_image(f)
    p = server.create("Khoá", [f])
    server.enqueue(p.id)
    path = f"/p/{p.id}/api/v1/frames/abc/actions"
    assert busy_on_worker(path, "POST").status_code == 409
    q = remote.claim(server, "pc", 600)
    q.worker["labels_ready"] = True
    server.save(q)
    assert busy_on_worker(path, "POST") is None


def test_parallel_blur_of_identical_images(tmp_path, config):
    # Ảnh trùng nội dung (camera đứng yên) làm mờ song song: cùng khoá cache, không được lỗi file tạm
    from concurrent.futures import ThreadPoolExecutor

    pcfg = config.privacy.model_copy(update={"enabled": True})
    files = []
    for i in range(16):
        f = tmp_path / f"same{i}.jpg"
        demo_image(f)
        files.append(f)
    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(lambda f: privacy.anonymized_path(tmp_path / "cache", f, pcfg), files))
    assert len({str(p) for p in out}) == 1 and out[0].exists()
    assert not list((tmp_path / "cache" / "anon").glob("*.tmp"))


@pytest.mark.asyncio
async def test_background_task_sends_labels_only(api, server, worker, tmp_path, cfg, monkeypatch):
    # "Áp dụng lại" không đổi ảnh: worker chỉ gửi nhãn, máy chủ giữ ảnh / ảnh làm mờ đang có (đĩa máy chủ nhỏ)
    cfg.privacy.enabled = True
    files = []
    for i, data in enumerate(_images(tmp_path, 6)):
        f = tmp_path / f"b{i}.jpg"
        f.write_bytes(data)
        files.append(f)
    p = server.create("Chỉ gửi nhãn", files, options=ProjectOptions(sequential=True))
    server.enqueue(p.id)
    assert worker.run_once()
    root = server.dir(p.id)
    before = sorted(x.relative_to(root).as_posix() for x in root.rglob("*")
                    if x.is_file() and x.parts[-3:-1] != ("workspace", "frames"))  # fmt: skip
    sent = []
    real_upload = worker.upload

    def spy(path):
        with zipfile.ZipFile(path) as z:
            sent.extend(z.namelist())
        return real_upload(path)

    monkeypatch.setattr(worker, "upload", spy)
    await api.post(f"/p/{p.id}/api/v1/relabel")
    assert worker.run_once()
    assert sent and not [n for n in sent if n.startswith(("dataset/", "workspace/videos/", "workspace/anon/"))]
    after = {x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file()}
    missing = [x for x in before if x.startswith(("dataset/", "workspace/videos/", "workspace/anon/")) and x not in after]
    assert not missing  # ảnh, ảnh làm mờ vẫn còn trên máy chủ
    assert [x for x in before if x.startswith(("workspace/videos/", "workspace/anon/"))]  # dự án có ảnh để giữ
    st = (await api.get(f"/p/{p.id}/api/v1/relabel")).json()
    assert st["state"] == "done"
    fid = server.store(p.id).frame_ids()[0]
    assert (await api.get(f"/p/{p.id}/api/v1/frames/{fid}/image")).status_code == 200


def test_cleanup_disk_removes_leftovers(server, tmp_path):
    from src.services.chunked import ChunkedUploads

    f = tmp_path / "x.jpg"
    demo_image(f)
    p = server.create("Dọn", [f])
    (server.dir(p.id) / "_incoming" / "workspace").mkdir(parents=True)
    (server.root / "result-abc").mkdir()
    up = ChunkedUploads(server.root, 1 << 20)
    w = up.create("r.zip", 10, "worker")["id"]
    u = up.create("v.mp4", 10, "user:1")["id"]
    gone = remote.cleanup_disk(server)
    assert len(gone) == 3 and not (server.dir(p.id) / "_incoming").exists()
    assert not (server.root / "_uploads" / w).exists() and (server.root / "_uploads" / u).exists()


@pytest.mark.asyncio
async def test_rerun_after_done_does_not_resend_everything(api, server, worker, tmp_path, monkeypatch):
    # "Chạy lại" dự án đã xong mọi bước (lỗi chỉ lúc gửi kết quả): không xếp việc, không tải / gửi lại cả dự án
    pid = await _ready_project(server, worker, tmp_path)
    p = server.get(pid)
    p.status, p.message = "error", "Máy xử lý báo lỗi: hết chỗ"
    server.save(p)
    r = (await api.post(f"/api/v1/projects/{pid}/run")).json()
    assert r["status"] == "ready" and r["message"] is None and worker.run_once() is False
    # Bước sau chưa xong: worker chạy tiếp nhưng không gửi lại ảnh / dataset đã có
    p = server.get(pid)
    p.steps[-1].status = "error"
    server.save(p)
    sent, progress = [], []
    real_upload, real_prog = worker.upload, worker._progress

    def spy(path, label="Đang gửi kết quả lên máy chủ"):
        with zipfile.ZipFile(path) as z:
            sent.extend(z.namelist())
        return real_upload(path, label)

    monkeypatch.setattr(worker, "upload", spy)
    monkeypatch.setattr(worker, "_progress", lambda *a: (progress.append(a), real_prog(*a)))
    await api.post(f"/api/v1/projects/{pid}/run")
    assert worker.run_once()
    assert server.get(pid).status == "ready"
    assert sent and not [n for n in sent if n.startswith(("dataset/", "workspace/videos/"))]
    assert any(a[0].startswith("Đang tải dữ liệu") for a in progress) and any("gửi" in a[0] for a in progress)


@pytest.mark.asyncio
async def test_worker_keeps_copy_and_downloads_only_changed_files(api, server, worker, tmp_path, monkeypatch):
    # Việc thứ hai của cùng dự án: worker giữ bản sao, chỉ tải file đổi (không tải lại ảnh / dataset)
    pid = await _ready_project(server, worker, tmp_path)
    asked = []
    real = worker.download

    def spy(job, dest, paths=None):
        asked.append(paths)
        return real(job, dest, paths)

    monkeypatch.setattr(worker, "download", spy)
    fid = server.store(pid).frame_ids()[0]
    f = server.store(pid).load_frame(fid)
    f.status = "rejected"
    server.store(pid).save_frame(f)  # người dùng sửa một frame trên máy chủ
    await api.post(f"/p/{pid}/api/v1/relabel")
    assert worker.run_once()
    assert len(asked) == 1 and asked[0] is not None
    assert not [x for x in asked[0] if x.startswith(("dataset/", "workspace/videos/", "workspace/anon/"))]
    assert f"workspace/frames/{fid}.json" in asked[0] and "project.json" in asked[0]
    total = sum(1 for x in server.dir(pid).rglob("*") if x.is_file())
    assert len(asked[0]) < total / 2
    assert (worker.root / pid / "workspace" / "frames" / f"{fid}.json").exists()
    # file máy chủ không còn thì bản sao cũng bỏ
    gone = server.store(pid).frame_ids()[-1]
    (server.store(pid).root / "frames" / f"{gone}.json").unlink()
    await api.post(f"/p/{pid}/api/v1/relabel")
    assert worker.run_once()
    assert not (worker.root / pid / "workspace" / "frames" / f"{gone}.json").exists()


@pytest.mark.asyncio
async def test_results_arrive_in_batches_while_labelling(api, server, worker, tmp_path, cfg, monkeypatch):
    # Video dài: người dùng duyệt được các frame đầu trong lúc máy còn gán nhãn phần sau
    import time

    from src import worker as worker_mod
    from src.services import video

    cfg.privacy.enabled = True
    monkeypatch.setattr(worker_mod, "BATCH_S", 0.05)
    monkeypatch.setattr(worker_mod, "BATCH_MIN", 1)
    real_pv = video._process_video

    def slow(store, ens, config, vid, progress=None):
        def prog(done, total):
            time.sleep(0.4)
            if progress:
                progress(done, total)

        return real_pv(store, ens, config, vid, progress=prog)

    monkeypatch.setattr(video, "_process_video", slow)
    files = []
    for i, data in enumerate(_images(tmp_path, 5)):
        f = tmp_path / f"v{i}.jpg"
        f.write_bytes(data)
        files.append(f)
    p = server.create("Theo đợt", files, options=ProjectOptions(sequential=False))
    server.enqueue(p.id)
    seen = []
    real_send = worker._send_batch

    def spy(pid, lease, label):
        real_send(pid, lease, label)
        q = server.get(pid)
        st = server.store(pid)
        root = server.dataset(pid)[0]
        unblurred = [x for x in privacy.keyframe_images(st, root) if privacy.cached_anonymized(st.root, x, cfg.privacy) is None]
        seen.append((q.status, q.worker.get("labels_ready"), len(st.frame_ids()), unblurred))

    monkeypatch.setattr(worker, "_send_batch", spy)
    assert worker.run_once()
    assert seen, "không gửi đợt nào"
    first = seen[0]
    assert first[0] == "processing" and first[1] and 0 < first[2] < 5
    assert all(not s[3] for s in seen)  # mọi keyframe đã gửi đều có ảnh làm mờ
    q = server.get(p.id)
    assert q.status == "ready" and q.worker == {} and len(server.store(p.id).frame_ids()) == 5
    fid = server.store(p.id).frame_ids()[-1]
    assert (await api.get(f"/p/{p.id}/api/v1/frames/{fid}/image")).status_code == 200


@pytest.mark.asyncio
async def test_unblurred_video_image_falls_back_to_nearest_blurred(api, server, worker, tmp_path, cfg, monkeypatch):
    # Ảnh giữa hai keyframe chưa làm mờ (máy chủ web không có mô hình làm mờ): hiện ảnh gần nhất đã làm mờ, không 503
    cfg.privacy.enabled = True
    files = []
    for i, data in enumerate(_images(tmp_path, 6)):
        f = tmp_path / f"w{i}.jpg"
        f.write_bytes(data)
        files.append(f)
    p = server.create("Phát video", files, options=ProjectOptions(sequential=True))
    server.enqueue(p.id)
    assert worker.run_once()
    st = server.store(p.id)
    root = server.dataset(p.id)[0]
    vid = st.list_videos()[0]
    from src.services.pipeline import resolve_image

    entry = next(e for e in vid.timeline if not e.sample_token)
    img = resolve_image(root, st.root, entry.path)
    img.write_bytes(img.read_bytes() + b"\0")  # nội dung đổi: chưa có ảnh làm mờ cho ảnh này
    assert privacy.cached_anonymized(st.root, img, cfg.privacy) is None

    def boom(*a, **k):
        raise RuntimeError("không có mô hình làm mờ")

    monkeypatch.setattr(privacy, "detect_regions", boom)
    r = await api.get(f"/p/{p.id}/api/v1/videos/{vid.video_id}/image", params={"sd": entry.sd_token})
    assert r.status_code == 200 and r.headers.get("x-anon-fallback") == "1" and r.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_public_sample_project_is_read_only_for_other_accounts(api, server, worker, monkeypatch, tmp_path):
    monkeypatch.setattr(get_settings(), "auth_required", True)
    monkeypatch.setattr(get_settings(), "auth_open_signup", True)
    admin = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    a = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    b = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    async with admin, a, b:
        for c, email in ((admin, "admin@x.vn"), (a, "a@x.vn"), (b, "b@x.vn")):
            assert (await c.post("/api/v1/auth/register", json={"email": email, "password": "secret1"})).status_code == 200
        img = _images(tmp_path, 1)[0]
        r = await a.post("/api/v1/projects", data={"name": "Mẫu"}, files=[("files", ("a.jpg", img, "image/jpeg"))])
        pid = r.json()["id"]
        assert worker.run_once()
        assert (await a.post(f"/api/v1/projects/{pid}/public", json={"public": True})).status_code == 403  # chỉ admin
        assert (await admin.post(f"/api/v1/projects/{pid}/public", json={"public": True})).json()["public"] is True
        assert [p["id"] for p in (await b.get("/api/v1/projects")).json()] == [pid]
        frames = await b.get(f"/p/{pid}/api/v1/frames")
        assert frames.status_code == 200 and frames.json()
        fid = frames.json()[0]["frame_id"]
        r = await b.post(f"/p/{pid}/api/v1/frames/{fid}/reopen")
        assert r.status_code == 403 and r.json()["detail"]["code"] == "SAMPLE_READ_ONLY"
        assert (await b.delete(f"/api/v1/projects/{pid}")).status_code == 403
        r = await b.post(f"/api/v1/projects/{pid}/export", params={"format": "coco", "include_pending": "true"})
        assert r.status_code != 403, r.text  # xuất được (dự án thử chưa có frame duyệt: 409)
        assert (await a.post(f"/p/{pid}/api/v1/frames/{fid}/reopen")).status_code == 200  # thành viên vẫn sửa
        await admin.post(f"/api/v1/projects/{pid}/public", json={"public": False})
        assert (await b.get("/api/v1/projects")).json() == []


def test_merge_keeps_user_edits_but_not_server_blurred_images(server, tmp_path):
    # Gộp kết quả: file người dùng sửa sau khi worker nhận việc được giữ; ảnh làm mờ (tên theo nội dung) máy chủ tự tạo
    # trong lúc chờ thì không tính là "người dùng sửa"
    import time

    f = tmp_path / "x.jpg"
    demo_image(f)
    p = server.create("Gộp", [f])
    server.enqueue(p.id)
    q = remote.claim(server, "pc", 600)
    time.sleep(0.01)
    root = server.dir(p.id)
    (root / "workspace" / "anon").mkdir(parents=True, exist_ok=True)
    (root / "workspace" / "anon" / "abc.jpg").write_bytes(b"server")
    (root / "workspace" / "frames").mkdir(parents=True, exist_ok=True)
    (root / "workspace" / "frames" / "f1.json").write_text("user", encoding="utf-8")
    zp = tmp_path / "r.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("project.json", json.dumps({"status": "ready"}))
        z.writestr("workspace/anon/abc.jpg", b"worker")
        z.writestr("workspace/frames/f1.json", "worker")
        z.writestr("workspace/frames/f2.json", "worker")
    out = remote.apply_result(server, p.id, q.worker["lease"], zp, mode="merge")
    assert out.status == "ready" and out.stats.get("kept_user_edits") == 1
    assert (root / "workspace" / "frames" / "f1.json").read_text(encoding="utf-8") == "user"
    assert (root / "workspace" / "frames" / "f2.json").read_text(encoding="utf-8") == "worker"


def test_fatal_gpu_error_only_for_broken_cuda_context():
    """Lỗi CUDA làm hỏng context (worker phải chạy lại tiến trình) khác với hết VRAM (việc sau vẫn chạy được)."""
    assert fatal_gpu_error("AcceleratorError: CUDA error: an illegal memory access was encountered")
    assert fatal_gpu_error("Áp dụng lại cài đặt lỗi: RuntimeError: CUDA error: unspecified launch failure")
    assert not fatal_gpu_error("OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
    assert not fatal_gpu_error("ValueError: Không biết việc x")


@pytest.mark.asyncio
async def test_changed_blur_config_triggers_reblur_task(api, server, worker, tmp_path, cfg, monkeypatch):
    """Cách làm mờ đổi (khoá cache theo cấu hình): máy chủ không gửi bản làm mờ cũ, giao worker việc "anon" làm mờ lại."""
    from src.api import routes

    cfg.privacy.enabled = True
    f = tmp_path / "a.jpg"
    f.write_bytes(_images(tmp_path, 1)[0])
    p = server.create("Ảnh", [f])
    server.enqueue(p.id)
    assert worker.run_once()
    fid = server.store(p.id).frame_ids()[0]
    assert (await api.get(f"/p/{p.id}/api/v1/frames/{fid}/image")).status_code == 200

    cfg.privacy.face_conf = 0.2  # cấu hình làm mờ mới (máy chủ và worker): bản cũ không còn hợp lệ
    monkeypatch.setattr(routes.get_base_config().privacy, "face_conf", 0.2)
    real = privacy.detect_regions

    def boom(*a, **k):  # máy chủ web không có mô hình làm mờ
        raise RuntimeError("không có mô hình làm mờ")

    monkeypatch.setattr(privacy, "detect_regions", boom)
    monkeypatch.setattr(routes, "_REBLUR", {})
    assert (await api.get(f"/p/{p.id}/api/v1/frames/{fid}/image")).status_code == 503
    q = server.get(p.id)
    assert q.status == "queued" and q.task == "anon"
    assert (await api.get(f"/p/{p.id}/api/v1/frames/{fid}/image")).status_code == 503  # không xếp việc trùng

    monkeypatch.setattr(privacy, "detect_regions", real)  # worker có mô hình
    assert worker.run_once()
    monkeypatch.setattr(privacy, "detect_regions", boom)
    assert server.get(p.id).status == "ready"
    assert (await api.get(f"/p/{p.id}/api/v1/frames/{fid}/image")).status_code == 200


@pytest.mark.asyncio
async def test_background_task_sends_blurred_keyframes_first(api, server, worker, tmp_path, cfg, monkeypatch):
    """Việc nền trên dự án mà ảnh chưa có bản làm mờ mới: worker làm mờ và gửi ảnh keyframe trước khi chạy việc."""
    from src.api import routes

    cfg.privacy.enabled = True
    f = tmp_path / "a.jpg"
    f.write_bytes(_images(tmp_path, 1)[0])
    p = server.create("Ảnh", [f])
    server.enqueue(p.id)
    assert worker.run_once()
    fid = server.store(p.id).frame_ids()[0]
    cfg.privacy.face_conf = 0.2
    monkeypatch.setattr(routes.get_base_config().privacy, "face_conf", 0.2)
    real_send, seen = worker._send_batch, []

    def spy(pid, lease, label):
        real_send(pid, lease, label)
        st, root = server.store(pid), server.dataset(pid)[0]
        seen.append((label, server.get(pid).status, [privacy.cached_anonymized(st.root, x, cfg.privacy) is not None
                                                     for x in privacy.keyframe_images(st, root)]))  # fmt: skip

    monkeypatch.setattr(worker, "_send_batch", spy)
    server.enqueue(p.id, task="relabel")
    assert worker.run_once()
    assert seen and seen[0][0] == "Đang gửi ảnh đã làm mờ" and seen[0][1] == "processing" and all(seen[0][2])
    assert server.get(p.id).status == "ready"
    assert (await api.get(f"/p/{p.id}/api/v1/frames/{fid}/image")).status_code == 200
