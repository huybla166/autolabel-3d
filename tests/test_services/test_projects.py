"""Dự án của end-user: tải dữ liệu lên -> xử lý nền -> duyệt qua API theo dự án -> xuất nuScenes."""

import json
import zipfile

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from PIL import Image

from src.main import app
from src.models.schemas3d import Box3D, Object3D, Verify3D
from src.services import projects
from src.services.export_nusc import export_nuscenes
from src.services.projects import MODEL3D, ProjectManager, ProjectOptions
from tests.test_services.test_ingest import write_kitti

DEMO_RED = (214, 38, 38)  # màu "car" của detector demo


def demo_image(path, with_car=True):
    img = Image.new("RGB", (640, 360), (60, 60, 60))
    if with_car:
        img.paste(DEMO_RED, (200, 150, 320, 230))
    img.save(path)


@pytest.fixture
def manager(tmp_path, config, monkeypatch):
    cfg = config.model_copy(deep=True)
    cfg.detection.detectors = ["demo"]
    m = ProjectManager(tmp_path / "projects", lambda: cfg, mm3d_python=str(tmp_path / "no-mm3d"))
    monkeypatch.setattr(projects, "_manager", m)
    return m


def test_images_project_runs_2d(manager, tmp_path):
    files = []
    for i in range(3):
        f = tmp_path / f"img{i}.jpg"
        demo_image(f, with_car=i != 1)
        files.append(f)
    p = manager.create("Ảnh thử", files, options=ProjectOptions(sequential=False))
    p = manager.run(p.id)
    assert p.status == "ready" and p.kind == "images"
    assert [s.status for s in p.steps] == ["done", "done"]
    frames = manager.store(p.id).list_frames()
    assert len(frames) == 3  # ảnh rời: mỗi ảnh một keyframe
    assert sum(len(f.objects) for f in frames) == 2 and frames[0].objects[0].label == "car"


def test_kitti_project_without_3d_env_keeps_2d(manager, tmp_path):
    write_kitti(tmp_path / "k")
    for f in (tmp_path / "k" / "training" / "image_2").glob("*.png"):
        img = Image.open(f)
        img.paste(DEMO_RED, (500, 150, 640, 250))
        img.save(f)
    z = tmp_path / "kitti.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in (tmp_path / "k").rglob("*"):
            zf.write(f, f.relative_to(tmp_path / "k"))
    p = manager.run(manager.create("KITTI", [z]).id)
    assert p.kind == "kitti" and p.status == "ready", p.message
    st = {s.name: s.status for s in p.steps}
    assert st == {"ingest": "done", "label2d": "done", "predict3d": "skipped", "fuse2d": "skipped",
                  "verify3d": "skipped"}  # fmt: skip
    assert "môi trường 3D" in next(s.message for s in p.steps if s.name == "predict3d")
    assert len(manager.store(p.id).list_frames()) == 2
    root, version = manager.dataset(p.id)
    assert (root / version / "sample.json").exists()


def test_export_nuscenes_links_tracks(manager, tmp_path):
    write_kitti(tmp_path / "k")
    placeholder = tmp_path / "placeholder.zip"
    placeholder.write_bytes(b"")
    p = manager.create("KITTI", [placeholder])
    root = manager.dir(p.id) / "dataset"
    from src.services.ingest import kitti

    kitti.convert(tmp_path / "k", root)
    p.stats.update(version="v1.0-custom", has_lidar=True)
    manager.save(p)
    store = manager.store(p.id)
    from src.services.nuscenes_data import NuScenesMini

    data = NuScenesMini(root, "v1.0-custom")
    from src.models.schemas3d import Frame3DRecord

    for k, (scene, idx, tok) in enumerate(data.keyframes()):
        objs = [
            Object3D(object_id="1", label="car", score=0.8, track_id="0-0",
                     box=Box3D(center=[1.0 + k, 10, -1], size=[1.9, 4.5, 1.6], yaw=1.57),
                     verify=Verify3D(verdict="DUNG", level="low", comment="", lidar_points=30)),
            Object3D(object_id="2", label="pedestrian", score=0.5, box=Box3D(center=[3, 5, -1], size=[0.6, 0.7, 1.7], yaw=0.0)),
        ]  # fmt: skip
        objs[0].review.status, objs[0].review.final_label = "approved", "car"
        objs[1].review.status = "deleted" if k == 0 else "approved"
        f = Frame3DRecord(frame_id=f"{scene}_{idx:03d}", model=MODEL3D, sample_token=tok, scene="kitti", index=k,
                          lidar_sd_token="x", global_from_lidar=np.eye(4).tolist(), objects=objs, status="approved")  # fmt: skip
        store.save_frame3d(f)
    info = export_nuscenes(store, root, "v1.0-custom", MODEL3D, tmp_path / "out.zip")
    assert info["annotations"] == 3 and info["instances"] == 2  # car cùng track = 1 instance, 1 pedestrian
    with zipfile.ZipFile(tmp_path / "out.zip") as z:
        anns = json.loads(z.read("v1.0-custom/sample_annotation.json"))
        inst = json.loads(z.read("v1.0-custom/instance.json"))
        cats = {c["token"]: c["name"] for c in json.loads(z.read("v1.0-custom/category.json"))}
        attrs = {a["token"]: a["name"] for a in json.loads(z.read("v1.0-custom/attribute.json"))}
        names = z.namelist()
    # chỉ bảng nuScenes + README, không kèm file nội bộ
    assert all(n.startswith("v1.0-custom/") or n == "README.txt" for n in names)
    assert not any(".original." in n for n in names)
    vis = {"1", "2", "3", "4"}
    assert all(a["visibility_token"] in vis for a in anns)
    ped = [a for a in anns if a["instance_token"] in {i["token"] for i in inst if cats[i["category_token"]] == "human.pedestrian.adult"}]
    assert ped and all(attrs[t] == "pedestrian.standing" for a in ped for t in a["attribute_tokens"])
    car = next(i for i in inst if cats[i["category_token"]] == "vehicle.car")
    assert car["nbr_annotations"] == 2
    first = next(a for a in anns if a["token"] == car["first_annotation_token"])
    assert first["next"] and first["num_lidar_pts"] == 30


@pytest_asyncio.fixture
async def api(manager):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_project_api_upload_review_export(api, manager, tmp_path):
    files = []
    for i in range(2):
        f = tmp_path / f"a{i}.png"
        demo_image(f)
        if i == 1:  # ảnh thứ hai khác cỡ: lúc nhận được co vào khung 640x360 (viền đen)
            Image.open(f).resize((480, 480)).save(f)
        files.append(("files", (f.name, f.read_bytes(), "image/png")))
    r = await api.post("/api/v1/projects", files=files, data={"name": "Bộ ảnh", "sequential": "false"})
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    manager.wait_idle(60)
    p = (await api.get(f"/api/v1/projects/{pid}")).json()
    assert p["status"] == "ready" and p["kind"] == "images"
    # đổi tên dự án trên UI: lưu vào project.json, id giữ nguyên; tên rỗng bị từ chối
    r = await api.patch(f"/api/v1/projects/{pid}", json={"name": "  Bộ ảnh   đường phố "})
    assert r.status_code == 200 and r.json()["name"] == "Bộ ảnh đường phố" and r.json()["id"] == pid
    assert (await api.get(f"/api/v1/projects/{pid}")).json()["name"] == "Bộ ảnh đường phố"
    assert (await api.patch(f"/api/v1/projects/{pid}", json={"name": ""})).status_code == 422
    assert (await api.patch("/api/v1/projects/p-khong-co", json={"name": "x"})).status_code == 404
    # tuỳ chọn "nhãn 2D" (dự án có LiDAR): mặc định tắt khi tạo mới, bật / tắt được, tên giữ nguyên
    assert p["options"]["export_2d"] is False
    r = await api.patch(f"/api/v1/projects/{pid}", json={"export_2d": True})
    assert r.json()["options"]["export_2d"] is True and r.json()["name"] == "Bộ ảnh đường phố"
    frames = (await api.get(f"/p/{pid}/api/v1/frames")).json()
    assert len(frames) == 2
    fid = frames[0]["frame_id"]
    img = await api.get(f"/p/{pid}/api/v1/frames/{fid}/image")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    frame = (await api.get(f"/p/{pid}/api/v1/frames/{fid}")).json()
    for o in frame["objects"]:
        await api.post(f"/p/{pid}/api/v1/frames/{fid}/actions", json={"action": "KEEP", "object_id": o["object_id"]})
    assert (await api.post(f"/p/{pid}/api/v1/frames/{fid}/approve", json={})).status_code == 200
    assert (await api.post(f"/api/v1/projects/{pid}/export", params={"format": "nuscenes"})).status_code == 409
    r = await api.post(f"/api/v1/projects/{pid}/export", params={"format": "coco"})
    assert r.status_code == 200, r.text
    dl = await api.get(r.json()["url"])
    assert dl.status_code == 200 and dl.headers["content-type"] == "application/zip"
    # Gói cho khách: chỉ COCO chuẩn + ảnh, không kèm file nội bộ (manifest, qa_report.md, jsonl)
    import io

    with zipfile.ZipFile(io.BytesIO(dl.content)) as z:
        names = z.namelist()
        coco = json.loads(z.read("annotations.json"))
    assert sorted(n for n in names if not n.startswith("images/")) == ["annotations.json"]
    assert [im["file_name"] for im in coco["images"]] == ["a0.jpg"] and "images/a0.jpg" in names  # tên file gốc
    assert set(coco) == {"info", "licenses", "images", "annotations", "categories"}
    assert all(set(a) <= {"id", "image_id", "category_id", "bbox", "area", "iscrowd", "segmentation"} for a in coco["annotations"])
    # Xuất lại khi nhãn chưa đổi: trả file cũ, không tạo thêm file
    again = (await api.post(f"/api/v1/projects/{pid}/export", params={"format": "coco"})).json()
    assert again["duplicate"] is True and again["url"] == r.json()["url"]
    assert len((await api.get(f"/api/v1/projects/{pid}/exports")).json()) == 1
    # Nhãn đổi (duyệt thêm frame) -> file mới
    fid2 = frames[1]["frame_id"]
    for o in (await api.get(f"/p/{pid}/api/v1/frames/{fid2}")).json()["objects"]:
        await api.post(f"/p/{pid}/api/v1/frames/{fid2}/actions", json={"action": "KEEP", "object_id": o["object_id"]})
    assert (await api.post(f"/p/{pid}/api/v1/frames/{fid2}/approve", json={})).status_code == 200
    third = (await api.post(f"/api/v1/projects/{pid}/export", params={"format": "coco"})).json()
    assert not third.get("duplicate") and third["url"] != r.json()["url"]
    # ảnh khác cỡ: cỡ, ảnh và box trả về đúng ảnh gốc 480x480
    with zipfile.ZipFile(io.BytesIO((await api.get(third["url"])).content)) as z:
        coco = json.loads(z.read("annotations.json"))
        im1 = next(im for im in coco["images"] if im["file_name"] == "a1.jpg")
        assert (im1["width"], im1["height"]) == (480, 480)
        assert Image.open(io.BytesIO(z.read("images/a1.jpg"))).size == (480, 480)
    for a in (a for a in coco["annotations"] if a["image_id"] == im1["id"]):
        x, y, w, h = a["bbox"]
        assert 0 <= x and 0 <= y and x + w <= 480.01 and y + h <= 480.01 and w > 0 and h > 0
    # Định dạng 2D khác: cùng ảnh, khác file nhãn
    n_ann = len(coco["annotations"])
    for fmt, must in (("yolo", ["data.yaml", "classes.txt", "labels/a1.txt", "images/a1.jpg"]),
                      ("yolo_seg", ["data.yaml", "labels/a0.txt"]),
                      ("voc", ["Annotations/a1.xml", "JPEGImages/a1.jpg", "ImageSets/Main/default.txt"]),
                      ("cvat", ["annotations.xml", "images/a0.jpg"])):  # fmt: skip
        r = await api.post(f"/api/v1/projects/{pid}/export", params={"format": fmt})
        assert r.status_code == 200, r.text
        assert r.json()["file"].startswith(fmt.replace("_", "-") + "-")
        with zipfile.ZipFile(io.BytesIO((await api.get(r.json()["url"])).content)) as z:
            names = z.namelist()
            assert all(m in names for m in must), (fmt, names)
            assert "annotations.json" not in names
            if fmt == "yolo":
                rows = [ln for n in names if n.startswith("labels/") for ln in z.read(n).decode().splitlines()]
                assert len(rows) == n_ann and all(len(r.split()) == 5 for r in rows)
    assert (await api.post(f"/api/v1/projects/{pid}/export", params={"format": "xml"})).status_code == 422
    # dữ liệu không nhận ra -> dự án lỗi, có thông báo
    bad = await api.post("/api/v1/projects", files=[("files", ("x.zip", _zip_bytes(tmp_path), "application/zip"))])
    manager.wait_idle(60)
    pb = (await api.get(f"/api/v1/projects/{bad.json()['id']}")).json()
    assert pb["status"] == "error" and "Không nhận ra" in pb["message"]
    assert (await api.delete(f"/api/v1/projects/{pid}")).status_code == 200
    assert (await api.get(f"/api/v1/projects/{pid}")).status_code == 404


@pytest.mark.asyncio
async def test_rerun_redoes_3d_steps_skipped_before_mm3d_installed(api, manager, tmp_path, monkeypatch):
    placeholder = tmp_path / "placeholder.zip"
    placeholder.write_bytes(b"")
    p = manager.create("KITTI", [placeholder])
    p.kind, p.status = "kitti", "ready"
    p.steps = [projects.ProjectStep(name=n, label=projects.STEP_LABEL[n], status=s) for n, s in
               [("ingest", "done"), ("label2d", "done"), ("predict3d", "skipped"), ("fuse2d", "skipped"),
                ("verify3d", "skipped")]]  # fmt: skip
    manager.save(p)
    monkeypatch.setattr(manager, "enqueue", lambda pid: manager.get(pid))
    # chưa cài .venv-mm3d: chạy lại cũng không làm được gì thêm cho phần 3D
    r = await api.post(f"/api/v1/projects/{p.id}/run")
    assert [s["status"] for s in r.json()["steps"]] == ["done", "done", "skipped", "skipped", "skipped"]
    # cài rồi: làm lại cả chuỗi 3D, nhãn 2D đã xong giữ nguyên
    monkeypatch.setattr(manager, "mm3d", lambda: tmp_path / "python")
    r = await api.post(f"/api/v1/projects/{p.id}/run")
    assert [s["status"] for s in r.json()["steps"]] == ["done", "done", "pending", "pending", "pending"]


def _zip_bytes(tmp_path):
    z = tmp_path / "junk.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("notes.txt", "không phải dữ liệu")
    return z.read_bytes()


def test_models3d_names_are_validated(tmp_path, config):
    with pytest.raises(ValueError):
        ProjectManager(tmp_path / "p", lambda: config, models3d=["centerpoint_voxel", "x; rm -rf /"])
    assert ProjectManager(tmp_path / "q", lambda: config, models3d=["centerpoint_pillar"]).models3d == [
        "centerpoint_pillar"
    ]


def test_fuse2d_adds_projected_3d_boxes_to_auto_frames(manager, tmp_path):
    write_kitti(tmp_path / "k")
    z = tmp_path / "kitti.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in (tmp_path / "k").rglob("*"):
            zf.write(f, f.relative_to(tmp_path / "k"))
    p = manager.run(manager.create("KITTI", [z]).id)
    store = manager.store(p.id)
    from src.services.nuscenes_data import NuScenesMini

    root, version = manager.dataset(p.id)
    data = NuScenesMini(root, version)
    keys = data.keyframes()
    first = store.load_frame(f"{keys[0][0]}_{keys[0][1]:03d}")
    first.status = "in_review"  # người đã bắt đầu duyệt: không được ghi đè
    store.save_frame(first)
    preds = {}
    for scene, idx, tok in keys:
        cam_sd = data.camera_frame(tok, "CAM_FRONT", [], scene, idx).image.sd_token
        center = np.linalg.inv(data.cam_from_global(cam_sd)) @ np.array([0.0, 0.0, 15.0, 1.0])  # 15 m trước camera
        preds[tok] = [{"sample_token": tok, "translation": center[:3].tolist(), "size": [1.0, 1.0, 1.0],
                       "rotation": [1, 0, 0, 0], "detection_name": "pedestrian", "detection_score": 0.7}]  # fmt: skip
    work = manager.dir(p.id) / "work3d"
    work.mkdir(exist_ok=True)
    (work / "preds.json").write_text(json.dumps({"results": preds}))
    p = manager.get(p.id)
    next(s for s in p.steps if s.name == "fuse2d").status = "pending"
    manager.save(p)
    p = manager.run(p.id)
    assert next(s for s in p.steps if s.name == "fuse2d").status == "done" and p.stats["fused2d"] == len(keys) - 1
    frames = {f.frame_id: f for f in store.list_frames()}
    kept = frames[first.frame_id]
    assert kept.status == "in_review" and not any("lidar3d" in o.models for o in kept.objects)
    for fid, f in frames.items():
        if fid != first.frame_id:
            assert "lidar3d" in f.detectors
            assert any(o.label == "pedestrian" and o.models.get("lidar3d") == 0.7 for o in f.objects)


def test_run_predict3d_passes_combo_models_to_run3d(tmp_path, config, monkeypatch):
    """Cấu hình chọn trên màn hình 3D (COMBOS3D) thành tham số -m của run3d.py; models = None thì không truyền -m."""
    import subprocess

    from src.services import projects as pj

    assert set(pj.COMBOS3D) == {"bevfusion_track", "transfusion_l_track", "transfusion_bevfusion", "ensemble4",
                                "ensemble4_bevfusion"}  # fmt: skip
    assert pj.MODEL3D not in pj.COMBOS3D
    seen = []

    class StopError(Exception):
        """Dừng ngay khi đã thấy lệnh."""

    def fake_popen(cmd, *a, **k):
        seen.append(cmd)
        raise StopError

    m = ProjectManager(tmp_path / "p", lambda: config)
    monkeypatch.setattr(m, "mm3d", lambda: "python")
    monkeypatch.setattr(m, "dataset", lambda pid: (tmp_path, "v1.0-custom"))
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    p = pj.Project(id="p-combo", name="x", created_at="2026-10-05T00:00:00+07:00")
    m.dir(p.id).mkdir(parents=True, exist_ok=True)
    for want in [None, pj.COMBOS3D["transfusion_bevfusion"]["models"], pj.COMBOS3D["ensemble4_bevfusion"]["models"]]:
        with pytest.raises(StopError):
            m.run_predict3d(p, want, tmp_path / "out.json", lambda f: None, log_name="predict3d-x")
        cmd = seen[-1]
        if want is None:
            assert "-m" not in cmd
        else:
            i = cmd.index("-m")
            assert cmd[i + 1 : i + 1 + len(want)] == want
    assert (m.dir(p.id) / "logs" / "predict3d-x.log").exists()


def test_old_sweep_warning_is_recounted(tmp_path, config):
    # Câu cảnh báo cũ đếm cả keyframe đầu scene (vốn không có lần quét trước): đếm lại từ bảng, bỏ khi đủ file
    import json as _json

    from src.services.projects import Project, ProjectManager, ProjectStep

    m = ProjectManager(tmp_path / "pj", lambda: config)
    ds = tmp_path / "pj" / "p-x" / "dataset"
    (ds / "v1.0-mini").mkdir(parents=True)
    (ds / "sweeps" / "LIDAR_TOP").mkdir(parents=True)
    (ds / "sweeps" / "LIDAR_TOP" / "s1.bin").write_bytes(b"x")
    rows = [
        {"token": "k1", "prev": "", "is_key_frame": True, "filename": "samples/LIDAR_TOP/k1.bin"},
        {"token": "s1", "prev": "k1", "is_key_frame": False, "filename": "sweeps/LIDAR_TOP/s1.bin"},
        {"token": "k2", "prev": "s1", "is_key_frame": True, "filename": "samples/LIDAR_TOP/k2.bin"},
        {"token": "c1", "prev": "", "is_key_frame": True, "filename": "samples/CAM_FRONT/c1.jpg"},
    ]
    (ds / "v1.0-mini" / "sample_data.json").write_text(_json.dumps(rows), encoding="utf-8")
    samples = [{"token": "a", "prev": ""}, {"token": "b", "prev": "a"}]
    for r, st in zip(rows, ["a", None, "b", "a"], strict=True):
        r["sample_token"] = st
    (ds / "v1.0-mini" / "sample_data.json").write_text(_json.dumps(rows), encoding="utf-8")
    (ds / "v1.0-mini" / "sample.json").write_text(_json.dumps(samples), encoding="utf-8")
    old = "⚠ 1/2 keyframe thiếu các lượt quét LiDAR giữa keyframe: box 3D kém chính xác hơn."
    p = Project(id="p-x", name="x", kind="nuscenes", created_at="2026-01-01T00:00:00", status="ready",
                stats={"version": "v1.0-mini"},
                steps=[ProjectStep(name="predict3d", label="Dự đoán 3D", status="done", message=old)])  # fmt: skip
    m.save(p)
    q = m.get("p-x")
    assert q.steps[0].message is None and q.stats["sweeps_checked"]
    # thiếu file sweep thật (hoặc bảng không có dòng sweep): vẫn báo, câu ngắn
    (ds / "sweeps" / "LIDAR_TOP" / "s1.bin").unlink()
    p.steps[0].message = old
    m.save(p)
    assert m.list()[0].steps[0].message == "⚠ 1/2 keyframe thiếu sweep LiDAR: box 3D kém chính xác hơn."
    p.stats.pop("sweeps_checked", None)
    p.steps[0].message = None
    m.save(p)  # câu đã bị bỏ nhầm ở lần đếm trước: đếm lại vẫn ra
    assert m.get("p-x").steps[0].message == "⚠ 1/2 keyframe thiếu sweep LiDAR: box 3D kém chính xác hơn."
    # zip đã cắt sweep (bảng bỏ trống prev): keyframe không phải đầu scene vẫn tính là thiếu
    rows[2]["prev"] = ""
    (ds / "v1.0-mini" / "sample_data.json").write_text(_json.dumps(rows), encoding="utf-8")
    from src.services.projects import count_missing_sweeps

    assert count_missing_sweeps(ds, "v1.0-mini") == (1, 2)


def test_project_names_are_unique_like_windows(manager, tmp_path):
    def files(tag):
        f = tmp_path / f"{tag}.jpg"
        demo_image(f)
        return [f]

    a = manager.create("scene-0001", files("a"))
    b = manager.create("scene-0001", files("b"))
    c = manager.create("Scene-0001", files("c"))
    assert (a.name, b.name, c.name) == ("scene-0001", "scene-0001 (2)", "Scene-0001 (3)")  # không phân biệt hoa thường
    for p in (a, c):  # đổi tên chỉ khi dự án không đang xử lý
        p.status = "ready"
        manager.save(p)
    # đổi tên trùng dự án khác -> thêm số; đổi về đúng tên của chính nó -> giữ
    assert manager.rename(c.id, "scene-0001 (2)").name == "scene-0001 (3)"
    assert manager.rename(a.id, "scene-0001").name == "scene-0001"
    # khôi phục từ thùng rác khi đã có dự án mới cùng tên
    manager.delete(a.id)
    manager.create("scene-0001", files("d"))
    assert manager.restore(a.id).name == "scene-0001 (4)"


def test_export_waymo_lidar_box(manager, tmp_path):
    """Waymo v2 lidar_box: hệ xe (x trước, y trái), size = dài/rộng/cao, cùng track = cùng laser_object_id."""
    pa = pytest.importorskip("pyarrow.parquet")
    import io
    import math

    from src.services.export_waymo import export_waymo
    from src.services.ingest import kitti

    write_kitti(tmp_path / "k")
    placeholder = tmp_path / "placeholder.zip"
    placeholder.write_bytes(b"")
    p = manager.create("KITTI W", [placeholder])
    root = manager.dir(p.id) / "dataset"
    kitti.convert(tmp_path / "k", root)
    store = manager.store(p.id)
    from src.models.schemas3d import Frame3DRecord
    from src.services.nuscenes_data import NuScenesMini

    data = NuScenesMini(root, "v1.0-custom")
    for k, (scene, idx, tok) in enumerate(data.keyframes()):
        o = Object3D(object_id="1", label="car", score=0.8, track_id="0-0",
                     box=Box3D(center=[2.0, 10.0, -1.0], size=[1.9, 4.5, 1.6], yaw=math.pi / 2, velocity=[0.0, 3.0]),
                     verify=Verify3D(verdict="DUNG", level="low", comment="", lidar_points=30))  # fmt: skip
        o.review.status = "approved"
        store.save_frame3d(Frame3DRecord(frame_id=f"{scene}_{idx:03d}", model=MODEL3D, sample_token=tok, scene="kitti",
                                         index=k, lidar_sd_token="x", global_from_lidar=np.eye(4).tolist(), objects=[o],
                                         status="approved"))  # fmt: skip
    info = export_waymo(store, root, "v1.0-custom", MODEL3D, tmp_path / "w.zip")
    with zipfile.ZipFile(tmp_path / "w.zip") as z:
        t = pa.read_table(io.BytesIO(z.read("training/lidar_box/kitti.parquet"))).to_pylist()
    assert info["boxes"] == len(t) >= 2 and len({r["key.laser_object_id"] for r in t}) == 1
    r = t[0]
    c = "[LiDARBoxComponent]"
    # nuScenes LiDAR (x phải, y trước): vật ở phía trước 10 m, lệch phải 2 m -> Waymo x = 10, y = -2
    assert (r[f"{c}.box.center.x"], r[f"{c}.box.center.y"]) == pytest.approx((10.0, -2.0))
    assert (r[f"{c}.box.size.x"], r[f"{c}.box.size.y"], r[f"{c}.box.size.z"]) == pytest.approx((4.5, 1.9, 1.6))
    assert r[f"{c}.box.heading"] == pytest.approx(0.0, abs=1e-6)  # đầu xe hướng về phía trước
    assert r[f"{c}.speed.x"] == pytest.approx(3.0) and r[f"{c}.type"] == 1 and r["autolabel.label"] == "car"
