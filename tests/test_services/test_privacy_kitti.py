"""FR-03 làm mờ trước khi hiển thị, FR-17 xuất KITTI."""

import math
import zipfile

import numpy as np
import pytest
from PIL import Image

from src.models.qa_config import PrivacyCfg
from src.services import privacy
from src.services.export_kitti import R_VELO_FROM_NUSC, box_corners, export_kitti, kitti_type
from tests.test_api.test_routes3d import store3d  # noqa: F401 — fixture


def test_blur_only_regions_and_cache(tmp_path):
    rng = np.random.default_rng(0)
    img = (rng.random((200, 300, 3)) * 255).astype(np.uint8)
    src = tmp_path / "a.jpg"
    Image.fromarray(img).save(src, quality=100)
    calls = []

    def fake(im, cfg):
        calls.append(1)
        return [(100, 50, 160, 80, "plate")]

    cfg = PrivacyCfg(pad=0.0)
    out = privacy.anonymized_path(tmp_path / "ws", src, cfg, detector=fake)
    assert out != src and out.parent.name == "anon"
    a, b = np.asarray(Image.open(src), float), np.asarray(Image.open(out), float)
    inside = np.abs(a[55:75, 105:155] - b[55:75, 105:155]).mean()
    outside = np.abs(a[120:190, 10:90] - b[120:190, 10:90]).mean()
    assert inside > 30 and inside > 4 * outside  # vùng biển số mất chi tiết, phần còn lại chỉ lệch do nén jpeg
    assert privacy.anonymized_path(tmp_path / "ws", src, cfg, detector=fake) == out and len(calls) == 1  # cache
    assert privacy.anonymized_path(tmp_path / "ws", src, PrivacyCfg(enabled=False), detector=fake) == src
    # ảnh hỏng / detector lỗi: mặc định không trả ảnh gốc (fail_closed); tắt fail_closed thì trả ảnh gốc như trước
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"\xff\xd8\xff\xd9")
    with pytest.raises(privacy.PrivacyError):
        privacy.anonymized_path(tmp_path / "ws", bad, cfg, detector=fake)
    loose = PrivacyCfg(pad=0.0, fail_closed=False)
    assert privacy.anonymized_path(tmp_path / "ws", bad, loose, detector=fake) == bad

    def broken(im, cfg):
        raise RuntimeError("model hỏng")

    other = tmp_path / "b.jpg"  # nội dung khác src (cache theo nội dung ảnh: ảnh giống hệt dùng lại bản đã làm mờ)
    Image.fromarray(255 - img).save(other, quality=100)
    with pytest.raises(privacy.PrivacyError):
        privacy.anonymized_path(tmp_path / "ws", other, cfg, detector=broken)
    assert privacy.anonymized_path(tmp_path / "ws", other, loose, detector=broken) == other


def test_missing_models_fail_closed(monkeypatch):
    """Thiếu detector biển số hoặc mô hình mặt: fail_closed báo lỗi thay vì lặng lẽ bỏ qua loại vùng đó."""
    monkeypatch.undo()  # bỏ bản giả của conftest để gọi detect_regions thật
    monkeypatch.setattr(privacy, "_plate_detector", lambda cfg: None)
    monkeypatch.setattr(privacy, "_face_model", lambda cfg: None)
    img = np.zeros((60, 80, 3), np.uint8)
    with pytest.raises(privacy.PrivacyError, match="biển số"):
        privacy.detect_regions(img, PrivacyCfg())
    assert privacy.detect_regions(img, PrivacyCfg(fail_closed=False)) == []


def test_readiness_reports_missing(monkeypatch):
    import importlib.util as iu

    real = iu.find_spec
    monkeypatch.setattr(iu, "find_spec", lambda name, *a: None if name == "open_image_models" else real(name, *a))
    r = privacy.readiness(PrivacyCfg())
    assert r["enabled"] and not r["plate"] and not r["ready"] and "open-image-models" in r["missing"]
    assert privacy.readiness(PrivacyCfg(enabled=False))["ready"]


@pytest.mark.asyncio
async def test_bev_uses_blurred_image_and_503_when_unavailable(client, store, dataroot, config, monkeypatch):
    """Ảnh BEV 2D ghép từ ảnh đã làm mờ; không làm mờ được thì trả 503 PRIVACY_UNAVAILABLE, không lộ ảnh gốc."""
    frame = store.load_frame("scene-0001_000")
    src = dataroot / frame.image.path
    Image.new("RGB", (1600, 900), (90, 120, 150)).save(src)
    config.privacy.enabled = True
    seen = []

    def fake(im, cfg):
        seen.append(im.shape)
        return [(700, 600, 900, 700, "plate")]

    monkeypatch.setattr(privacy, "detect_regions", fake)
    r = await client.get(f"/api/v1/frames/{frame.frame_id}/bev")
    assert r.status_code == 200 and seen, r.text
    assert any(p.name.endswith("_anon.png") for p in (store.root / "bev2d").iterdir())
    assert list((store.root / "anon").glob("*.jpg"))

    def broken(im, cfg):
        raise privacy.PrivacyError("thiếu mô hình")

    monkeypatch.setattr(privacy, "detect_regions", broken)
    Image.new("RGB", (1600, 900), (10, 20, 30)).save(src)  # ảnh mới: cache làm mờ cũ không dùng lại được
    for p in (store.root / "bev2d").iterdir():
        p.unlink()
    for url in (f"/api/v1/frames/{frame.frame_id}/bev", f"/api/v1/frames/{frame.frame_id}/image"):
        r = await client.get(url)
        assert r.status_code == 503 and r.json()["detail"]["code"] == "PRIVACY_UNAVAILABLE", (url, r.text)


def _parse_label(line):
    p = line.split()
    return p[0], [float(v) for v in p[4:8]], [float(v) for v in p[8:15]]


@pytest.mark.asyncio
async def test_kitti_export_geometry(client, store3d, dataroot):  # noqa: F811
    img = dataroot / "samples" / "CAM_FRONT" / "x.jpg"
    Image.new("RGB", (1600, 900), (80, 80, 80)).save(img)
    base = "/api/v1/3d/frames/pointpillars/scene-0035_000"
    assert (await client.post("/api/v1/3d/export-kitti", params={"model": "pointpillars"})).status_code == 409
    for oid in ("1", "2", "3"):
        await client.post(f"{base}/actions", json={"action": "KEEP", "object_id": oid})
    await client.post(f"{base}/approve", json={})
    r = await client.post("/api/v1/3d/export-kitti", params={"model": "pointpillars"})
    assert r.status_code == 200, r.text
    info = r.json()
    assert info["frames"] == 1 and info["labels"] == 3
    z = await client.get(info["url"])
    assert z.status_code == 200
    zp = store3d.exports_dir / info["file"]
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
        assert {"training/image_2/000000.png", "training/velodyne/000000.bin", "training/calib/000000.txt",
                "training/label_2/000000.txt", "ImageSets/train.txt", "frames.csv"} <= names  # fmt: skip
        lines = zf.read("training/label_2/000000.txt").decode().strip().splitlines()
        calib = dict(line.split(": ", 1) for line in zf.read("training/calib/000000.txt").decode().splitlines())
    # dựng lại box từ nhãn KITTI theo quy ước KITTI, đưa về hệ LiDAR nuScenes, so với box gốc
    assert {"P0", "P1", "P2", "P3", "R0_rect", "Tr_velo_to_cam", "Tr_imu_to_velo"} == set(calib)  # khoá chuẩn KITTI
    tr = np.array(calib["Tr_velo_to_cam"].split(), float).reshape(3, 4)
    frame = store3d.load_frame3d("pointpillars", "scene-0035_000")
    for line, o in zip(lines, frame.objects, strict=True):
        name, bbox, (h, w, length, x, y, z_, ry) = _parse_label(line)
        assert name == kitti_type(o.label) and name[0].isupper() and bbox[2] > bbox[0]
        center_cam = np.array([x, y - h / 2, z_])
        velo = tr[:, :3].T @ (center_cam - tr[:, 3])
        nusc = R_VELO_FROM_NUSC.T @ velo
        assert nusc == pytest.approx(o.box.center, abs=0.02)
        assert [w, length, h] == pytest.approx(o.box.size, abs=0.01)
        # hướng: vector (cos ry, 0, -sin ry) trong hệ camera = hướng đầu xe
        d_cam = np.array([math.cos(ry), 0, -math.sin(ry)])
        d_nusc = R_VELO_FROM_NUSC.T @ (tr[:, :3].T @ d_cam)
        assert math.atan2(d_nusc[1], d_nusc[0]) == pytest.approx(o.box.yaw, abs=0.01)
    assert len(box_corners([0, 0, 0], [2, 4, 1.5], 0.0)) == 8


def test_export_kitti_skips_rejected(store3d, tmp_path):  # noqa: F811
    f = store3d.load_frame3d("pointpillars", "scene-0035_000")
    f.status, f.reject_reason = "rejected", "sai"
    store3d.save_frame3d(f)
    with pytest.raises(ValueError):
        export_kitti(store3d, tmp_path, "v1.0-mini", "pointpillars", tmp_path / "k.zip", include_pending=True)


def test_faces_found_at_any_scale(monkeypatch):
    """Mô hình mặt / người chạy ở mọi cỡ trong face_imgsz rồi gộp: người chỉ bắt được ở cỡ 640 vẫn được làm mờ vùng đầu."""
    import types

    monkeypatch.undo()
    monkeypatch.setattr(privacy, "_plate_detector", lambda cfg: None)

    class Fake:
        def predict(self, img, conf, imgsz, verbose):
            xyxy = [[100.0, 50.0, 200.0, 400.0]] if imgsz == 640 else []  # người, chỉ thấy ở 640
            boxes = types.SimpleNamespace(xyxy=types.SimpleNamespace(tolist=lambda: xyxy),
                                          cls=types.SimpleNamespace(tolist=lambda: [2.0] * len(xyxy)),
                                          conf=types.SimpleNamespace(tolist=lambda: [0.9] * len(xyxy)))  # fmt: skip
            return [types.SimpleNamespace(boxes=boxes)]

    monkeypatch.setattr(privacy, "_face_model", lambda cfg: (Fake(), ["human face", "head", "person"]))
    img = np.zeros((640, 427, 3), np.uint8)
    cfg = PrivacyCfg(fail_closed=False)
    assert [r[4] for r in privacy.detect_regions(img, cfg)] == ["head"]
    assert privacy.detect_regions(img, PrivacyCfg(fail_closed=False, face_imgsz=[1280])) == []
