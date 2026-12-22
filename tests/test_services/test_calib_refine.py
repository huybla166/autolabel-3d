"""Tinh chỉnh ngoại vi LiDAR -> camera bằng cạnh ảnh (src/services/calib_refine.py) trên cảnh tổng hợp."""

import json

import numpy as np

from src.models.qa_config import CalibRefineCfg
from src.services.calib_refine import CalibFrame, discontinuity, pick, refine_rotation, rotate, rotation_deg_between
from src.services.ingest import lidarcam
from src.services.ingest.nusc_writer import CameraInput, FrameInput

K = np.array([[1000.0, 0, 800], [0, 1000, 450], [0, 0, 1]])
CAM_FROM_LIDAR = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)  # x trước -> z camera


def synthetic_scene(seed: int, n_boxes: int = 12):
    """Tường phía sau + vài khối hộp trước mặt; LiDAR 32 tia quét; ảnh = khối sáng trên nền tối (cạnh đúng chỗ mép khối)."""
    import cv2

    rng = np.random.default_rng(seed)
    boxes = [(rng.uniform(6, 30), rng.uniform(-8, 8), rng.uniform(0.8, 2.5), rng.uniform(0.6, 2.0)) for _ in range(n_boxes)]
    pts, rings = [], []
    for ri, el in enumerate(np.deg2rad(np.linspace(-20, 8, 32))):
        for az in np.deg2rad(np.arange(-50, 50, 0.25)):
            d = 40.0  # tường
            for x, y, w, h in boxes:  # giao tia với mặt trước khối (đứng, song song trục y)
                t = x / np.cos(az) if np.cos(az) > 0 else np.inf
                yy = t * np.sin(az)
                zz = t * np.tan(el) + 1.5
                if 0 < t < d and abs(yy - y) <= w / 2 and 0 <= zz <= h:
                    d = t
            pts.append([d * np.cos(az), d * np.sin(az), d * np.tan(el) + 1.5])
            rings.append(ri)
    pts = np.array(pts)
    pts += rng.normal(scale=0.01, size=pts.shape)
    img = np.full((900, 1600), 40, np.uint8)
    for x, y, w, h in sorted(boxes, key=lambda b: -b[0]):  # xa vẽ trước, gần đè lên
        corners = np.array([[x, y - w / 2, 0], [x, y + w / 2, 0], [x, y + w / 2, h], [x, y - w / 2, h]])
        c = corners @ CAM_FROM_LIDAR[:3, :3].T + CAM_FROM_LIDAR[:3, 3]
        uv = (c @ K.T)[:, :2] / c[:, 2:3]
        cv2.fillPoly(img, [uv.astype(np.int32)], int(rng.integers(140, 230)))
    return pts, np.array(rings), img


def test_refine_recovers_rotation_and_leaves_truth_alone():
    frames = [CalibFrame(*synthetic_scene(s)[:1], gray=synthetic_scene(s)[2], intrinsic=K, ring=synthetic_scene(s)[1]) for s in range(6)]
    # ngoại vi đúng: gần như không dịch
    r0 = refine_rotation(frames, CAM_FROM_LIDAR, max_iter=120)
    assert r0["moved_deg"] < 0.3
    # Lệch 2° quanh trục y (quay ngang) + z (nghiêng): kéo về dưới 0.5°, dịch chuyển > 1° (ngưỡng cảnh báo). Cảnh tổng
    # hợp chỉ có cạnh đứng nên góc ngẩng (trục x) không quan sát được; ảnh thật có cả cạnh ngang (nuScenes: lệch 2° bất
    # kỳ -> 0.7–1.0°, eval/results/calib/README.md)
    wrong = rotate(CAM_FROM_LIDAR, np.array([0.0, -1.6, 1.0]))
    assert rotation_deg_between(wrong, CAM_FROM_LIDAR) > 1.8
    r = refine_rotation(frames, wrong, max_iter=120)
    assert rotation_deg_between(r["cam_from_lidar"], CAM_FROM_LIDAR) < 0.5
    assert r["moved_deg"] > 1.0 and r["score_after"] > r["score_before"]


def test_discontinuity_without_ring_and_pick():
    pts, ring, _ = synthetic_scene(1, n_boxes=4)
    a, b = discontinuity(pts, ring), discontinuity(pts, None)
    assert a.max() > 0.5 and b.max() > 0.5  # mép khối -> gãy khúc lớn ở cả hai cách
    assert (a > 0.5).sum() < 0.1 * len(a)  # phần lớn điểm nằm trên mặt phẳng, không gãy
    assert pick(list(range(100)), 10) == [0, 11, 22, 33, 44, 55, 66, 77, 88, 99] and pick([1, 2], 10) == [1, 2]


def test_check_calibration_warns_and_applies(tmp_path):
    import cv2

    frames = []
    for s in range(6):
        pts, ring, img = synthetic_scene(s)
        cv2.imwrite(str(tmp_path / f"{s}.png"), img)
        wrong = rotate(CAM_FROM_LIDAR, np.array([0.0, -1.6, 1.0]))
        p5 = np.c_[pts, np.zeros(len(pts)), ring].astype(np.float32)
        frames.append(FrameInput(timestamp_s=s / 10, points=p5, ego_from_lidar=np.eye(4),
                                 cameras={"CAM_FRONT": CameraInput(tmp_path / f"{s}.png", K, wrong)}))  # fmt: skip
    cfg = CalibRefineCfg(frames=6, max_iter=120)
    out = lidarcam.check_calibration(frames, cfg)
    c = out["CAM_FRONT"]
    assert c["warning"] and not c["applied"] and c["moved_deg"] > 1.0 and c["frames"] == 6
    assert rotation_deg_between(frames[0].cameras["CAM_FRONT"].cam_from_lidar, CAM_FROM_LIDAR) > 1.8  # chưa thay
    out = lidarcam.check_calibration(frames, CalibRefineCfg(frames=6, max_iter=120, apply=True))
    assert out["CAM_FRONT"]["applied"]
    assert rotation_deg_between(frames[0].cameras["CAM_FRONT"].cam_from_lidar, CAM_FROM_LIDAR) < 1.0
    json.dumps(out)  # ghi được vào stats của dự án
