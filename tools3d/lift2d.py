"""Gán nhãn 3D từ detector 2D ("2D → 3D"): box 2D của v2 trên 6 camera -> điểm LiDAR trong frustum (mask) -> cụm -> box 3D
(hướng từ cụm, cỡ theo lớp), dùng lại fill3d.propose của sản phẩm nhưng cho MỌI lớp và không cần mô hình 3D.
Ghi kết quả dạng nuScenes (hệ global) để chấm bằng tools3d/run3d.py như các mô hình 3D.

    python tools3d/lift2d.py --dataroot ../nuscenes --scenes-file scenes.txt --out results/lift2d --sweeps 5
Biến thể: --no-mask (chỉ dùng hộp 2D), --min-score 0.15 (ngưỡng box 2D đưa vào). Detection 2D cache theo ảnh trong
<out>/det2d/ (chạy lại không cần GPU).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.qa_config import load_autolabel_config  # noqa: E402
from src.models.schemas import Detection  # noqa: E402
from src.services import fill3d  # noqa: E402
from src.services.bev import fit_ground  # noqa: E402
from src.services.label3d import lidar_pose, load_points  # noqa: E402
from src.services.nuscenes_data import NuScenesMini  # noqa: E402

CAMERAS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
UI_SCENES = ["scene-0035", "scene-0097", "scene-0101"]


def detect_all(data: NuScenesMini, samples: list[tuple[str, int, str]], config, cache_dir: Path) -> None:
    """Detector v2 (+ gộp box như sản phẩm) trên 6 camera của mọi keyframe; cache JSON theo ảnh."""
    from src.services.detectors import build_detector, detector_classes, fuse_detections

    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for _, _, tok in samples:
        kf = data._keyframe_data[tok]
        for cam in CAMERAS:
            sd_tok = kf.get(cam)
            if sd_tok and not (cache_dir / f"{sd_tok}.json").is_file():
                todo.append(sd_tok)
    if not todo:
        return
    det = build_detector("yoloe", config)
    cov = {"yoloe": detector_classes("yoloe", config)}
    t0 = time.perf_counter()
    for i in range(0, len(todo), 8):
        chunk = todo[i:i + 8]
        paths = [data.dataroot / data.sample_data[t]["filename"] for t in chunk]
        for t, dets in zip(chunk, det.detect(paths), strict=True):
            fused = fuse_detections({"yoloe": dets}, config.detection.fusion_iou, cov)
            (cache_dir / f"{t}.json").write_text(json.dumps([d.model_dump() for d in fused]), encoding="utf-8")
        if (i // 8) % 50 == 0:
            print(f"  detect {i + len(chunk)}/{len(todo)} ảnh, {(time.perf_counter() - t0) / (i + len(chunk)):.3f} s / ảnh", flush=True)


def quat_z(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def lift_sample(data: NuScenesMini, tok: str, cache_dir: Path, cfg: fill3d.FillCfg, sweeps: int) -> list[dict]:
    kf = data._keyframe_data[tok]
    lidar_sd = kf["LIDAR_TOP"]
    g_from_l = lidar_pose(data, lidar_sd)
    pts = load_points(data, lidar_sd, sweeps)
    if len(pts) < 100:
        return []
    ground = fit_ground(pts)
    cams = []
    for cam in CAMERAS:
        sd_tok = kf.get(cam)
        if not sd_tok:
            continue
        sd = data.sample_data[sd_tok]
        cs = data.calibrated_sensor[sd["calibrated_sensor_token"]]
        intr = np.asarray(cs["camera_intrinsic"], float)
        c_from_l = data.cam_from_global(sd_tok) @ g_from_l
        raw = json.loads((cache_dir / f"{sd_tok}.json").read_text(encoding="utf-8"))
        dets = [Detection.model_validate(d) for d in raw]
        cams.append(fill3d.Cam(cam, intr, c_from_l, sd["width"], sd["height"], dets))
    props = fill3d.propose(pts, ground, cams, existing=[], cfg=cfg)
    yaw_g = math.atan2(g_from_l[1, 0], g_from_l[0, 0])
    out = []
    for p in props:
        c = g_from_l[:3, :3] @ p.center + g_from_l[:3, 3]
        out.append({
            "sample_token": tok, "translation": [round(float(v), 3) for v in c], "size": [round(float(v), 3) for v in p.size],
            "rotation": [round(v, 5) for v in quat_z(p.yaw + yaw_g)], "velocity": [0.0, 0.0],
            "detection_name": p.label, "detection_score": round(float(p.det_score), 4),
            "attribute_name": fill3d.ATTRIBUTE.get(p.label, ""), "n_points": p.n_points, "camera": p.camera,
        })  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--scenes-file", required=True, help="mỗi dòng một tên scene (dev + held-out)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "autolabel.yaml"))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "lift2d")
    ap.add_argument("--sweeps", type=int, default=5)
    ap.add_argument("--min-score", type=float, default=0.15)
    ap.add_argument("--no-mask", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    scenes = [s.strip() for s in Path(a.scenes_file).read_text(encoding="utf-8").splitlines() if s.strip()]
    data = NuScenesMini(a.dataroot, a.version)
    samples = data.keyframes(scenes)
    if a.limit:
        samples = samples[: a.limit]
    print(f"{len(scenes)} scene, {len(samples)} keyframe", flush=True)
    config = load_autolabel_config(a.config)
    config.detection.yoloe.masks = True
    detect_all(data, samples, config, a.out / "det2d")

    cfg = replace(fill3d.FillCfg(), classes=frozenset(fill3d.CLASS_SIZE), min_det_score=a.min_score, score_scale=1.0,
                  use_mask=not a.no_mask, explained_iou=2.0, near_existing_m=0.0)  # fmt: skip
    results: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    for i, (scene, _, tok) in enumerate(samples):
        results[tok] = lift_sample(data, tok, a.out / "det2d", cfg, a.sweeps)
        if (i + 1) % 100 == 0:
            print(f"  lift {i + 1}/{len(samples)}, {(time.perf_counter() - t0) / (i + 1):.2f} s / keyframe", flush=True)
    tag = a.tag or ("box" if a.no_mask else "mask")
    n = sum(len(v) for v in results.values())
    meta = dict(use_camera=True, use_lidar=True, use_radar=False, use_map=False, use_external=False)
    path = a.out / f"lift_{tag}.json"
    path.write_text(json.dumps({"meta": meta, "results": results, "info": {"sweeps": a.sweeps, "min_score": a.min_score,
                                                                             "mask": not a.no_mask, "boxes": n,
                                                                             "seconds_per_keyframe": round((time.perf_counter() - t0) / max(len(samples), 1), 3)}}),
                    encoding="utf-8")  # fmt: skip
    print(f"xong: {path} ({n} box, {len(results)} keyframe)", flush=True)


if __name__ == "__main__":
    main()
