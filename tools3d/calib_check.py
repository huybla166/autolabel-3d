"""Kiểm tra ngoại vi LiDAR -> camera của một bộ dữ liệu dạng nuScenes (kể cả dataset do "LiDAR rời + camera" đổi ra).

    python tools3d/calib_check.py --dataroot ..\\v1.0-mini --version v1.0-mini --scenes scene-0103 scene-0916
    python tools3d/calib_check.py --dataroot data\\projects\\<id>\\dataset --version v1.0-custom --cameras all
    python tools3d/calib_check.py ... --perturb 2       # làm lệch 2° rồi xem tinh chỉnh kéo về được bao nhiêu

In cho từng camera: góc tinh chỉnh dịch so với ngoại vi hiện có, điểm khớp trước / sau. Dịch quá warn_deg (configs/
autolabel.yaml: calib_refine.warn_deg) là dấu hiệu ngoại vi lệch. Chỉ CPU, ~5–10 s mỗi camera với 30 keyframe.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CAMERAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]


def main() -> None:
    import cv2

    from src.models.qa_config import load_autolabel_config
    from src.services.calib_refine import CalibFrame, pick, refine_rotation, rotate, rotation_deg_between
    from src.services.geometry import transform_matrix
    from src.services.nuscenes_data import NuScenesMini

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataroot", required=True, type=Path)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--cameras", nargs="*", default=["CAM_FRONT"], help="'all' = 6 camera nuScenes")
    ap.add_argument("--frames", type=int, default=None, help="số keyframe (mặc định calib_refine.frames)")
    ap.add_argument("--perturb", type=float, default=0.0, help="làm lệch ngoại vi ngần này độ (trục ngẫu nhiên) trước khi tinh chỉnh")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_autolabel_config(ROOT / "configs" / "autolabel.yaml").calib_refine
    data = NuScenesMini(args.dataroot, args.version)
    keys = pick(data.keyframes(args.scenes), args.frames or cfg.frames)
    cameras = CAMERAS if args.cameras == ["all"] else args.cameras
    rng = np.random.default_rng(args.seed)
    print(f"{len(keys)} keyframe; ngưỡng cảnh báo {cfg.warn_deg}°")
    for cam in cameras:
        frames, t_nominal = [], None
        for _, _, tok in keys:
            kd = data._keyframe_data[tok]
            if cam not in kd:
                continue
            cam_sd, lid_sd = kd[cam], kd["LIDAR_TOP"]
            raw = np.fromfile(data.dataroot / data.sample_data[lid_sd]["filename"], np.float32).reshape(-1, 5)
            gray = cv2.imread(str(data.dataroot / data.sample_data[cam_sd]["filename"]), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            cs_c = data.calibrated_sensor[data.sample_data[cam_sd]["calibrated_sensor_token"]]
            cs_l = data.calibrated_sensor[data.sample_data[lid_sd]["calibrated_sensor_token"]]
            # ngoại vi tĩnh camera <- LiDAR, và bản riêng từng frame có bù chuyển động ego giữa mốc camera và mốc LiDAR
            t_nominal = transform_matrix(cs_c["translation"], cs_c["rotation"], inverse=True) @ transform_matrix(cs_l["translation"], cs_l["rotation"])
            motion = np.linalg.inv(data._global_from_ego(cam_sd)) @ data._global_from_ego(lid_sd)
            per_frame = transform_matrix(cs_c["translation"], cs_c["rotation"], inverse=True) @ motion @ transform_matrix(cs_l["translation"], cs_l["rotation"])
            frames.append(CalibFrame(points=raw[:, :3].astype(float), gray=gray, intrinsic=np.asarray(cs_c["camera_intrinsic"], float),
                                     ring=raw[:, 4].astype(int), cam_from_lidar=per_frame))  # fmt: skip
        if len(frames) < 3:
            print(f"{cam}: không đủ frame")
            continue
        start = t_nominal
        if args.perturb:  # làm lệch cùng một góc ở ngoại vi chung lẫn bản riêng từng frame
            u = rng.normal(size=3)
            d = u / np.linalg.norm(u) * args.perturb
            start = rotate(t_nominal, d)
            for f in frames:
                f.cam_from_lidar = rotate(f.cam_from_lidar, d)
        r = refine_rotation(frames, start, max_iter=cfg.max_iter)
        line = f"{cam:16s} dịch {r['moved_deg']:.2f}° (xoay {r['rot_deg']}), điểm khớp {r['score_before']:.4f} -> {r['score_after']:.4f}"
        if args.perturb:
            line += f" | lệch so với ngoại vi gốc: trước {rotation_deg_between(start, t_nominal):.2f}°, sau {rotation_deg_between(r['cam_from_lidar'], t_nominal):.2f}°"
        print(line + ("   <- CẢNH BÁO: có thể lệch" if r["moved_deg"] > cfg.warn_deg else ""), flush=True)


if __name__ == "__main__":
    main()
