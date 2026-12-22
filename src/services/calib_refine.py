"""Kiểm tra và tinh chỉnh ngoại vi LiDAR -> camera không cần bảng hiệu chuẩn (luồng "LiDAR rời + camera").

Ý tưởng: điểm LiDAR ở chỗ độ sâu gãy khúc (mép vật) phải rơi lên cạnh ảnh (Levinson & Thrun 2013; Calib-Anything rút
gọn, không cần mask). Điểm khớp = tổng (độ gãy khúc x độ mạnh cạnh ảnh tại pixel chiếu) / tổng độ gãy khúc, tính trên
~30 keyframe; tối ưu 3 góc xoay bằng Nelder-Mead, thô (cạnh làm mượt σ=3) rồi tinh (σ=1).

Chỉ tối ưu xoay: thử trên nuScenes mini (eval/results/calib/) cho thấy tịnh tiến không quan sát được từ cạnh ảnh, còn
xoay lệch tới 3° được kéo về dưới 1.3° (5° thì 2/3 lần thất bại). Ngoại vi đúng bị dịch ~0.45°, lệch 2° bị dịch
1.0–1.3°, nên dịch quá `warn_deg` (1°) là dấu hiệu calib.json lệch. Mặc định chỉ cảnh báo, không tự thay ngoại vi.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CalibFrame:
    points: np.ndarray  # (N, 3) trong hệ LiDAR
    gray: np.ndarray  # ảnh xám (H, W) uint8
    intrinsic: np.ndarray  # 3x3
    ring: np.ndarray | None = None  # chỉ số tia (nuScenes cột 5); None = suy từ góc ngẩng
    # Ngoại vi riêng của frame này (đã bù chuyển động ego giữa mốc camera và mốc LiDAR); None = dùng ngoại vi chung.
    # Góc tinh chỉnh là một cho mọi frame và được áp lên từng ngoại vi riêng. Bỏ bù ego thì tinh chỉnh trôi ~1.5°
    # thay vì 0.45° trên nuScenes (xe quay 20°/s trong 35 ms lệch mốc đã là 0.7°).
    cam_from_lidar: np.ndarray | None = None


def rotvec_to_matrix(r: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * kx @ kx


def rotate(cam_from_lidar: np.ndarray, rot_deg: np.ndarray) -> np.ndarray:
    """Xoay thêm ngoại vi trong hệ camera: cam_from_lidar' = R(rot) @ cam_from_lidar."""
    d = np.eye(4)
    d[:3, :3] = rotvec_to_matrix(np.deg2rad(np.asarray(rot_deg, float)))
    return d @ cam_from_lidar


def rotation_deg_between(a: np.ndarray, b: np.ndarray) -> float:
    d = a[:3, :3] @ b[:3, :3].T
    return float(np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))))


def edge_map(gray: np.ndarray, sigma: float) -> np.ndarray:
    import cv2

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    e = np.sqrt(gx * gx + gy * gy)
    e = np.clip(e / (np.percentile(e, 99) + 1e-6), 0, 1)
    return cv2.GaussianBlur(e, (0, 0), sigma)


def discontinuity(points: np.ndarray, ring: np.ndarray | None = None, n_rings: int = 64) -> np.ndarray:
    """Độ gãy khúc độ sâu của từng điểm so với hai điểm kề trên cùng tia (0..1, chặn ở 5 m).

    Chỉ so trong cùng tia: so với tia kề (mép trên / dưới) thì mặt đường cũng "gãy" vài mét giữa hai tia và át hết
    tín hiệu (đã thử trên nuScenes: tinh chỉnh trôi 6°)."""
    d = np.linalg.norm(points[:, :2], axis=1)
    az = np.arctan2(points[:, 1], points[:, 0])
    if ring is None:  # không có chỉ số tia: gom theo góc ngẩng
        el = np.arctan2(points[:, 2], np.maximum(d, 1e-6))
        lo, hi = np.percentile(el, [0.5, 99.5])
        ring = np.clip(((el - lo) / max(hi - lo, 1e-6) * (n_rings - 1)).round(), 0, n_rings - 1).astype(int)
    out = np.zeros(len(d))
    for r in np.unique(ring):
        ii = np.where(ring == r)[0]
        if len(ii) < 3:
            continue
        o = ii[np.argsort(az[ii])]
        dd = d[o]
        dif = np.maximum(np.abs(np.roll(dd, -1) - dd), np.abs(dd - np.roll(dd, 1)))
        out[o] = np.clip(dif, 0, 5) / 5
    return out


def _project(points: np.ndarray, cam_from_lidar: np.ndarray, intrinsic: np.ndarray, w: int, h: int, min_depth: float = 1.0):
    pc = points @ cam_from_lidar[:3, :3].T + cam_from_lidar[:3, 3]
    ok = pc[:, 2] > min_depth
    uv = pc[ok] @ intrinsic.T
    uv = uv[:, :2] / uv[:, 2:3]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return uv[inside], np.where(ok)[0][inside]


def edge_score(points: np.ndarray, disc: np.ndarray, cam_from_lidar: np.ndarray, intrinsic: np.ndarray, edge: np.ndarray) -> float:
    h, w = edge.shape
    uv, idx = _project(points, cam_from_lidar, intrinsic, w, h)
    if len(idx) == 0:
        return 0.0
    e = edge[uv[:, 1].astype(int), uv[:, 0].astype(int)]
    return float((e * disc[idx]).sum() / max(disc[idx].sum(), 1e-6))


def refine_rotation(frames: list[CalibFrame], cam_from_lidar: np.ndarray, max_iter: int = 200, start_deg: float = 2.0) -> dict:
    """Trả về {cam_from_lidar (đã tinh chỉnh), moved_deg, score_before, score_after, rot_deg}."""
    from scipy.optimize import minimize

    prep = []
    for f in frames:
        pts = np.asarray(f.points, float)[:, :3]
        base = cam_from_lidar if f.cam_from_lidar is None else np.asarray(f.cam_from_lidar, float)
        prep.append((pts, discontinuity(pts, f.ring), np.asarray(f.intrinsic, float), base,
                     edge_map(f.gray, 3.0), edge_map(f.gray, 1.0)))  # fmt: skip

    def objective(p, level):
        return -float(np.mean([edge_score(pts, disc, rotate(base, p), k_, coarse if level == 0 else fine)
                               for pts, disc, k_, base, coarse, fine in prep]))  # fmt: skip

    def solve(p0, level, step, iters):
        simplex = np.array([p0] + [p0 + e for e in np.diag([step] * 3)])
        r = minimize(objective, p0, args=(level,), method="Nelder-Mead",
                     options=dict(initial_simplex=simplex, maxiter=iters, xatol=1e-3, fatol=1e-7))  # fmt: skip
        return r.x, r.fun

    # Mức thô, nhiều điểm xuất phát (0 và ±start_deg quanh từng trục) để tránh cực trị sai (1/3 lần thử trên nuScenes rơi
    # vào cực trị sai khi chỉ xuất phát từ 0), lấy nghiệm tốt nhất rồi tinh ở mức sắc
    starts = [np.zeros(3)] + [s * np.eye(3)[i] for i in range(3) for s in (start_deg, -start_deg)]
    best = min((solve(p0, 0, 1.0, max_iter // 2) for p0 in starts), key=lambda r: r[1])
    p, _ = solve(best[0], 1, 0.3, max_iter)
    refined = rotate(cam_from_lidar, p)
    return dict(cam_from_lidar=refined, rot_deg=[round(float(v), 3) for v in p],
                moved_deg=round(rotation_deg_between(refined, cam_from_lidar), 3),
                score_before=round(-objective(np.zeros(3), 1), 4), score_after=round(-objective(p, 1), 4))  # fmt: skip


def pick(items: list, n: int) -> list:
    """n phần tử trải đều (frame đầu, giữa, cuối đều có mặt)."""
    if len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in sorted(set(idx.tolist()))]
