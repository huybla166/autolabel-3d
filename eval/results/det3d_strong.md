# 3D: một mô hình mạnh (BEVFusion, TransFusion-L) so với bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel

Chạy 2026-10-05 trên PC RTX 3090. Câu hỏi: giữ bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel (mặc định từ 2026-09-30, `det3d_heldout.md`) hay đổi
sang một mô hình mạnh. Kết luận: **đổi sang BEVFusion + tinh chỉnh theo track** (dữ liệu thiếu camera: TransFusion-L).

## Cách chạy

- Mô hình và trọng số của MMDetection3D, không train lại. `bevfusion` (LiDAR + 6 camera, Swin-T) và `transfusion_l`
  (config chỉ LiDAR của BEVFusion) chạy từ bản đã vá trong `tools3d/third_party/mmdet3d_bevfusion/` (op của mmcv,
  `bev_pool` thuần PyTorch, không biên dịch).
- Dữ liệu: 26 scene val có đủ file trên PC (27 scene của `det3d_heldout.md` trừ scene-0553, nằm ở blob chưa tải), tách
  theo cùng giao thức: **dev** = 3 scene demo (119 keyframe), **held-out** = 23 scene còn lại (916 keyframe).
- Mọi cấu hình "+ track" qua cùng `refine3d.refine_tracks`; gộp nhiều mô hình bằng `refine3d.fuse` (trọng số bằng nhau).
- Lệnh: `run3d.py infos / run / eval`. Số liệu thô của lần chấm này: `eval/results/det3d/summary_strong.json`
  (`ensemble` = BEVFusion + track, `ensemble4` = gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track). `summary.json` trong repo vẫn là lần chấm
  27 scene trên laptop; chạy `eval` trên máy nào thì file đó được ghi lại theo scene của máy ấy.

## Kết quả (mAP / NDS so với nhãn gốc nuScenes)

| Cấu hình | dev | **held-out** | s/keyframe |
|---|---|---|---|
| PointPillars | 0.394 / 0.503 | 0.438 / 0.550 | 0.32 |
| SSN | 0.451 / 0.510 | 0.406 / 0.552 | 0.27 |
| CenterPoint pillar | 0.427 / 0.520 | 0.508 / 0.603 | 0.19 |
| CenterPoint voxel | 0.527 / 0.566 | 0.582 / 0.658 | 0.29 |
| FCOS3D (camera) | 0.281 / 0.330 | 0.329 / 0.418 | 0.82 |
| PGD (camera) | 0.324 / 0.356 | 0.372 / 0.443 | 0.96 |
| TransFusion-L | 0.595 / 0.603 | 0.632 / 0.695 | 0.25 |
| BEVFusion | 0.630 / 0.621 | 0.660 / 0.710 | 0.54 |
| CenterPoint voxel + track | 0.562 / 0.594 | 0.615 / 0.692 | 0.29 |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track (mặc định cũ, `ensemble4`) | **0.653** / 0.647 | 0.641 / 0.703 | 1.05 |
| TransFusion-L + track | 0.613 / 0.627 | 0.653 / 0.718 | 0.25 |
| **BEVFusion + track (mặc định mới, `ensemble`)** | 0.646 / 0.653 | **0.677 / 0.729** | 0.54 |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + TransFusion-L + track | 0.652 / 0.648 | 0.660 / 0.717 | 1.30 |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + BEVFusion + track | 0.662 / 0.657 | 0.666 / 0.718 | 1.59 |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + BEVFusion (trọng số 2) + track | 0.664 / 0.661 | 0.679 / 0.727 | 1.59 |
| TransFusion-L + BEVFusion + track | 0.642 / 0.647 | 0.677 / 0.731 | 0.78 |
| CenterPoint voxel + TransFusion-L + BEVFusion + track | 0.633 / 0.636 | 0.678 / 0.734 | 1.07 |

s/keyframe: tổng thời gian suy luận các mô hình trong cấu hình trên RTX 3090 (BEVFusion dùng 2.1 GB VRAM).

AP từng lớp trên held-out, gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track → BEVFusion + track:

- car 0.90 → 0.91 · pedestrian 0.89 → 0.92 · bus 0.85 → 0.86 · traffic_cone 0.80 → 0.85
- truck 0.60 → 0.69 · bicycle 0.59 → 0.64 · **motorcycle 0.56 → 0.73**
- barrier 0.50 → 0.49 · construction_vehicle 0.50 → 0.49 · trailer 0.21 → 0.19

Ở ngưỡng điểm 0.3 (khớp cùng lớp, tâm < 2 m): gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel precision 0.80 / recall 0.81; BEVFusion 0.87 / 0.79, tức ít box sai
phải xoá hơn, số vật sót tương đương. Sai số trên box đúng: vận tốc 0.32 → 0.29 m/s, hướng 0.22 → 0.20 rad.

## Vì sao đổi

- **Dev đánh lừa.** Trên 3 scene dev bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel (0.653) vẫn nhỉnh hơn BEVFusion (0.646); held-out lớn hơn 7 lần cho
  BEVFusion hơn 0.036 mAP và 0.026 NDS. Lượt chạy trước đó trên 24 scene (held-out 21 scene) cho cùng thứ tự:
  0.609 → 0.647 (TransFusion-L) → 0.665 (BEVFusion).
- **Gộp thêm PointPillars + SSN + CenterPoint pillar + CenterPoint voxel vào mô hình mạnh không tăng** (0.666 so với 0.677), phải cho BEVFusion trọng số 2 mới hoà,
  mà thời gian gấp 3.
- **Nhanh hơn 2–4 lần** so với chạy 4 mô hình, và chỉ một lượt suy luận.
- Thiếu camera thì TransFusion-L vẫn hơn bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel (+0.012 mAP, +0.015 NDS) và nhanh gấp 4.

## Giới hạn

- BEVFusion cần đủ 6 camera kiểu nuScenes (ảnh 1600×900, có hiệu chuẩn); `run3d.py predict` kiểm tra và tự dùng
  TransFusion-L khi không đủ. Chưa thử BEVFusion trên dữ liệu ngoài nuScenes.
- trailer (~0.2), construction_vehicle và barrier (~0.5) vẫn yếu ở mọi cấu hình: đổi mô hình không giải quyết.
- Không có TTA lật trục cho hai mô hình mới.
- Chưa thử LION / DSVT / UniTR (cần op riêng không có bản dựng sẵn cho Windows; chênh lệch công bố so với BEVFusion ≤ 0.02).
- Số của bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel ở đây (0.641) thấp hơn `det3d_heldout.md` (0.668) vì tập held-out khác: 23 scene so với 24 scene.
