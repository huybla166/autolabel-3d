# Ghép track 3D: tham lam / Hungarian / hai lượt, và số keyframe track được chờ (08/10/2026)

Thử trên `tools3d/refine3d.py` (bước tinh chỉnh theo track dùng cho mọi cấu hình 3D "+ track", kể cả BEVFusion mặc định).
Dự đoán có sẵn trên laptop (`tools3d/work`, 4 mô hình LiDAR, có TTA nếu đã chạy), 27 scene val: dev = 3 scene demo
(119 keyframe), held-out = 24 scene (957 keyframe). Không suy luận lại, chạy CPU. Script: `tools3d/exp_track_assign.py`
(`--set assign | gap | gap2`), số thô: `eval/results/track_assign.json`.

Đổi ID: ở điểm ≥ 0,3, mỗi vật GT ghép với box cùng lớp gần nhất (tâm < 2 m); đếm số lần `tracking_id` của box ghép với
cùng một vật đổi giữa hai lần được thấy. Cột cuối là đổi ID / số lần ghép được.

## 1. Cách ghép (chờ 3 keyframe như cũ)

| Đầu vào | Cách ghép | mAP / NDS dev | mAP / NDS held-out | Đổi ID |
|---|---|---|---|---|
| CenterPoint voxel | greedy (mặc định) | 0.573 / 0.583 | 0.616 / 0.689 | 1206 / 23099 |
| CenterPoint voxel | hungarian | 0.572 / 0.585 | 0.611 / 0.684 | 1786 / 23072 |
| CenterPoint voxel | hungarian, 2 lượt | 0.577 / 0.586 | 0.615 / 0.687 | 1247 / 23136 |
| Gộp 4 mô hình LiDAR | greedy (mặc định) | 0.654 / 0.647 | 0.674 / 0.717 | 893 / 20606 |
| Gộp 4 mô hình LiDAR | hungarian | 0.644 / 0.642 | 0.666 / 0.709 | 1633 / 20419 |
| Gộp 4 mô hình LiDAR | hungarian, 2 lượt | 0.648 / 0.644 | 0.672 / 0.716 | 903 / 20608 |

- **Hungarian kém hơn tham lam**: đổi ID tăng 48% (CenterPoint voxel) và 83% (gộp 4), mAP held-out giảm 0,005–0,008.
  Hungarian chỉ tối thiểu tổng khoảng cách nên một box sai điểm thấp nằm gần vị trí dự đoán có thể lấy mất track của box
  đúng điểm cao; tham lam theo điểm giảm dần (tracker của CenterPoint) không bị vậy.
- Ghép hai lượt (box ≥ 0,3 trước) kéo Hungarian về gần bằng tham lam nhưng không vượt. Tham lam hai lượt trùng hẳn tham lam
  một lượt (tham lam đã xét box điểm cao trước).
- **Giữ tham lam.**

## 2. Số keyframe một track được chờ khi vật bị che / detector sót (tham lam)

| Đầu vào | Chờ | mAP / NDS dev | mAP / NDS held-out | Đổi ID |
|---|---|---|---|---|
| CenterPoint voxel | chờ 1 keyframe | 0.544 / 0.569 | 0.606 / 0.684 | 1314 / 23012 |
| CenterPoint voxel | chờ 2 keyframe | 0.566 / 0.580 | 0.614 / 0.686 | 1218 / 23067 |
| CenterPoint voxel | chờ 3 keyframe (mặc định) | 0.573 / 0.583 | 0.616 / 0.689 | 1206 / 23099 |
| CenterPoint voxel | chờ 5 keyframe | 0.582 / 0.589 | 0.623 / 0.691 | 1228 / 23110 |
| CenterPoint voxel | chờ 8 keyframe | 0.588 / 0.592 | 0.626 / 0.693 | 1238 / 23115 |
| Gộp 4 mô hình LiDAR | chờ 1 keyframe | 0.652 / 0.646 | 0.670 / 0.714 | 898 / 20733 |
| Gộp 4 mô hình LiDAR | chờ 2 keyframe | 0.652 / 0.646 | 0.672 / 0.715 | 874 / 20637 |
| Gộp 4 mô hình LiDAR | chờ 3 keyframe (mặc định) | 0.654 / 0.647 | 0.674 / 0.717 | 893 / 20606 |
| Gộp 4 mô hình LiDAR | chờ 5 keyframe | 0.654 / 0.647 | 0.676 / 0.718 | 901 / 20598 |
| Gộp 4 mô hình LiDAR | chờ 8 keyframe | 0.657 / 0.648 | 0.676 / 0.719 | 917 / 20588 |
| CenterPoint voxel | chờ 12 keyframe | 0.589 / 0.592 | 0.627 / 0.694 | 1238 / 23112 |
| CenterPoint voxel | chờ 16 keyframe | 0.590 / 0.593 | 0.627 / 0.694 | 1237 / 23112 |
| CenterPoint voxel | chờ 24 keyframe | 0.590 / 0.593 | 0.628 / 0.694 | 1239 / 23109 |
| Gộp 4 mô hình LiDAR | chờ 12 keyframe | 0.656 / 0.648 | 0.677 / 0.719 | 918 / 20577 |
| Gộp 4 mô hình LiDAR | chờ 16 keyframe | 0.656 / 0.648 | 0.677 / 0.719 | 918 / 20567 |
| Gộp 4 mô hình LiDAR | chờ 24 keyframe | 0.656 / 0.648 | 0.677 / 0.719 | 920 / 20570 |

- Chờ lâu hơn tăng mAP đều tới khoảng 8 keyframe (4 s) rồi đứng: CenterPoint voxel held-out 0,616 → 0,626 (+0,010),
  NDS 0,689 → 0,693; gộp 4 mô hình 0,674 → 0,676 (+0,003). Dev cũng tăng (+0,015 / +0,003).
- Lợi đến từ nối lại vật bị che lâu hơn 1,5 s và nội suy box cho các keyframe bị hụt ở giữa (`fill_gaps`).
- Đổi ID tăng nhẹ (+2,7% ở cả hai đầu vào): chờ lâu thì thỉnh thoảng nối nhầm sang vật khác.
- **Đổi mặc định `refine_tracks(max_gap)` từ 3 thành 8.** Chưa đo trên BEVFusion + track (mặc định sản phẩm) vì dự đoán
  BEVFusion của tập này nằm trên PC 3090; cần chạy lại `run3d.py eval` ở đó để xác nhận.
