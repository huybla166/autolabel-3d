# Radar nuScenes có giúp gán nhãn 3D không? (2026-10-05)

Thử trên dự đoán ensemble đã cache (4 mô hình LiDAR + track, `track_min_score` 0.05), CPU, bộ chấm tự viết
(`eval/results/radar/ev.py`, không AAE). Radar: 5 cảm biến ở keyframe, target chuyển sang hệ toàn cục, lọc
`invalid_state = 0`, `ambig_state = 3`; "động" = `dyn_prop` ∈ {0, 2, 6}. Target "trong box" = nằm trong hình chữ nhật BEV
của box nới thêm 0.5–1 m. Dev = 3 scene demo (119 keyframe, đủ radar); test = 24 scene val (795 / 957 keyframe có radar;
mAP của test trong file này tính trên 795 keyframe đó nên khác bảng chính).

Script: `eval/results/radar/*.py` (chạy từ thư mục có cache của phiên Claude; `radar_sd.py` → `radar_pose.py` →
`radar_read.py` tạo `radar.pkl`).

## Kết luận

| Cách dùng radar | dev | test | Kết luận |
|---|---|---|---|
| **Trộn vận tốc xuyên tâm** của radar với vận tốc box (50/50, lớp xe, nới 0.5 m) | AVE 0.321 → 0.306, NDS* +0.002 | AVE 0.329 → 0.290, NDS* 0.675 → 0.679 | Có ích nhỏ; mAP không đổi |
| Thay hẳn vận tốc xuyên tâm bằng radar | AVE 0.321 → 0.328 | AVE 0.329 → 0.308 | Dev giảm, không dùng |
| Thay cả vector vận tốc bằng radar | AVE 0.701 | — | Sai: radar chỉ đo thành phần xuyên tâm |
| Cứu box điểm thấp (0.05–0.3) có target radar động: +0.1 / +0.2 điểm | mAP 0.654 → 0.639 / 0.572 | — | Hại. Box thấp có radar đúng 7 %, không có radar đúng 6 %: radar không phân biệt được |
| Radar làm tín hiệu QA cho box ≥ 0.3 (score + 0.1 × có radar) | AUC 0.872 → 0.857 | AUC 0.837 → 0.827 | Hại. AUC của riêng radar 0.54–0.57 |
| Tìm vật bị sót bằng target radar động | 16 % vật sót có target | 17 % | Vô dụng: 80 % target động nằm ngoài mọi box nhãn gốc (nhiễu, nền) |

Vì sao vận tốc radar không hơn: sai số xuyên tâm của box sau tinh chỉnh theo track là 0.20–0.22 m/s, của radar 0.23–0.30
m/s (test, n = 4411 box khớp nhãn gốc); với vật đang chạy radar kém hơn (0.49 so với 0.43). Vận tốc box lấy từ sai phân vị
trí qua các keyframe, cùng cách nhãn gốc nuScenes tính vận tốc, nên hợp với bộ chấm hơn. Radar ARS408 của nuScenes thưa
(~475 target / keyframe cho 5 cảm biến, 51 % hợp lệ), nhiều nhiễu, không thấy người.

## Có đưa vào sản phẩm không

Chỉ mục trộn vận tốc là có lợi, và lợi ích nhỏ (AVE −12 % trên test, NDS +0.005, không đổi box nào cho người duyệt).
Cần đọc thêm 5 file radar mỗi keyframe trong `run3d.py predict`. Chưa đưa vào; nếu nhóm muốn số NDS cao hơn trong báo
cáo thì làm, công khoảng nửa ngày. Ba cách còn lại không làm.
