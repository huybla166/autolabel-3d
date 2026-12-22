# Thử nghiệm các ý từ báo cáo "Đồng bộ và hiệu chuẩn LiDAR–camera" (2026-10-05)

Bốn ý được đánh giá là có thể đưa vào sản phẩm (kiểm tra hiệu chuẩn, tinh chỉnh ngoại vi không mục tiêu, khớp timestamp
có bù chuyển động ego, deskew) được thử trên nuScenes v1.0-mini, hai scene thuộc tập val (scene-0103, scene-0916), 81
keyframe, CAM_FRONT, detector YOLOE fine-tune toàn mạng (cache). Chạy CPU, không cần train. Script và số liệu trong thư
mục này (`common.py`, `exp1.py` … `exp4.py`, `*.json`, `*.log`).

Hai thước đo:

- **Điểm vật vào box detector** (có nhãn, dùng để chấm): điểm LiDAR nằm trong box 3D của nhãn gốc được chiếu xuống ảnh;
  tỉ lệ rơi vào box của detector cùng lớp. Box detector không phụ thuộc ngoại vi nên dùng làm mốc được.
- **Điểm cạnh** (không nhãn, sản phẩm tính được): độ gãy khúc của điểm LiDAR theo từng ring × độ mạnh cạnh ảnh tại
  pixel chiếu (ý tưởng Levinson–Thrun). **Điểm box** (không nhãn): tỉ lệ điểm trong box detector có độ sâu gần độ
  sâu vật (Calib-Anything rút gọn, dùng box thay mask).

## 1. Ngoại vi lệch bao nhiêu thì nhãn hỏng, và điểm kiểm tra có thấy không

Nhiễu loạn ngẫu nhiên quanh ngoại vi gốc (trung bình 4 hướng):

| Lệch | Điểm vật vào box detector (gốc 0.930) | Điểm cạnh (% gốc) | Điểm box (% gốc) |
|---|---|---|---|
| xoay 0.5° | 0.910 | 99% | 98% |
| xoay 1° | 0.863 | 97% | 98% |
| xoay 2° | 0.687 | 93% | 86% |
| xoay 5° | 0.357 | 89% | 71% |
| tịnh tiến 0.1 m | 0.935 | 100% | 101% |
| tịnh tiến 0.2 m | 0.905 | 99% | 99% |
| tịnh tiến 0.5 m | 0.751 | 95% | 91% |

- Xoay 1° đã làm 7% điểm vật rơi ra ngoài box; 2° làm hỏng một phần tư. Tịnh tiến tới 0.2 m gần như vô hại.
- Hai điểm kiểm tra giảm đơn điệu theo độ lệch, nhưng biến thiên giữa các frame (điểm cạnh lệch chuẩn 0.021 trên
  trung bình 0.177, tức 12%) lớn hơn mức giảm do lệch 1–2°. **Không dùng được giá trị tuyệt đối của điểm làm ngưỡng
  "hiệu chuẩn lệch"**; cách khả thi là chạy tinh chỉnh (mục 2) rồi xem nó dịch ngoại vi đi bao xa.

## 2. Tinh chỉnh ngoại vi không mục tiêu (Calib-Anything rút gọn)

Nelder-Mead trên tổng điểm cạnh của 27 keyframe (bản đồ cạnh hai mức: mượt σ=3 rồi sắc σ=1), xuất phát từ ngoại vi bị
làm lệch. Chỉ tối ưu 3 góc xoay; mỗi lần chạy 5–6 s trên CPU 2 nhân.

| Xuất phát | Sau tinh chỉnh (lệch so với gốc nuScenes) | Điểm vật vào box detector trước → sau |
|---|---|---|
| đúng (null) | 0.45° | 0.928 → 0.946 |
| 0.5° | 0.45 / 0.47 / 0.51° | 0.86 → 0.95 |
| 1° | 0.58 / 0.51 / 0.41° | 0.72–0.92 → 0.94 |
| 2° | 0.71 / 1.00 / 0.98° | 0.72–0.80 → 0.90–0.93 |
| 3° | 0.85 / 1.24 / 0.47° | 0.46–0.84 → 0.88–0.92 |
| 5° | 1.10° / **5.04°** / **11.64°** | 0.42–0.60 → 0.89 / 0.57 / 0.21 |

- Lệch tới 3° được kéo về dưới 1.3° trong mọi lần thử; 5° thì 2/3 lần thất bại (rơi vào cực trị sai). Vùng hội tụ
  khoảng ±3°, đủ cho sai số của `calib.json` do người tự đo, không đủ cho khai sai trục.
- Điểm hội tụ cách ngoại vi gốc nuScenes ~0.45° một cách nhất quán, nhưng **điểm vật vào box detector cao hơn gốc**
  (0.946 so với 0.928). Theo thước đo của chính sản phẩm, ngoại vi tinh chỉnh khớp ảnh hơn ngoại vi nhà cung cấp (có thể
  do mốc thời gian phơi sáng camera, xem mục 3). Không khẳng định được cái nào "đúng" hơn nếu không có bảng hiệu chuẩn.
- Thêm 3 tham số tịnh tiến: kết quả xoay tương đương, tịnh tiến gần như đứng yên (0.05 → 0.05–0.11 m): tịnh tiến không
  quan sát được từ cạnh ảnh với vật ở xa, đúng như lý thuyết. Bản 6 tham số với xuất phát ≥ 2° chạy quá lâu, đã dừng.
- Bản đầu (10 frame, điểm cạnh mượt + điểm box, 6 tham số, `exp2.py`): kém hơn hẳn, null trôi 1.13°, không kéo được
  lệch 3°. Số frame và bản đồ cạnh hai mức là hai yếu tố quyết định.
- Dùng làm bộ kiểm tra: ngoại vi gốc chỉ bị dịch 0.45°, lệch 2° bị dịch 1.0–1.3°, lệch 3° dịch 1.8–2.5°. Ngưỡng cảnh
  báo hợp lý: tinh chỉnh dịch ngoại vi quá 1° thì báo "hiệu chuẩn có thể lệch".

## 3. Khớp timestamp và bù chuyển động ego giữa camera và LiDAR

nuScenes: camera keyframe chụp lệch mốc LiDAR trung bình 35 ms. Sản phẩm đã bù chuyển động ego giữa hai mốc trong
`lidar_in_image`; thử bỏ bù để xem mất gì, và thử ghép ảnh sweep lệch 1–2 nhịp (63–190 ms).

| Ảnh ghép với LiDAR keyframe | lệch thời gian TB | ego dịch TB | điểm cạnh không bù → có bù | % frame có bù tốt hơn |
|---|---|---|---|---|
| keyframe (hiện tại) | 35 ms | 0.19 m | 0.1748 → 0.1776 | 65% |
| sweep +1 | 63 ms | 0.35 m | 0.1712 → 0.1761 | 71% |
| sweep −1 | 98 ms | 0.54 m | 0.1703 → 0.1765 | 78% |
| sweep +2 | 152 ms | 0.80 m | 0.1675 → 0.1753 | 80% |
| sweep −2 | 190 ms | 1.01 m | 0.1679 → 0.1718 | 73% |

- Không bù ở keyframe: điểm vật lệch trung vị 7.4 px (phân vị 90: 21 px; vật dưới 15 m: 14.5 px); điểm vật vào box
  detector 0.930 → 0.899. Mức này tương đương lệch ngoại vi 0.5–1°, nên bù ego là bắt buộc và đã có sẵn.
- Ảnh lệch 150–190 ms có bù còn khớp hơn ảnh keyframe không bù (0.1753 so với 0.1748): với dữ liệu rời có
  `poses.json`, ghép ảnh gần nhất trong cửa sổ ±200 ms rồi bù ego là đủ; không cần đồng bộ phần cứng.

## 4. Deskew đám mây điểm theo chuyển động ego

Thời gian từng điểm suy từ góc phương vị (một vòng quét 50 ms), pose ego nội suy giữa sweep LiDAR trước và keyframe;
thử cả hai chiều quay.

| | điểm cạnh | điểm vật vào box detector |
|---|---|---|
| gốc (mọi frame, n=79) | 0.1765 | 0.929 |
| deskew chiều A / B | 0.1755 / 0.1764 | 0.916 / 0.927 |
| gốc (xe chạy > 5 m/s, n=38) | 0.1875 | 0.919 |
| deskew chiều A / B | 0.1857 / 0.1873 | 0.901 / 0.917 |

Không cải thiện ở chiều nào, kể cả khi xe chạy nhanh: đám mây điểm nuScenes đã được bù trong quá trình ghi, hoặc mô hình
thời gian theo góc không đúng với cảm biến này. Không đưa vào sản phẩm; dữ liệu rời có timestamp từng điểm thì xem lại.

## Đã đưa vào sản phẩm (05/10)

`src/services/calib_refine.py` + `lidarcam.check_calibration`: tinh chỉnh 3 góc xoay, Nelder-Mead thô (σ=3) rồi tinh
(σ=1), 7 điểm xuất phát (0 và ±2° quanh từng trục) để tránh cực trị sai; ngoại vi riêng từng frame có bù ego (bỏ bù thì
ngoại vi đúng trôi 1.5° thay vì 0.45°). Kết quả `tools3d/calib_check.py --perturb` trên 30 keyframe của 2 scene: lệch 2°
(4 hướng) → 0.41–0.50°; lệch 3° (2 hướng) → 0.47 / 0.65°; lệch 5° → 0.42° / 7.67° (cảnh báo vẫn bật vì dịch 4.2°); ngoại
vi gốc dịch 0.42° (CAM_FRONT); 5 camera khác với ngoại vi gốc dịch 0.27–0.59°, không camera nào vượt ngưỡng cảnh báo 1°.
Đã thử thêm độ gãy khúc giữa hai tia kề (mép trên / dưới vật): mặt đường cũng gãy vài mét giữa hai tia
nên át tín hiệu, tinh chỉnh trôi 6°; bỏ.

## Kết luận

| Ý | Kết quả thử | Đưa vào sản phẩm? |
|---|---|---|
| Kiểm tra hiệu chuẩn bằng điểm tuyệt đối | biến thiên giữa frame lớn hơn tín hiệu | Không, thay bằng dòng dưới |
| Tinh chỉnh ngoại vi (3 góc xoay, điểm cạnh, ~30 keyframe) + cảnh báo khi dịch > 1° | kéo lệch ≤ 3° về < 1.3°, 5–6 s CPU | Có, cho luồng "LiDAR rời + camera" |
| Bù chuyển động ego giữa mốc camera và LiDAR | đã có; bỏ đi mất 3% điểm vật vào box | Giữ; mở rộng cho ảnh lệch tới ±200 ms khi có pose |
| Deskew theo ego | không đổi trên nuScenes | Không |

Giới hạn: 2 scene, 81 keyframe, một camera; nhiễu loạn tổng hợp (không có dữ liệu thật hiệu chuẩn sai); điểm cạnh dùng
ring của Velodyne HDL-32E, LiDAR rắn không có ring thì phải thay cách tính độ gãy khúc.
