# Metric đánh giá sản phẩm AutoLabel 3D

Chốt 14/10/2026. Mục tiêu của sản phẩm là **giảm khối lượng việc annotator phải tự tay làm**, nên metric đo bằng **số
thao tác** người phải làm, đếm được chính xác. Không đo bằng thời gian làm việc, vì số đó phụ thuộc người, độ quen tay và
lúc mất tập trung.

## Tóm tắt

- **Metric chính: Tỉ lệ giảm khối lượng việc (WR).** Phần trăm số thao tác sửa nhãn được bớt so với gán tay từ đầu,
  với điều kiện nhãn cuối vẫn đạt chất lượng.
- **Metric đi kèm: Tải kiểm tra.** Số box người phải nhìn để quyết định. Không phải thao tác sửa, nhưng vẫn tốn sức.
- Cùng một cách đếm dùng được ở hai nơi:
  1. **Mô phỏng với nhãn gốc** trên tập lớn. Đây là số chính thức trong báo cáo, chạy lại lúc nào cũng ra cùng kết quả.
  2. **Log thao tác thật** của người dùng trên web, để theo dõi khi dùng thật.
- Không cần thí nghiệm A/B bấm giờ.

## 1. Đếm khối lượng việc

Một **thao tác** là một vật mà người phải tự tay động vào. Mỗi vật tính tối đa một lần cho mỗi frame.

| Loại | Khi nào phải làm |
|---|---|
| Vẽ thêm | Vật thật mà máy không có box đúng |
| Xoá | Box máy không ứng với vật thật nào |
| Đổi lớp | Box đúng chỗ nhưng sai lớp |
| Chỉnh box | Box đúng lớp nhưng lệch: IoU với nhãn gốc < 0,7 (2D), hoặc sai tâm / kích thước / hướng quá ngưỡng (3D) |

**Gán tay từ đầu:** mọi vật thật đều phải vẽ, nên `W_tay = số vật thật`.

**Dùng sản phẩm:** `W_công cụ = vẽ thêm + xoá + đổi lớp + chỉnh box`. Box máy đã đúng thì không tính.

```
WR = 1 − Σ W_công cụ / Σ W_tay
```

- Ví dụ: frame có 10 xe, máy đúng 7, sai lớp 1, sót 2, thừa 1. Khi đó W_công cụ = 2 + 1 + 1 = 4, W_tay = 10, nên WR = 60%.
- **Video:** frame nhận nhãn lan truyền cũng đếm như vậy. Lan truyền tốt thì các frame sau gần như không phải động vào.
  Gán tay thì mỗi frame vẽ lại mọi vật.
- Báo cáo tách theo loại thao tác và theo lớp. Ví dụ xe máy đêm có thể là nơi phải vẽ thêm nhiều nhất.
- Không gán trọng số cho từng loại (ví dụ "vẽ = 3 lần xoá"), vì trọng số đó lại là đoán. Nếu cần thì báo thêm một bản
  có trọng số theo số lần bấm chuột, chỉ để tham khảo.

### Tải kiểm tra (đi kèm)

```
Tải kiểm tra = số box người phải xem (cờ medium / high + gợi ý dưới ngưỡng) / tổng box máy đưa ra
```

Box rủi ro thấp được duyệt theo lô nên không tính. Số này phải đọc cùng **lỗi lọt** ở dưới: cho duyệt lô hết thì tải
kiểm tra bằng 0 nhưng lỗi lọt tăng.

## 2. Cổng chất lượng: WR chỉ hợp lệ khi qua

Giả định người duyệt sửa đúng mọi box họ xem. Lỗi còn lại là:

- Box sai lọt qua duyệt lô.
- Vật bị sót mà không ai được nhắc tới (không có cờ, không có gợi ý).

| Cổng | Định nghĩa | Đạt khi |
|---|---|---|
| Lỗi lọt | (box sai lọt qua duyệt lô + vật sót không được nhắc) / số vật thật | ≤ 5% |

Vẽ **đường đánh đổi** qua 3 mức ngưỡng rủi ro: trục ngang là tải kiểm tra, trục dọc là lỗi lọt. Ngưỡng mặc định là điểm
trên đường có lỗi lọt ≤ 5% mà tải kiểm tra thấp nhất.

## 3. Đo trên đâu

| Phần | Tập | Vì sao |
|---|---|---|
| 2D ảnh | nuImages val (2.000), KITTI val, BDD val (cả đêm / mưa) | Có nhãn 2D thật. Không dùng nhãn 2D của nuScenes vì đó là box 3D chiếu xuống, rộng hơn box thật, làm "chỉnh box" bị đếm thừa |
| 2D miền Việt Nam | frame video phan 1 (nhãn tay) | Đúng miền dùng thật; chỉ dùng để chấm |
| Video | nuScenes held-out 20 scene | So có / không lan truyền, so các lựa chọn lan truyền |
| 3D | nuScenes held-out 23 scene | Nhãn 3D thật |

Công cụ: mở rộng `scripts/simulate_review.py` (đã có người duyệt mô phỏng theo nhãn gốc) để đếm thêm "chỉnh box", tính
tải kiểm tra và lỗi lọt; chạy trên 3090.

## 4. Theo dõi khi dùng thật

Log thao tác của app (correction log, M4) đã ghi từng lần xoá / đổi lớp / sửa box / vẽ thêm theo frame. Trang Metrics có
thể tính đúng WR và tải kiểm tra cho từng dự án. Không có nhãn gốc thì không tính được lỗi lọt; phần đó dùng **audit ngẫu
nhiên** đã có (tab QC, khoảng Wilson 95%).

## 5. Chỉ số giải thích (đã có)

| Chỉ số | Số hiện có | Liên quan tới WR |
|---|---|---|
| mAP50 2D: held-out nuScenes / KITTI / nuImages / BDD | 0,596 / 0,725 / 0,786 / 0,475 | Ít vẽ thêm, xoá, đổi lớp |
| Recall phan 1 @0,30, có gợi ý | 85,1% → 88,6% | Ít vẽ thêm |
| mAP / NDS 3D held-out | 0,677 / 0,729 | Như trên, cho 3D |
| HOTA / IDF1 lan truyền 2D (detector v2) | Optical flow + ByteTrack 0,645 / 0,819; DAM4SAM + BoT-SORT 0,645 / 0,821 | Frame sau ít phải động vào |
| QA 3D | 51% box tự duyệt, 93% trong đó đúng; bắt 86% box sai | Tải kiểm tra thấp, lỗi lọt thấp |

Điều kiện bắt buộc (đạt / không đạt):

- Ảnh hiển thị luôn được làm mờ.
- File xuất đọc lại được bằng công cụ chuẩn: pycocotools, nuscenes-devkit, KittiDB, pandas.
- Tự gán nhãn ≤ 5 s / frame trên 3090.

## 6. Ngưỡng (chốt trước khi chạy)

| | Đạt | Tốt |
|---|---|---|
| WR 2D ảnh | ≥ 50% | ≥ 70% |
| WR video (có lan truyền) | ≥ 70% | ≥ 85% |
| WR 3D | ≥ 50% | ≥ 70% |
| Lỗi lọt | ≤ 5% | ≤ 2% |
| Tải kiểm tra | ≤ 50% box | ≤ 30% box |

## 7. Việc cần làm

1. ~~Mô phỏng 2D ảnh~~: đã có `tools2d/metric_sim.py` (15/10): detector mặc định + gộp box + QA Agent, người duyệt chuẩn
   theo nhãn gốc, đếm đủ 4 loại thao tác, tải kiểm tra, lỗi lọt, theo lớp và theo cỡ vật, đường đánh đổi qua các cặp
   ngưỡng rủi ro; `--set khoá=giá_trị` để thử biến thể detector không sửa config.
2. Mô phỏng video (kể cả vật mới xuất hiện ở frame sau) và 3D: chưa làm; số video hiện lấy từ bộ chấm lan truyền (chỉ vật
   đã duyệt ở keyframe trước), số 3D ước lượng từ P / R.
3. Thêm WR và tải kiểm tra vào trang Metrics từ log thật.
4. Ghi số và ngưỡng đã chốt vào bảng chỉ số của PRD. M1 (thời gian) chỉ để tham khảo, không dùng để kết luận.

## 8. Hiện trạng so với metric (cập nhật 15/10/2026, tối; số có bước gộp box như sản phẩm)

**2D ảnh đo thật** trên 2.000 ảnh nuImages val (nhãn 2D vẽ tay, 15.756 vật), detector v2 → gộp box trùng
(`fuse_detections`, như `DetectorEnsemble`) → QA Agent, ngưỡng rủi ro của config (medium ≥ 0,17, high ≥ 0,40):
`eval/results/metric_sim/metric_sim.md`. (Bản đo đầu tiên không có bước gộp box: WR 66,6% / tải 52,3% / lỗi lọt 13,9%.)

| Chỉ số | Số đo | Ngưỡng đạt | Kết luận |
|---|---|---|---|
| WR 2D ảnh | **68,0%** (5.049 thao tác / 15.756 vật: vẽ thêm 2.349, xoá 1.495, đổi lớp 193, chỉnh box 1.012; nhận gợi ý 833 không tính) | ≥ 50% (tốt ≥ 70%) | **Đạt**, chưa tới mức tốt |
| Tải kiểm tra 2D | **51,4%** (6.093 box medium / high + 2.578 gợi ý trên 16.852 box máy đưa ra) | ≤ 50% | **Chưa đạt**, sát ngưỡng |
| Lỗi lọt 2D | **14,4%** = box sai lọt qua duyệt lô 205 (1,3%) + vật sót không box / gợi ý nào chạm tới 2.068 (13,1%) | ≤ 5% | **Chưa đạt**: phần lọt gần như toàn bộ là vật máy không thấy |
| WR video (lan truyền) | 70,4%, chỉ tính vật đã duyệt ở keyframe trước (held-out 20 scene) | ≥ 70% | Vừa chạm ngưỡng |
| WR 3D | ~67%, ước lượng từ P 0,87 / R 0,79 (BEVFusion + track) | ≥ 50% | Có khả năng đạt, chưa đo |
| Làm mờ, file xuất, tốc độ | Luôn làm mờ; xuất đọc lại được; 2D 0,05 s / ảnh, 3D 0,54 s / keyframe | Đạt / không | **Đạt** |

Đường đánh đổi theo ngưỡng rủi ro (cùng 2.000 ảnh):

| medium / high | Tải kiểm tra | WR | Box sai lọt | Lỗi lọt |
|---|---|---|---|---|
| 0,10 / 0,30 | 72,1% | 66,0% | 52 | 13,5% |
| **0,17 / 0,40 (config)** | 51,4% | 68,0% | 205 | 14,4% |
| 0,25 / 0,50 | 37,1% | 71,5% | 492 | 16,2% |
| 0,35 / 0,60 | 24,1% | 77,8% | 1.155 | 20,5% |

Vật sót không nhắc theo chiều cao box (ngưỡng config): < 16 px 31,5%, 16–32 px 20,9%, 32–64 px 13,2%, 64–128 px 8,7%,
≥ 128 px 5,6% — phần lọt là vật nhỏ / bị che.

Biến thể detector để giảm lỗi lọt (`metric_sim.py --set ...`, ngưỡng rủi ro config; `eval/results/metric_sim_*/`):

| Biến thể | Detector s / ảnh | Tải kiểm tra | WR | Vật sót không nhắc | Lỗi lọt | Lỗi lọt ở 0,10 / 0,30 |
|---|---|---|---|---|---|---|
| Mặc định | 0,05 | 51,4% | 68,0% | 2.068 (13,1%) | 14,4% | 13,5% (tải 72%) |
| Gợi ý từ 0,05 (`suggest_min_score`, `score_threshold` = 0,05) | 0,04 | 61,5% | 71,4% | 1.316 (8,4%) | 9,7% | 8,7% (tải 78%) |
| Lưới ô 2×2 (`yoloe.tiles: 2`) | 0,14 | 49,5% | 65,6% | 1.571 (10,0%) | 12,4% | 10,6% (tải 68%) |
| Lưới ô 2×2 + gợi ý từ 0,05 | 0,13 | 61,3% | 68,5% | 957 (6,1%) | 8,5% | 6,7% (tải 76%) |

Đọc kết quả:

- Ngưỡng rủi ro chỉ đổi được phần "box sai lọt" (52 → 1.155) và tải kiểm tra; phần lớn lỗi lọt (13,1%) là **vật máy không
  thấy** (không box, không gợi ý): pedestrian 703, car 580, barrier 406, traffic cone 258 phải vẽ thêm.
- Gợi ý từ 0,05 là cách rẻ nhất để bớt sót: lỗi lọt 14,4% → 9,7%, WR +3,4 điểm (vật được nhận gợi ý thay vì vẽ tay), giá
  là tải kiểm tra 51% → 62% (6.949 gợi ý thay vì 2.578). Lưới ô 2×2 thêm nhiều box thừa (xoá 1.495 → 2.484) nên chỉ có
  ích khi đi kèm gợi ý 0,05.
- **Chưa biến thể nào qua ngưỡng lỗi lọt 5 %**: thấp nhất 6,7% (lưới ô + gợi ý 0,05, ngưỡng rủi ro 0,10 / 0,30) với tải
  kiểm tra 76%. Sàn 957 vật (6,1%) là vật detector không thấy ở mọi ngưỡng, chủ yếu 16–64 px; muốn qua 5% phải tăng
  recall vật nhỏ của detector (train ở độ phân giải cao hơn / ảnh cắt) hoặc nhóm chấp nhận tải kiểm tra ~75%.
- Nới ngưỡng lên 0,25 / 0,50 cho tải kiểm tra 37% và WR 71,5% với lỗi lọt +1,8 điểm; đáng cân nhắc nếu nhóm chấp nhận
  duyệt lô lỏng hơn. Mặc định sản phẩm chưa đổi.
- WR tính trên nuImages thấp hơn ước lượng vì nhãn nuImages có nhiều vật nhỏ và vì "chỉnh box" (IoU < 0,7) đếm 1.012 lần.
