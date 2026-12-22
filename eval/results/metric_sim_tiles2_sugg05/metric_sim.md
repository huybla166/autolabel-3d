# Metric sản phẩm 2D — nuImages val 2000 ảnh, detector `yoloe-26l-multidomain-1280.pt` — biến thể `tiles2_sugg05`

Ngưỡng detector 0.05, giữ box 0.3, gợi ý từ 0.05, tiles 2. Ghi đè: detection.yoloe.tiles=2, detection.score_threshold=0.05, detection.suggest_min_score=0.05. Detector 0.133 s / ảnh. Ngưỡng rủi ro của config: medium ≥ 0.17, high ≥ 0.4 (dòng đầu). Định nghĩa: docs/metric-danh-gia.md.

| Ngưỡng medium / high | Box xem (medium+high) | Gợi ý | Tải kiểm tra | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | Nhận gợi ý | Thao tác / vật thật | **WR** | Box sai lọt | Vật sót không nhắc | **Lỗi lọt** | Lệch box lọt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.17 / 0.4 | 6522 / 16204 | 8824 | 61.3% | 1360 | 2478 | 179 | 952 | 1052 | 4969 / 15756 | **68.5%** | 382 | 957 | **8.5%** | 2.1% |
| 0.1 / 0.3 | 10134 / 16204 | 8824 | 75.8% | 1310 | 2710 | 229 | 1212 | 1052 | 5461 / 15756 | **65.3%** | 100 | 957 | **6.7%** | 0.5% |
| 0.25 / 0.5 | 4072 / 16204 | 8824 | 51.5% | 1411 | 2008 | 127 | 598 | 1053 | 4144 / 15756 | **73.7%** | 904 | 957 | **11.8%** | 4.4% |
| 0.35 / 0.6 | 1741 / 16204 | 8824 | 42.2% | 1466 | 1046 | 70 | 209 | 1055 | 2791 / 15756 | **82.3%** | 1923 | 957 | **18.3%** | 6.8% |

Theo lớp (ngưỡng config): vật thật · vẽ thêm · xoá · đổi lớp · chỉnh box · lọt

| Lớp | Vật thật | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | Nhận gợi ý | Lỗi lọt |
|---|---|---|---|---|---|---|---|
| barrier | 2172 | 241 | 445 | 8 | 188 | 220 | 232 |
| bicycle | 470 | 65 | 97 | 7 | 24 | 43 | 65 |
| bus | 229 | 30 | 48 | 12 | 7 | 11 | 23 |
| car | 5500 | 310 | 761 | 61 | 229 | 273 | 370 |
| construction_vehicle | 167 | 33 | 25 | 6 | 17 | 18 | 33 |
| motorcycle | 371 | 46 | 52 | 8 | 16 | 22 | 36 |
| pedestrian | 3915 | 385 | 604 | 6 | 252 | 316 | 362 |
| traffic_cone | 2102 | 135 | 335 | 4 | 188 | 113 | 137 |
| trailer | 61 | 20 | 8 | 7 | 6 | 10 | 12 |
| truck | 769 | 95 | 103 | 60 | 25 | 26 | 69 |

Theo chiều cao box vật thật (px, ngưỡng config): vật sót không nhắc là phần lỗi lọt detector không thấy

| Cao (px) | Vật thật | Vẽ thêm | Vật sót không nhắc | % vật sót không nhắc |
|---|---|---|---|---|
| 0-16 | 352 | 55 | 39 | 11.1% |
| 16-32 | 3612 | 430 | 299 | 8.3% |
| 32-64 | 5562 | 476 | 352 | 6.3% |
| 64-128 | 3964 | 285 | 194 | 4.9% |
| 128+ | 2266 | 114 | 73 | 3.2% |

WR = 1 − (vẽ thêm + xoá + đổi lớp + chỉnh box) / vật thật; nhận gợi ý không tính là thao tác sửa (cột WR_with_accept trong JSON tính cả). Tải kiểm tra = (box medium + high + gợi ý) / (box giữ + gợi ý). Lỗi lọt = (box sai trong nhóm low + vật sót không box / gợi ý nào chạm tới) / vật thật.
