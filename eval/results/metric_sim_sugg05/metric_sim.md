# Metric sản phẩm 2D — nuImages val 2000 ảnh, detector `yoloe-26l-multidomain-1280.pt` — biến thể `sugg05`

Ngưỡng detector 0.05, giữ box 0.3, gợi ý từ 0.05, tiles 1. Ghi đè: detection.score_threshold=0.05, detection.suggest_min_score=0.05. Detector 0.043 s / ảnh. Ngưỡng rủi ro của config: medium ≥ 0.17, high ≥ 0.4 (dòng đầu). Định nghĩa: docs/metric-danh-gia.md.

| Ngưỡng medium / high | Box xem (medium+high) | Gợi ý | Tải kiểm tra | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | Nhận gợi ý | Thao tác / vật thật | **WR** | Box sai lọt | Vật sót không nhắc | **Lỗi lọt** | Lệch box lọt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.17 / 0.4 | 6093 / 14274 | 6949 | 61.5% | 1801 | 1485 | 193 | 1022 | 1372 | 4501 / 15756 | **71.4%** | 206 | 1316 | **9.7%** | 1.5% |
| 0.1 / 0.3 | 9565 / 14274 | 6949 | 77.8% | 1760 | 1597 | 235 | 1214 | 1371 | 4806 / 15756 | **69.5%** | 52 | 1316 | **8.7%** | 0.2% |
| 0.25 / 0.5 | 3679 / 14274 | 6949 | 50.1% | 1864 | 1261 | 130 | 694 | 1372 | 3949 / 15756 | **74.9%** | 493 | 1316 | **11.5%** | 3.5% |
| 0.35 / 0.6 | 1476 / 14274 | 6949 | 39.7% | 1941 | 681 | 53 | 281 | 1372 | 2956 / 15756 | **81.2%** | 1150 | 1316 | **15.7%** | 6.2% |

Theo lớp (ngưỡng config): vật thật · vẽ thêm · xoá · đổi lớp · chỉnh box · lọt

| Lớp | Vật thật | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | Nhận gợi ý | Lỗi lọt |
|---|---|---|---|---|---|---|---|
| barrier | 2172 | 309 | 277 | 9 | 180 | 277 | 253 |
| bicycle | 470 | 82 | 64 | 4 | 25 | 44 | 79 |
| bus | 229 | 35 | 30 | 16 | 7 | 11 | 25 |
| car | 5500 | 412 | 480 | 67 | 256 | 404 | 364 |
| construction_vehicle | 167 | 37 | 16 | 9 | 18 | 25 | 34 |
| motorcycle | 371 | 55 | 31 | 10 | 17 | 30 | 36 |
| pedestrian | 3915 | 536 | 352 | 4 | 313 | 371 | 471 |
| traffic_cone | 2102 | 206 | 183 | 3 | 180 | 161 | 176 |
| trailer | 61 | 21 | 5 | 4 | 6 | 11 | 12 |
| truck | 769 | 108 | 47 | 67 | 20 | 38 | 72 |

Theo chiều cao box vật thật (px, ngưỡng config): vật sót không nhắc là phần lỗi lọt detector không thấy

| Cao (px) | Vật thật | Vẽ thêm | Vật sót không nhắc | % vật sót không nhắc |
|---|---|---|---|---|
| 0-16 | 352 | 92 | 63 | 17.9% |
| 16-32 | 3612 | 628 | 456 | 12.6% |
| 32-64 | 5562 | 621 | 479 | 8.6% |
| 64-128 | 3964 | 331 | 230 | 5.8% |
| 128+ | 2266 | 129 | 88 | 3.9% |

WR = 1 − (vẽ thêm + xoá + đổi lớp + chỉnh box) / vật thật; nhận gợi ý không tính là thao tác sửa (cột WR_with_accept trong JSON tính cả). Tải kiểm tra = (box medium + high + gợi ý) / (box giữ + gợi ý). Lỗi lọt = (box sai trong nhóm low + vật sót không box / gợi ý nào chạm tới) / vật thật.
