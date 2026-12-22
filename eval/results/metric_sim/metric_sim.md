# Metric sản phẩm 2D — nuImages val 2000 ảnh, detector `yoloe-26l-multidomain-1280.pt`

Ngưỡng detector 0.1, giữ box 0.3, gợi ý từ 0.15, tiles 1. Detector 0.052 s / ảnh. Ngưỡng rủi ro của config: medium ≥ 0.17, high ≥ 0.4 (dòng đầu). Định nghĩa: docs/metric-danh-gia.md.

| Ngưỡng medium / high | Box xem (medium+high) | Gợi ý | Tải kiểm tra | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | Nhận gợi ý | Thao tác / vật thật | **WR** | Box sai lọt | Vật sót không nhắc | **Lỗi lọt** | Lệch box lọt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.17 / 0.4 | 6093 / 14274 | 2578 | 51.4% | 2349 | 1495 | 193 | 1012 | 833 | 5049 / 15756 | **68.0%** | 205 | 2068 | **14.4%** | 1.5% |
| 0.1 / 0.3 | 9565 / 14274 | 2578 | 72.1% | 2307 | 1606 | 235 | 1206 | 833 | 5354 / 15756 | **66.0%** | 52 | 2068 | **13.5%** | 0.2% |
| 0.25 / 0.5 | 3678 / 14274 | 2578 | 37.1% | 2412 | 1271 | 130 | 684 | 833 | 4497 / 15756 | **71.5%** | 492 | 2068 | **16.2%** | 3.5% |
| 0.35 / 0.6 | 1476 / 14274 | 2578 | 24.1% | 2489 | 685 | 53 | 277 | 833 | 3504 / 15756 | **77.8%** | 1155 | 2068 | **20.5%** | 6.1% |

Theo lớp (ngưỡng config): vật thật · vẽ thêm · xoá · đổi lớp · chỉnh box · lọt

| Lớp | Vật thật | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | Nhận gợi ý | Lỗi lọt |
|---|---|---|---|---|---|---|---|
| barrier | 2172 | 406 | 278 | 9 | 180 | 181 | 394 |
| bicycle | 470 | 99 | 64 | 4 | 24 | 26 | 99 |
| bus | 229 | 39 | 31 | 16 | 6 | 8 | 35 |
| car | 5500 | 580 | 486 | 67 | 251 | 242 | 577 |
| construction_vehicle | 167 | 48 | 16 | 9 | 18 | 14 | 46 |
| motorcycle | 371 | 67 | 31 | 10 | 17 | 18 | 61 |
| pedestrian | 3915 | 703 | 353 | 4 | 311 | 205 | 692 |
| traffic_cone | 2102 | 258 | 184 | 3 | 180 | 110 | 242 |
| trailer | 61 | 25 | 5 | 4 | 5 | 7 | 20 |
| truck | 769 | 124 | 47 | 67 | 20 | 22 | 107 |

Theo chiều cao box vật thật (px, ngưỡng config): vật sót không nhắc là phần lỗi lọt detector không thấy

| Cao (px) | Vật thật | Vẽ thêm | Vật sót không nhắc | % vật sót không nhắc |
|---|---|---|---|---|
| 0-16 | 352 | 128 | 111 | 31.5% |
| 16-32 | 3612 | 841 | 754 | 20.9% |
| 32-64 | 5562 | 824 | 732 | 13.2% |
| 64-128 | 3964 | 408 | 345 | 8.7% |
| 128+ | 2266 | 148 | 126 | 5.6% |

WR = 1 − (vẽ thêm + xoá + đổi lớp + chỉnh box) / vật thật; nhận gợi ý không tính là thao tác sửa (cột WR_with_accept trong JSON tính cả). Tải kiểm tra = (box medium + high + gợi ý) / (box giữ + gợi ý). Lỗi lọt = (box sai trong nhóm low + vật sót không box / gợi ý nào chạm tới) / vật thật.
