# Metric sản phẩm 2D — nuImages val 2000 ảnh, detector `yoloe-26l-multidomain-1280.pt` — biến thể `tiles2`

Ngưỡng detector 0.1, giữ box 0.3, gợi ý từ 0.15, tiles 2. Ghi đè: detection.yoloe.tiles=2. Detector 0.135 s / ảnh. Ngưỡng rủi ro của config: medium ≥ 0.17, high ≥ 0.4 (dòng đầu). Định nghĩa: docs/metric-danh-gia.md.

| Ngưỡng medium / high | Box xem (medium+high) | Gợi ý | Tải kiểm tra | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | Nhận gợi ý | Thao tác / vật thật | **WR** | Box sai lọt | Vật sót không nhắc | **Lỗi lọt** | Lệch box lọt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.17 / 0.4 | 6522 / 16204 | 2983 | 49.5% | 1807 | 2484 | 180 | 942 | 611 | 5413 / 15756 | **65.6%** | 382 | 1571 | **12.4%** | 2.1% |
| 0.1 / 0.3 | 10134 / 16204 | 2983 | 68.4% | 1757 | 2716 | 230 | 1206 | 611 | 5909 / 15756 | **62.5%** | 100 | 1571 | **10.6%** | 0.4% |
| 0.25 / 0.5 | 4072 / 16204 | 2983 | 36.8% | 1859 | 2013 | 128 | 586 | 611 | 4586 / 15756 | **70.9%** | 905 | 1571 | **15.7%** | 4.4% |
| 0.35 / 0.6 | 1741 / 16204 | 2983 | 24.6% | 1917 | 1048 | 70 | 206 | 611 | 3241 / 15756 | **79.4%** | 1928 | 1571 | **22.2%** | 6.8% |

Theo lớp (ngưỡng config): vật thật · vẽ thêm · xoá · đổi lớp · chỉnh box · lọt

| Lớp | Vật thật | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | Nhận gợi ý | Lỗi lọt |
|---|---|---|---|---|---|---|---|
| barrier | 2172 | 322 | 445 | 8 | 186 | 139 | 344 |
| bicycle | 470 | 86 | 99 | 7 | 22 | 24 | 89 |
| bus | 229 | 34 | 48 | 12 | 7 | 7 | 32 |
| car | 5500 | 426 | 763 | 62 | 227 | 158 | 523 |
| construction_vehicle | 167 | 42 | 25 | 6 | 17 | 9 | 45 |
| motorcycle | 371 | 56 | 52 | 8 | 16 | 12 | 59 |
| pedestrian | 3915 | 534 | 606 | 6 | 251 | 169 | 550 |
| traffic_cone | 2102 | 177 | 336 | 4 | 186 | 72 | 188 |
| trailer | 61 | 22 | 8 | 7 | 5 | 8 | 19 |
| truck | 769 | 108 | 102 | 60 | 25 | 13 | 104 |

Theo chiều cao box vật thật (px, ngưỡng config): vật sót không nhắc là phần lỗi lọt detector không thấy

| Cao (px) | Vật thật | Vẽ thêm | Vật sót không nhắc | % vật sót không nhắc |
|---|---|---|---|---|
| 0-16 | 352 | 72 | 64 | 18.2% |
| 16-32 | 3612 | 607 | 535 | 14.8% |
| 32-64 | 5562 | 646 | 567 | 10.2% |
| 64-128 | 3964 | 350 | 297 | 7.5% |
| 128+ | 2266 | 132 | 108 | 4.8% |

WR = 1 − (vẽ thêm + xoá + đổi lớp + chỉnh box) / vật thật; nhận gợi ý không tính là thao tác sửa (cột WR_with_accept trong JSON tính cả). Tải kiểm tra = (box medium + high + gợi ý) / (box giữ + gợi ý). Lỗi lọt = (box sai trong nhóm low + vật sót không box / gợi ý nào chạm tới) / vật thật.
