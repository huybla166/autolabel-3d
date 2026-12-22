DAM4SAM: model `sam21pp-L`, stride 3, tăng tốc bật; scene: scene-0035, scene-0097, scene-0101.

| Cấu hình | Nhãn đúng | Box sai | Đổi ID | Mất dấu | HOTA | DetA | AssA | MOTA | IDF1 | Giây |
|---|---|---|---|---|---|---|---|---|---|---|
| flow+byte | 959 | 197 | 32 | 122 | 0.648 | 0.556 | 0.790 | 0.666 | 0.822 | 82.3 |
| flow+botsort | 962 | 201 | 31 | 114 | 0.647 | 0.551 | 0.798 | 0.649 | 0.819 | 88.8 |
| flow+dam4sam+byte | 959 | 229 | 91 | 93 | 0.622 | 0.536 | 0.755 | 0.606 | 0.790 | 224.1 |
| dam4sam+none | 1005 | 412 | 54 | 4 | 0.599 | 0.510 | 0.745 | 0.488 | 0.764 | 460.9 |
| dam4sam+byte | 965 | 217 | 37 | 112 | 0.636 | 0.546 | 0.776 | 0.632 | 0.815 | 421.6 |
| dam4sam+botsort | 975 | 206 | 31 | 108 | 0.642 | 0.554 | 0.778 | 0.654 | 0.822 | 434.8 |

**Khuyến nghị: `flow+byte`** (HOTA 0.648, IDF1 0.822, 82.3 s).
Ghép DAM4SAM với detection (byte) so với DAM4SAM thuần: HOTA 0.599 → 0.636, box sai 412 → 217, mất dấu 4 → 112.
Thêm BoT-SORT vào DAM4SAM: HOTA 0.636 → 0.642, đổi ID 37 → 31 (ngoại hình đổi 23/626 lần ghép).
Quy tắc chọn: HOTA cao nhất; chênh dưới 0.01 thì lấy cấu hình đơn giản / nhanh hơn. Chỉ chọn trên dev.
