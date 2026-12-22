DAM4SAM: model `sam21pp-L`, stride 3, tăng tốc bật; scene: scene-0003, scene-0012, scene-0013, scene-0014, scene-0015, scene-0016, scene-0017, scene-0018, scene-0036, scene-0038, scene-0039, scene-0092, scene-0093, scene-0094, scene-0095, scene-0096, scene-0098, scene-0099, scene-0100, scene-0102.

| Cấu hình | Trên UI | Nhãn đúng | Box sai | Đổi ID | Mất dấu | HOTA | DetA | AssA | MOTA | IDF1 | Thao tác sửa | WR | Giây |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vel+iou | Vận tốc không đổi + IoU | 3778 | 1048 | 336 | 663 | 0.614 | 0.500 | 0.796 | 0.549 | 0.766 | 1822 / 5155 | 64.7% | 33.3 |
| flow+byte | Optical flow + ByteTrack | 4083 | 815 | 222 | 593 | 0.645 | 0.553 | 0.796 | 0.658 | 0.819 | 1543 / 5208 | 70.4% | 268.7 |
| flow+botsort | Optical flow + BoT-SORT | 4107 | 805 | 201 | 601 | 0.645 | 0.551 | 0.798 | 0.659 | 0.821 | 1511 / 5208 | 71.0% | 281.3 |
| flow+botsort+revive | Optical flow + BoT-SORT (màu, nhận lại vật mất dấu) | 4242 | 1029 | 334 | 294 | 0.641 | 0.550 | 0.791 | 0.629 | 0.812 | 1521 / 5215 | 70.8% | 294.5 |
| flow+botsort+reid | Optical flow + BoT-SORT (ReID OSNet) | 4088 | 819 | 219 | 592 | 0.643 | 0.549 | 0.796 | 0.654 | 0.818 | 1537 / 5208 | 70.5% | 719.2 |
| flow+botsort+reid+revive | Optical flow + BoT-SORT (ReID OSNet, nhận lại vật mất dấu) | 4239 | 1047 | 339 | 285 | 0.640 | 0.550 | 0.789 | 0.627 | 0.810 | 1540 / 5215 | 70.5% | 980.2 |
| flow+dam4sam+byte | Optical flow + DAM4SAM | 4243 | 914 | 514 | 385 | 0.628 | 0.543 | 0.771 | 0.615 | 0.805 | 1688 / 5210 | 67.6% | 481.3 |
| dam4sam+byte | DAM4SAM + ByteTrack | 4195 | 992 | 279 | 465 | 0.634 | 0.540 | 0.788 | 0.623 | 0.809 | 1509 / 5206 | 71.0% | 839.4 |
| dam4sam+botsort | DAM4SAM + BoT-SORT | 4219 | 909 | 238 | 480 | 0.645 | 0.549 | 0.802 | 0.650 | 0.821 | 1472 / 5206 | 71.7% | 978.2 |
| dam4sam+botsort+reid | DAM4SAM + BoT-SORT (ReID OSNet) | 4200 | 910 | 258 | 474 | 0.644 | 0.549 | 0.799 | 0.643 | 0.819 | 1485 / 5206 | 71.5% | 1264.8 |

**Khuyến nghị: `flow+byte`** (HOTA 0.645, IDF1 0.819, 268.7 s).
Thêm BoT-SORT vào DAM4SAM: HOTA 0.634 → 0.645, đổi ID 279 → 238 (ngoại hình đổi 145/3505 lần ghép).
ReID OSNet thay histogram màu (`flow+botsort+reid`): HOTA 0.645 → 0.643, IDF1 0.821 → 0.818, đổi ID 201 → 219, mất dấu 601 → 592, WR 0.7099 → 0.7049 (ngoại hình đổi 82/9222 lần ghép).
ReID OSNet thay histogram màu (`dam4sam+botsort+reid`): HOTA 0.645 → 0.644, IDF1 0.821 → 0.819, đổi ID 238 → 258, mất dấu 480 → 474, WR 0.7172 → 0.7148 (ngoại hình đổi 128/3497 lần ghép).
Quy tắc chọn: HOTA cao nhất; chênh dưới 0.01 thì lấy cấu hình đơn giản / nhanh hơn. Chỉ chọn trên dev.
