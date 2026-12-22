DAM4SAM: model `sam21pp-L`, stride 3, tăng tốc bật; scene: scene-0003, scene-0012, scene-0013, scene-0014, scene-0015, scene-0016, scene-0017, scene-0018, scene-0036, scene-0038, scene-0039, scene-0092, scene-0093, scene-0094, scene-0095, scene-0096, scene-0098, scene-0099, scene-0100, scene-0102.

| Cấu hình | Nhãn đúng | Box sai | Đổi ID | Mất dấu | HOTA | DetA | AssA | MOTA | IDF1 | Giây |
|---|---|---|---|---|---|---|---|---|---|---|
| flow+byte | 4085 | 815 | 220 | 593 | 0.645 | 0.553 | 0.797 | 0.659 | 0.819 | 487.2 |
| flow+botsort | 4107 | 806 | 203 | 598 | 0.645 | 0.551 | 0.798 | 0.659 | 0.821 | 483.1 |
| dam4sam+botsort | 4213 | 920 | 243 | 474 | 0.644 | 0.548 | 0.803 | 0.648 | 0.820 | 2999.2 |

**Khuyến nghị: `flow+byte`** (HOTA 0.645, IDF1 0.819, 487.2 s).
Quy tắc chọn: HOTA cao nhất; chênh dưới 0.01 thì lấy cấu hình đơn giản / nhanh hơn. Chỉ chọn trên dev.
