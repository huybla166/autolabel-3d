# SAM 3.x zero-shot so với YOLOE — nuImages val 1000 ảnh, AP50

| Mô hình | mAP50 | s / ảnh | car | truck | bus | trailer | construction vehicle | pedestrian | bicycle | motorcycle | traffic cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yoloe_v2 | 0.778 | 0.076 | 0.91 | 0.76 | 0.73 | 0.42 | 0.69 | 0.86 | 0.84 | 0.86 | 0.89 | 0.83 |
| yoloe_zero_shot | 0.405 | 0.081 | 0.65 | 0.45 | 0.47 | 0.00 | 0.14 | 0.57 | 0.56 | 0.61 | 0.56 | 0.03 |
| sam3.1_multiplex | chưa có trọng số | |  |  |  |  |  |  |  |  |  |  | 
| sam3 | chưa có trọng số | |  |  |  |  |  |  |  |  |  |  | 
