# Phân tích lỗi theo lớp của detector 2D (fine-tune toàn mạng), test CAM_FRONT 957 keyframe (2026-10-05)

Chạy từ dump `data/lidar2d_dump.json` (detector + nhãn gốc), ngưỡng giữ 0.30,
khớp IoU ≥ 0.5 cùng lớp. Mỗi vật trong nhãn gốc được xếp vào đúng một ô; mỗi box sai cũng vậy.

## Các lớp yếu

| Lớp | Số vật | Đúng | Sót hẳn | Lệch box (IoU 0.3–0.5) | Nhầm lớp | Có box nhưng score < 0.3 |
|---|---|---|---|---|---|---|
| construction_vehicle | 112 | 19% | 54% | 19% | 4% | 4% |
| trailer | 22 | 32% | 18% | 5% | **36%** (→ truck) | 9% |
| motorcycle | 81 | 60% | 15% | 19% | 2% | 4% |
| bicycle | 134 | 60% | 15% | **15%** (→ pedestrian) | 4% | 6% |
| truck | 543 | 70% | 11% | 5% | **13%** (→ car 62, bus 5, trailer 4) | 1% |

Box sai của lớp yếu: construction_vehicle 63 box sai thì **89% là lệch box** (có vật thật ở đó); motorcycle và bicycle
43–50% box sai là trùng vật bị bỏ qua (khuất > 60%), tức không hẳn sai.

## construction_vehicle: không phải không nhận ra, mà là hộp khác nhau

87 / 112 vật không có box cùng lớp IoU ≥ 0.5. Trong đó:

- 81 vật **có box detector nằm gọn trong box nhãn gốc** (IoA ≥ 0.8): 19 box là construction_vehicle (nhận đúng, hộp
  nhỏ hơn), 39 box traffic_cone, 13 pedestrian, 4 car (vật khác đứng trong vùng công trường).
- Chỉ 5 vật không có box nào chạm tới.
- Vật ở gần (độ sâu trung vị 20 m) và lớn (chiều cao trung vị 251 px); vật sót hẳn vẫn cao 175–253 px.

Nhãn gốc 2D của nuScenes là hộp bao của box 3D chiếu xuống; với xe công trình (cần cẩu, gàu) hộp này rộng hơn hẳn phần
thân xe mà detector học từ nuImages (hộp sát vật). Vậy AP50 0.11 của lớp này đo chủ yếu **quy ước hộp**, không đo khả năng
nhận ra xe. Hệ quả cho các hướng mentor gợi ý:

- Active learning / fine-tune trên nhãn kiểu nuScenes sẽ nâng AP50 lớp này nhanh, vì mô hình học lại quy ước hộp (đúng như
  bản fine-tune toàn mạng đã làm cho car / bus / barrier).
- Trên dữ liệu người dùng (nhãn vẽ theo ảnh), hộp sát vật có khi lại đúng; cần quyết định quy ước hộp của sản phẩm.

## trailer và truck: lỗi lớp giữa các xe lớn

Ma trận nhầm lớp (nhãn gốc → dự đoán): truck → car 62, car → truck 26, bicycle → pedestrian 19, bus → truck 18,
traffic_cone → barrier 12, trailer → truck 7, truck → bus 5, truck → trailer 4. Trailer trên test chỉ có 22 vật nên AP
dao động mạnh; nên báo cáo kèm số vật hoặc đo trên cả 6 camera.

## Gợi ý cho active learning

- Nhắm lớp: ưu tiên frame có box construction_vehicle / trailer / bicycle / motorcycle ở score 0.2–0.7, và frame có cặp box
  truck–car / bus–truck chồng nhau (nhầm lớp).
- Đo theo lớp trên cả 6 camera (25.991 vật) để trailer / construction_vehicle đủ mẫu.
