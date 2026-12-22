# Report đánh giá mô hình — AutoLabel 3D

Cập nhật 2026-10-18 · nhóm P-130 · biểu đồ: notebook [figures.ipynb](figures.ipynb) (matplotlib, hiện ngay trong notebook)

Report gom mọi mô hình đã thử nghiệm, các chỉ số đánh giá và các phương pháp tối ưu cho hai phần:

- **3D**: gán box 3D trên LiDAR.
- **2D**: gán box trên ảnh camera trước.

Mỗi phần có thêm lan truyền nhãn qua video, QA Agent và thời gian suy luận. Số đo so với **nhãn gốc** của nuScenes (chính), nuImages, KITTI, BDD100K và nhãn tay video
phan 1 (chỉ dùng để chấm), đọc từ các file trong `eval/results/`; nguồn của từng bảng ghi ở cuối report. Metric đánh giá
sản phẩm (giảm thao tác cho annotator): [docs/metric-danh-gia.md](../../docs/metric-danh-gia.md).

## Tóm tắt

| Phần | Cấu hình đang dùng | Kết quả trên tập test | Thời gian |
|---|---|---|---|
| Detector 3D (từ 05/10) | BEVFusion + tinh chỉnh theo track | **mAP 0.677 · NDS 0.729** · P 0.87 · R 0.79 (held-out 23 scene, mục 2b) | 0.54 s / keyframe (RTX 3090) |
| Detector 3D (trước 05/10) | Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + tinh chỉnh theo track | mAP 0.668 · NDS 0.713 · P 0.777 · R 0.809 · F1 0.793 (24 scene, mục 2) | 2.56 s / keyframe (RTX 4050) |
| Detector 2D (từ 09/10) | YOLOE-26-L đa miền: fine-tune nuImages + nhãn giả KITTI / dashcam Việt Nam (mục 3c) | **mAP50 0.786** nuImages val (nhãn 2D thật, mAP50-95 0.557) · KITTI val 0.725 · BDD100K (đêm / mưa, chưa train) 0.475 · nuScenes held-out 0.596 (P 0.539 · R 0.782 · F1 0.638; nhãn 2D là box 3D chiếu xuống nên thấp hơn, xem mục 1) | 0.069 s / ảnh (GPU) |
| Detector 2D (trước 09/10) | YOLOE-26-L fine-tune toàn mạng trên nuImages | nuImages val 0.782 · KITTI 0.691 · BDD100K 0.467 · nuScenes held-out 0.589 (P 0.487 · R 0.806 · F1 0.607) | 0.069 s / ảnh (GPU) |
| Lan truyền 2D (14/10) | Optical flow + ByteTrack | HOTA 0.645 · IDF1 0.819 · **bớt 70% việc ở keyframe sau** (WR 70.4%; held-out 20 scene, detector v2, mục 5) | 269 s / 20 scene (flow chạy CPU) |
| Lan truyền 3D | Vận tốc mô hình + giữ track 4 keyframe | P 0.940 · R 0.653 · F1 0.770 | ≈ 0, không chạy mô hình |
| QA Agent 3D | Kiểm chứng box bằng 6 camera | 51% box được tự duyệt, 93% trong số đó đúng; bắt 86% box sai | — |
| Metric sản phẩm 2D (15/10) | Detector v2 + gộp box + QA Agent, người duyệt mô phỏng theo nhãn gốc | **WR 68.0%** · tải kiểm tra 51.4% · lỗi lọt 14.4% (nuImages val 2.000 ảnh, mục 4b; ngưỡng ≥ 50% / ≤ 50% / ≤ 5%); gợi ý từ 0.05: 71.4% / 61.5% / 9.7% | 0.05 s / ảnh |
| SAM 3.1 (16/10, thí nghiệm) | Fine-tune 8.000 frame lớp yếu, trunk đóng băng (4 giờ); và chấm ở miền chưa thấy | nuImages val 1k **0.510 → 0.659** (v2 0.788); BDD đêm **gốc 0.524 > v2 0.347** (fine-tune 0.484) — giữ v2, SAM 3.1 gốc làm nhãn máy cho miền mới (mục 3g) | 3.6 s / ảnh (1 s khi GPU rảnh) |
| 2D → 3D (16/10, thí nghiệm) | Box 2D của v2 trên 6 camera → frustum LiDAR → box 3D (không mô hình 3D) | mAP / NDS held-out **0.254 / 0.245** (BEVFusion + track 0.684 / 0.734; mục 2c) — chỉ làm gợi ý | 0.05 s / ảnh + 0.5 s / keyframe |

**Đọc số 2D thế nào.** Số chính của detector 2D là nuImages val (nhãn 2D vẽ tay). Số trên nuScenes held-out thấp hơn với cùng
mô hình vì nhãn 2D của nuScenes là box 3D chiếu xuống ảnh (rộng hơn box sát vật, gồm cả vật bị che khuất hoàn toàn); nó dùng
để so thứ hạng giữa các bản, không để so trị tuyệt đối với tập khác. Chỗ yếu thật của detector là ảnh đêm / mưa (BDD 0.475)
và đường Việt Nam. Người dùng không cảm nhận mAP mà cảm nhận số thao tác phải làm: metric sản phẩm (WR, tải kiểm tra, lỗi lọt)
ở [docs/metric-danh-gia.md](../../docs/metric-danh-gia.md); đo trên nuImages val: WR 68.0%, tải kiểm tra 51.4%, lỗi lọt 14.4% (mục 4b). Mô hình nền so cùng điều kiện zero-shot ở mục 3f.

So với điểm xuất phát:

- **3D:** mAP tăng từ 0.578 lên 0.668 (+0.090) so với CenterPoint voxel, mô hình đơn tốt nhất trước 05/10. Trên cùng
  tập held-out 23 scene, BEVFusion + track hơn bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track 0.036 mAP (0.641 → 0.677), mục 2b.
- **2D:** mAP50 trên nuImages val tăng từ 0.389 (YOLOE zero-shot) lên 0.786; trên nuScenes held-out từ 0.312 lên 0.596.
  Tham chiếu công bố trên nuImages val, cùng 10 lớp (box AP kiểu COCO = mAP50-95, bộ chấm MMDetection): Mask R-CNN R50 47.8,
  Cascade Mask R-CNN 52.8, HTC X101 57.3; v2 đạt 55.7 theo bộ chấm Ultralytics (bỏ box < 4 px), nên chỉ so gần đúng.
- **2D với ít nhãn (mục 3b, thêm 07/10):** chọn 8,000 frame nhắm lớp yếu (12% nuImages) rồi fine-tune đạt mAP50 0.770
  trên nuImages val so với 0.782 khi dùng cả 65,597 frame, và hơn ở trailer (0.482 so với 0.385); hơn chọn ngẫu nhiên
  cùng số frame 4.6 điểm mAP50 (trung bình 2 seed).
- **Lan truyền 2D (mục 5, đo lại 14/10):** optical flow + ByteTrack so với vận tốc + IoU: HOTA 0.614 → 0.645, thao tác
  sửa ở các keyframe sau −15%; người chỉ phải động tay vào khoảng 30% số vật đã duyệt (WR 70.4%).

## Mô hình và kỹ thuật đang dùng (cập nhật 16/10)

Mỗi dòng là một thành phần đang chạy trong sản phẩm: mô hình gốc, các kỹ thuật đã áp lên nó và số đo chính. Chi tiết ở
mục ghi cuối dòng.

| Thành phần | Mô hình | Kỹ thuật đã dùng | Kết quả chính | Mục |
|---|---|---|---|---|
| Phát hiện vật 2D (mặc định "v2") | YOLOE-26-L (Ultralytics), ảnh 1280 px | (1) Fine-tune toàn mạng trên nuImages, 10 lớp. (2) **Lặp mẫu frame khó**: 8.000 frame nuImages chọn bằng mô phỏng active learning (chiến lược "nhắm lớp yếu", mục 3b) được train thêm một lượt; vì (1) đã học cả tập nên đây là oversampling, không phải active learning. (3) **Self-training**: nhãn giả điểm ≥ 0,5 trên KITTI train và 1.201 frame dashcam đêm Việt Nam, không dùng nhãn thật của hai bộ này. (4) Tăng cường mạnh: `scale 0.9`, `hsv_v 0.6`, `translate 0.2` | mAP50 nuImages val 0.786 (mAP50-95 0.557); KITTI 0.725; BDD100K (chưa train) 0.475; held-out nuScenes 0.596 (nhãn 2D = box 3D chiếu xuống) | 3, 3b, 3c |
| Gộp box 3D vào nhãn 2D (dữ liệu có LiDAR) | Không thêm mô hình | Chiếu box 3D xuống ảnh, ghép với box 2D khi IoU ≥ 0.4, toạ độ lấy trung bình hai nguồn. Box chỉ camera thấy bị hạ điểm ×0.5 (×0.3 nếu không có điểm LiDAR), trừ khi điểm detector ≥ 0.8 | CAM_FRONT mAP50 0.589 → 0.700, box phải sửa 7.023 → 3.504 | ③ |
| Box gợi ý dưới ngưỡng | Dùng lại detector 2D | Box điểm 0.15–0.30 không bị bỏ mà hiện nét chấm; người duyệt bấm để nhận | Recall video Việt Nam 85.1% → 88.6%, khoảng 1 gợi ý / ảnh | 3d |
| Phát hiện vật 3D | BEVFusion (LiDAR + 6 camera, trọng số MMDetection3D có sẵn); thiếu camera thì TransFusion-L | **Tinh chỉnh theo track** không cần train: nối box qua keyframe bằng khớp tham lam theo vị trí dự đoán từ vận tốc (ngưỡng theo lớp của CenterPoint), chờ tối đa 8 keyframe; kích thước lấy trung vị track; vận tốc tính lại từ vị trí; lật hướng 180° theo đa số track; trộn điểm box với điểm track; nội suy keyframe bị hụt | mAP / NDS held-out 0.677 / 0.729 | 2, 2b |
| QA Agent 2D | Không thêm mô hình | Chấm rủi ro từng box theo công thức có trọng số (độ tự tin, LiDAR, thời gian, hình học); box có mã lỗi luôn phải xem tay; box rủi ro thấp duyệt theo lô | AUC xếp box sai 0.916; nhóm duyệt lô sai 8.9% | 4 |
| QA Agent 3D | Dùng lại detector 2D | Chiếu box 3D lên 6 camera, chọn camera nhìn rõ nhất, ghép với box 2D (Hungarian, IoU ≥ 0.4) rồi kết luận đúng / lệch / sai lớp / nghi báo nhầm | 51% box tự duyệt, 93% trong đó đúng; bắt 86% box sai | 4 |
| Kiểm tra cuối bằng VLM (tuỳ chọn, mặc định tắt) | Qwen3-VL-8B | Tìm đốm đèn chói không nằm trong box nào, cắt vùng quanh đốm và hỏi VLM vị trí xe; box trả về thành đề xuất chờ duyệt | Xe ngược chiều bị lóa đèn: 7/22 → 13/22, 0 box sai; 1.1 s / frame, 17.8 GB VRAM | 3d |
| Lan truyền nhãn 2D | Optical flow OpenCV DIS + ByteTrack; tuỳ chọn DAM4SAM (SAM 2.1) + BoT-SORT | Dự đoán vị trí bằng flow hoặc mask SAM, ghép hai lượt theo điểm, chỉ ghi box detector đã ghép. Đã thử và không dùng: ReID OSNet, nhận lại vật mất dấu bằng ngoại hình (5.7) | HOTA 0.645; bớt 70.4% việc ở keyframe sau | 5 |
| Lan truyền nhãn 3D | Không thêm mô hình | Dời box theo vận tốc mô hình + chuyển động xe ghi hình, ghép theo khoảng cách tâm, giữ track 4 keyframe khi mất dấu | P 0.940, R 0.653 | 6 |
| Chọn vật bằng một cú bấm | SAM 2.1 Hiera-Tiny xuất ONNX | Encoder / decoder tách riêng, nhớ embedding của ảnh (theo cách của AnyLabeling); máy không có mô hình thì dùng GrabCut | ~2 s lần bấm đầu mỗi ảnh, 0.1–0.2 s các lần sau (CPU) | ⑤ |
| Làm mờ mặt và biển số | Biển số: open-image-models (YOLOv9 ONNX); mặt: YOLOE prompt "human face" | Biển số chạy trên ảnh và 4 ô cắt chồng nhau để bắt biển ở xa; làm mờ thêm vùng đầu của mỗi người; lỗi thì không gửi ảnh gốc | 0.099 s / ảnh trên GPU | — |
| Hiệu chuẩn LiDAR – camera (dữ liệu tải rời) | Không thêm mô hình | Căn mép độ sâu LiDAR với cạnh ảnh (Levinson & Thrun 2013), tối ưu 3 góc xoay bằng Nelder-Mead | Lệch 2–3° kéo về 0.4–0.65° | 8b |
| Hàng đợi duyệt | Không thêm mô hình | Lựa chọn "Khó nhất trước": frame có box rủi ro cao nhất lên đầu (mặc định theo thứ tự) | — | ⑤ |

## Luồng hệ thống: mặc định và tuỳ chọn (bản 03/10; mô hình hiện tại xem bảng ngay trên)

```
Dữ liệu vào (video / bộ ảnh / nuScenes / KITTI)
   │  cắt frame: keyframe 2 Hz + ảnh giữa 10–12 Hz (sweep)
   ▼
① Detector 2D ── YOLOE-26-L fine-tune, 1280 px, giữ box score ≥ 0.30
   │                                   ┌─ ② Detector 3D (dự án có LiDAR): 4 mô hình LiDAR → gộp → tinh chỉnh theo track
   ▼                                   ▼
③ Gộp 2D + 3D ── box 3D chiếu xuống ảnh; box chỉ camera thấy bị hạ điểm ×0.5 (×0.3 nếu không có điểm LiDAR)
   ▼
④ QA Agent ── confidence · LiDAR · temporal (so với sweep t−2…t+2) · hình học → rủi ro low / medium / high
   │           + đề xuất RECOVERED_BY_TRACK (nét đứt) khi người đã xác nhận / vẽ vật ở sweep hai bên
   ▼
⑤ Người duyệt ── review by exception: xem box medium / high, duyệt theo lô box low, thêm box (vẽ hoặc bấm ✨ Chọn vật)
   ▼
⑥ Lan truyền ── nhãn đã duyệt sang các keyframe sau: optical flow dự đoán + ByteTrack ghép với box YOLO
   ▼
⑦ Xuất COCO / nuScenes / KITTI (chỉ frame đã duyệt) · Metrics · TrackEval
```

| Bước | Mặc định (đang chạy) | Tuỳ chọn (có sẵn, đang tắt hoặc người dùng tự chọn) | Vì sao chọn mặc định này |
|---|---|---|---|
| ① Detector 2D | YOLOE-26-L đa miền (fine-tune nuImages + nhãn giả KITTI / dashcam, mục 3c), 1280 px, ngưỡng giữ 0.30 | YOLOE zero-shot (open-vocab, đổi được lớp bằng chữ), YOLO26, YOLO-World, Grounding DINO, Florence-2, gộp nhiều model; chạy 1920 px; lưới ô 2×2 (`yoloe.tiles`); lật ngang (`tta_flip`) | Fine-tune toàn mạng: mAP50 0.312 → 0.589 (linear probe 0.366). 1920 kém hơn (0.344, đo với linear probe). Lưới ô bắt thêm vật nhỏ nhưng box sai +60% (`improve.md`) |
| ② Detector 3D | Gộp CenterPoint voxel + pillar + SSN + PointPillars, tinh chỉnh theo track | Một mô hình đơn; thêm lật trục (TTA, chậm ~4 lần); mô hình camera FCOS3D / PGD | mAP 0.578 (mô hình đơn tốt nhất) → 0.668 |
| ③ Gộp 2D + 3D | Bật; ghép khi IoU ≥ 0.4; box chỉ camera thấy ×0.5 | Tắt gộp; không hạ điểm khi box không có điểm LiDAR (`no_lidar_scale`) | Gộp: việc phải sửa 6990 → 3748. Không hạ điểm: box sai gấp đôi |
| ④ QA temporal | So box keyframe với 4 sweep trực tiếp; đề xuất vật sót (sweep ≥ 0.35) và vật thấy mờ (≥ 0.20, hai bên đều thấy) | Optical flow cho so khớp (`flow`); tính lại score theo sweep (`rescore: mean / linked`); mang nhãn frame trước bằng tracker (`carry_prev`) | Flow / rescore làm lỗi lọt qua duyệt lô tăng. Thấy mờ: bù 108 vật sót thay vì 35 trên held-out, đổi lại 88% đề xuất sai |
| ⑤ Thêm box | Vẽ box, hoặc ✨ Chọn vật bằng SAM 2.1 ONNX (chạy CPU) | SAM 2.1 PyTorch (GPU); GrabCut khi chưa tải model | ONNX không cần GPU: ~2 s lần đầu mỗi ảnh, ~0.1 s các lần bấm sau |
| ⑥ Lan truyền 2D: dự đoán | **Optical flow** ở mọi ảnh (luồng "Nhanh") | **DAM4SAM** (luồng "Chính xác", người dùng chọn trên UI, cần GPU); vận tốc không đổi; lai flow + DAM4SAM | Flow: +14% nhãn đúng so với vận tốc. DAM4SAM hơn flow 0.010 HOTA nhưng chậm 3,4 lần |
| ⑥ Lan truyền 2D: ghép | **ByteTrack** (hai lượt theo score) | BoT-SORT (đi kèm luồng DAM4SAM); OC-SORT (OCR / ORU / OCM); IoU một lượt; không ghép | ByteTrack: box sai −10%. BoT-SORT / OC-SORT không đổi gì đáng kể khi đã có flow |
| ⑥ Lan truyền 3D | Vận tốc của mô hình + ego pose, giữ track 4 keyframe | OC-SORT cho 3D | Giữ 4 keyframe: nhãn đúng +1.6% |
| Nhiều người dùng | Tắt (một người, không đăng nhập) | `AUTH_REQUIRED=1`: tài khoản, link mời, vai trò, chia việc, khoá frame | Giữ cách chạy demo một lệnh |

Hai luồng lan truyền 2D nên dùng trên giao diện (held-out 20 scene, detector v2, đo 14/10; đủ 6 lựa chọn ở mục 5):

| Luồng | Dự đoán | Ghép | HOTA | IDF1 | Vật thiếu nhãn | Thao tác sửa / vật | WR | Thời gian |
|---|---|---|---|---|---|---|---|---|
| Nhanh (mặc định) | optical flow | ByteTrack | 0.645 | 0.819 | 747 | 1543 / 5208 | 70.4% | ×1, CPU |
| Chính xác | DAM4SAM (SAM 2.1, stride 3) | BoT-SORT | 0.645 | 0.821 | 690 | 1472 / 5206 | 71.7% | ×3.6, GPU |

Trong cả hai luồng, YOLO không tham gia bước dự đoán: nó đã chạy từ bước ① và tracker chỉ đọc box của nó để ghép. Box
ghi ra ở keyframe sau là box YOLO mang ID và lớp của vật đã duyệt.

### Mô tả chi tiết từng bước

**Bài toán và cách tiếp cận.** Xe tự lái cần dữ liệu đã gán nhãn: mỗi ảnh camera và mỗi lần quét LiDAR phải có hộp (box) bao từng
xe, người, cọc tiêu… kèm tên lớp. Gán tay rất tốn công. AutoLabel 3D để máy gán trước, tự chấm xem box nào đáng ngờ,
rồi người chỉ xem lại những box đáng ngờ đó ("review by exception") thay vì xem tất cả.

**Thuật ngữ.**

| Thuật ngữ | Nghĩa |
|---|---|
| Box 2D / box 3D | Hình chữ nhật trên ảnh / hình hộp trong không gian (có vị trí, kích thước, hướng) bao một vật |
| LiDAR | Cảm biến quét laser quanh xe, cho ra đám mây điểm 3D; biết chính xác khoảng cách nhưng thưa dần ở xa |
| Keyframe, sweep | Dữ liệu được ghi ~12 lần / giây. Keyframe là các thời điểm cách nhau 0,5 giây được chọn để gán nhãn; sweep là các ảnh ở giữa, không gán nhãn nhưng dùng làm bằng chứng |
| Score | Độ tự tin của mô hình với một box, từ 0 đến 1 |
| IoU | Mức chồng lấn của hai box (0 = rời nhau, 1 = trùng khít); dùng để quyết định hai box có phải cùng một vật |
| Nhãn gốc (GT) | Nhãn do người của nuScenes gán, dùng làm đáp án để chấm |

**① Detector 2D — tìm vật trên ảnh.** Một mô hình nhận diện (YOLOE-26-L) nhìn từng ảnh và vẽ box quanh vật thuộc 10
lớp của nuScenes. Mô hình gốc được huấn luyện thêm ("fine-tune") trên bộ ảnh đường phố nuImages để quen với cảnh lái
xe. Nó chạy trên cả keyframe lẫn 4 sweep quanh mỗi keyframe. Mọi box score ≥ 0.10 được lưu lại, nhưng chỉ box ≥ 0.30
mới thành nhãn: ngưỡng thấp hơn thì bắt được nhiều vật hơn nhưng người phải xoá nhiều box sai hơn.

**② Detector 3D — tìm vật trong đám mây điểm, rồi gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel.** Chỉ chạy khi dữ liệu có LiDAR.

- *Vì sao 4 mô hình.* Mỗi mô hình 3D (CenterPoint voxel, CenterPoint pillar, SSN, PointPillars) chia không gian và học
  theo cách khác nhau nên sai ở những chỗ khác nhau: cái giỏi xe lớn, cái giỏi vật nhỏ. Hỏi cả bốn rồi lấy ý kiến chung
  thì chính xác hơn hỏi một.
- *Gộp thế nào.* Với mỗi keyframe, các box cùng lớp của bốn mô hình có tâm cách nhau dưới một bán kính (xe con 1 m,
  người 0,5 m, cọc tiêu 0,4 m…) được coi là cùng một vật; mỗi mô hình góp tối đa một box. Box gộp lấy vị trí, kích
  thước, hướng, vận tốc là trung bình có trọng số theo score. Score mới = score trung bình × tỉ lệ mô hình đồng ý: vật
  cả 4 mô hình cùng thấy giữ nguyên score, vật chỉ 1 mô hình thấy còn 1/4, nên box "một mình một ý" tự tụt xuống dưới.
- *Tinh chỉnh theo track.* Một vật thật không đổi kích thước hay quay ngoắt 180° giữa hai keyframe. Nên các box của cùng
  một vật qua các keyframe được nối thành chuỗi (track), rồi: kích thước lấy trung vị cả chuỗi; hướng bị ngược đầu đuôi
  thì lật lại theo đa số; vận tốc tính lại từ quãng đường thật; keyframe bị hụt box ở giữa chuỗi thì nội suy thêm.
- *Kết quả.* mAP (độ chính xác trung bình, thang 0–1) từ 0.578 của mô hình đơn tốt nhất lên 0.668, không phải huấn luyện
  thêm gì. Giá phải trả là thời gian: chạy bốn mô hình thay vì một.

**③ Gộp 2D + 3D — dùng LiDAR để sửa nhãn trên ảnh.** Box 3D được chiếu xuống ảnh camera thành box 2D. Box của camera
trùng với box chiếu (IoU ≥ 0.4, cùng lớp) thì lấy box chiếu và score cao hơn trong hai. Box chỉ camera thấy, LiDAR không
xác nhận, bị nhân score với 0.5, nên phần lớn rơi xuống dưới ngưỡng giữ. Lý do: LiDAR đo được khoảng cách thật nên ít
"tưởng tượng" ra vật hơn camera. Trên tập test, số box người phải sửa (thừa + sót) giảm từ 6990 xuống 3748.

Đo lại ngày 04/10 với detector fine-tune toàn mạng, trên **cả 6 camera** của tập test (5742 ảnh, 25991 vật). Từ ngày
này box chỉ camera thấy mà không có điểm LiDAR nào trong box bị nhân 0.3 thay vì 0.5 (95% box loại này không khớp nhãn
gốc):

| Cấu hình | mAP50 | P | R | F1 | Box thừa | Vật sót | Phải sửa |
|---|---|---|---|---|---|---|---|
| Chỉ detector ảnh | 0.560 | 0.534 | 0.763 | 0.628 | 17262 | 6170 | 23432 |
| Gộp box 3D, mọi box chỉ camera x0.5 (trước 04/10) | 0.671 | 0.628 | 0.818 | 0.710 | 12612 | 4736 | 17348 |
| **Gộp box 3D, box 0 điểm LiDAR x0.3 (mặc định mới)** | **0.672** | **0.672** | 0.812 | **0.735** | 10287 | 4897 | **15184 (−35%)** |

Gộp có lợi ở cả 6 camera (mAP50 +0.08 đến +0.14). Riêng CAM_FRONT: mAP50 0.589 → 0.700, phải sửa 7023 → 3504. Bảng từng
camera: `eval/results/lidar2d.md`.

**④ QA Agent — máy tự chấm box nào đáng ngờ.** Mỗi box đi qua bốn nhóm kiểm tra; mỗi kiểm tra không đạt sinh một mã
lỗi kèm lời giải thích cho người duyệt:

| Nhóm | Hỏi gì | Mã lỗi |
|---|---|---|
| Độ tự tin | Score có thấp không? Mô hình có phân vân giữa hai lớp không? | `LOW_CONFIDENCE`, `CLASS_CONFLICT` |
| LiDAR | Trong box có điểm LiDAR không? Kích thước box có hợp với khoảng cách đo được không? | `NO_LIDAR_SUPPORT`, `SIZE_DEPTH_MISMATCH` |
| Thời gian | Vật có xuất hiện lại ở các sweep ngay trước và sau không, hay chỉ loé lên một ảnh? | `FLICKER`, `RECOVERED_BY_TRACK` |
| Hình học | Box có to bất thường, hay tỉ lệ rộng / cao lạ so với lớp không? | `BOX_TOO_LARGE`, `ASPECT_RATIO_ABNORMAL` |

Bốn nhóm được cộng có trọng số thành một điểm rủi ro 0–1, chia ba mức: **low** (xanh, < 0.17), **medium** (vàng),
**high** (đỏ, ≥ 0.40; ngưỡng dò lại ngày 04/10, xem mục 4). Box có bất kỳ mã lỗi nào thì không bao giờ được xếp low. `RECOVERED_BY_TRACK` là trường hợp
ngược: detector bỏ sót (hoặc thấy quá mờ) ở keyframe nhưng các sweep hai bên đều thấy, nên máy đề xuất một box nét đứt
để người xác nhận.

**⑤ Người duyệt.** Hàng đợi theo thứ tự frame; chọn "Khó nhất trước" để đưa frame có box rủi ro cao nhất lên đầu. Trong mỗi frame, người duyệt xem box đỏ và vàng (giữ, xoá, đổi
lớp, sửa box), rồi bấm một nút để duyệt cả nhóm box xanh. Vật máy sót thì vẽ box, hoặc bấm ✨ Chọn vật rồi bấm vào vật:
mô hình SAM 2.1 tự tách vật ra và tạo box. Frame chỉ được duyệt khi không còn box nào chưa xử lý.

**⑥ Lan truyền nhãn — không phải duyệt lại cùng một vật ở mọi frame.** Một chiếc xe có mặt liên tục vài giây, tức hàng
chục keyframe. Sau khi người duyệt một keyframe, tracker mang từng nhãn sang các keyframe sau, qua hai bước lặp lại ở
mỗi ảnh:

- *Dự đoán:* vật này ở ảnh kế tiếp nằm đâu? Mặc định dùng **optical flow**: tính mỗi điểm ảnh dịch đi bao nhiêu giữa
  hai ảnh liên tiếp rồi dời box theo. Tuỳ chọn **DAM4SAM**: mô hình SAM 2.1 nhớ hình dạng vật và tô lại vật ở ảnh mới.
- *Ghép:* box dự đoán ứng với box nào detector vừa thấy ở ảnh đó? Mặc định dùng **ByteTrack**: ghép với box score cao
  trước, box score thấp chỉ dùng cho vật chưa ghép được, để box mờ không "cướp" mất vật rõ.

Nhãn lan truyền mang tag ↦ và một độ tin cậy riêng; vật không ghép được trong 6 ảnh liên tiếp thì ngừng theo dõi. Vật
người đã xoá cũng được nhớ để tự xoá ở frame sau. Với 3D, vật được dời theo vận tốc mô hình đã đo và chuyển động của
chính xe thu dữ liệu.

**⑦ Xuất và đo.** Chỉ frame người đã duyệt mới được xuất (COCO, nuScenes, KITTI), kèm nhật ký mọi lần sửa. Từ nhật ký,
hệ thống tính tỉ lệ nhãn máy phải sửa và thời gian duyệt mỗi frame, tức các số nói lên máy đã đỡ được bao nhiêu công.

## 1. Giao thức đánh giá và định nghĩa chỉ số

**Tách dữ liệu để tránh overfit.** Cách làm được chọn trên **dev**, gồm 3 scene demo của UI (scene-0035, 0097, 0101;
119 keyframe). Số liệu báo cáo lấy trên **test**, gồm các scene val khác của nuScenes trainval chưa dùng để chọn gì:

| Tập test | Số scene | Số keyframe |
|---|---|---|
| Detector 3D | 24 | 957 |
| Detector 2D | 24 | 957 (CAM_FRONT) |
| Lan truyền 2D, P/R/F1 của 3D | 20 | 795 |

Tham số lấy theo mặc định của bài báo gốc, không dò trên nhãn gốc.

| Chỉ số | Ý nghĩa |
|---|---|
| **mAP** (3D) | AP trung bình 10 lớp, chuẩn nuScenes: ghép box theo khoảng cách tâm trên mặt phẳng BEV, lấy trung bình ở 4 ngưỡng 0.5 / 1 / 2 / 4 m |
| **NDS** (3D) | nuScenes Detection Score = ½·mAP + ½·trung bình của (1 − sai số) qua 5 sai số TP: vị trí, kích thước, hướng, vận tốc, thuộc tính |
| **mATE / mASE / mAOE / mAVE** | Sai số trung bình của box đúng: vị trí (m), kích thước (1 − IoU sau khi căn tâm và hướng), hướng (rad), vận tốc (m/s). Thấp hơn là tốt |
| **mAP50 / mAP70** (2D) | AP trung bình các lớp, box tính là đúng khi IoU ≥ 0.5 (hoặc 0.7). Nhãn 2D là hình chiếu của box 3D gốc |
| **Precision (P)** | Box đúng / box ghi ra |
| **Recall (R)** | Box đúng / số vật trong nhãn gốc |
| **F1** | 2·P·R / (P + R) |
| P/R/F1 của 3D | Cùng lớp, tâm BEV ≤ 2 m, score ≥ 0.3; chỉ tính vật có ít nhất 1 điểm LiDAR/radar và nằm trong tầm theo lớp như nuScenes (xe 50 m, người / xe 2 bánh 40 m, cone / barrier 30 m) |
| P/R/F1 của 2D | IoU ≥ 0.5, ngưỡng giữ box của sản phẩm (0.30) |
| **Lan truyền nhãn** | Nhãn gốc ở keyframe 0, 5, 10… đóng vai nhãn người đã duyệt, lan truyền tiếp tối đa 10 keyframe |
| Đúng / sai / đổi ID / thiếu | Đúng: box ghi ra nằm trên đúng vật. Sai: box không trùng vật nào. Đổi ID: box nhảy sang vật khác. Thiếu: vật còn trong ảnh nhưng không có box |
| **Điểm lan truyền** | Đúng − sai − 2 × đổi ID. Đổi ID bị phạt gấp đôi vì box mang lớp và kích thước của vật cũ, người duyệt khó phát hiện |
| **HOTA / AssA / IDF1 / MOTA** | Chỉ số theo dõi đối tượng của TrackEval. HOTA cân bằng phát hiện đúng (DetA) và giữ đúng ID (AssA); IDF1 = F1 của việc gán đúng ID; MOTA = 1 − (box thừa + box thiếu + đổi ID) / số vật |
| **Thao tác sửa / WR** | Thao tác sửa = box sai phải xoá + box nhảy sang vật khác phải sửa + vật còn trong ảnh mà không có nhãn phải vẽ. WR (tỉ lệ giảm khối lượng việc) = 1 − thao tác sửa / số vật; gán tay = 0% |
| **Thời gian** | GPU = laptop RTX 4050 (mục 5: RTX 3090, giới hạn 45% VRAM); CPU = 2 luồng x86. Thời gian 3D tính cả nạp dữ liệu |

## 2. Detector 3D

Tất cả là trọng số MMDetection3D có sẵn, không train lại và không dùng TTA. Mục này là các mô hình dùng tới 04/10;
BEVFusion, TransFusion-L và các biến thể gộp so với những mô hình này ở mục 2b.

Biểu đồ: [mAP và NDS của mô hình 3D](figures.ipynb) (mục 1 trong notebook).

| Mô hình | Cảm biến | mAP | NDS | mATE (m) | mASE | mAOE (rad) | mAVE (m/s) | P | R | F1 | F1 tốt nhất (ngưỡng) | s / keyframe | VRAM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FCOS3D | camera | 0.336 | 0.421 | 0.682 | 0.231 | 0.451 | 1.725 | 0.823 | 0.440 | 0.573 | 0.573 (0.3) | 2.72 | 0.55 GB |
| PGD | camera | 0.399 | 0.458 | 0.599 | 0.247 | 0.375 | 1.288 | 0.995 | 0.012 | 0.024 | 0.660 (0.1) | 2.71 | 0.56 GB |
| SSN | LiDAR | 0.441 | 0.568 | 0.325 | 0.260 | 0.346 | 0.332 | 0.787 | 0.497 | 0.609 | 0.609 (0.3) | 0.59 | 0.57 GB |
| PointPillars | LiDAR | 0.473 | 0.559 | 0.389 | 0.265 | 0.559 | 0.299 | 0.752 | 0.623 | 0.681 | 0.681 (0.3) | 0.85 | 1.74 GB |
| CenterPoint pillar | LiDAR | 0.528 | 0.610 | 0.292 | 0.258 | 0.369 | 0.360 | 0.560 | 0.845 | 0.673 | 0.749 (0.5) | 0.41 | 0.48 GB |
| CenterPoint voxel | LiDAR | 0.578 | 0.655 | 0.257 | 0.237 | 0.286 | 0.368 | 0.625 | 0.866 | 0.726 | 0.777 (0.5) | 0.62 | 0.50 GB |
| CenterPoint voxel + track | LiDAR | 0.616 | 0.689 | 0.256 | 0.219 | 0.212 | 0.325 | 0.620 | 0.894 | 0.733 | 0.789 (0.5) | 0.63 | 0.50 GB |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel | LiDAR | 0.637 | 0.690 | 0.232 | 0.242 | 0.274 | 0.288 | 0.783 | 0.788 | 0.785 | 0.785 (0.3) | 2.55 | — |
| **Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track (mặc định tới 04/10)** | LiDAR | **0.668** | **0.713** | 0.229 | 0.237 | 0.220 | **0.268** | 0.777 | 0.809 | **0.793** | 0.793 (0.3) | 2.56 | — |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + 2 camera + track | cả hai | 0.662 | 0.711 | 0.236 | 0.234 | **0.207** | 0.277 | 0.876 | 0.671 | 0.760 | 0.760 (0.3) | 8.01 | — |

Cách đọc bảng:

- **mAP, NDS và sai số** đo trên 24 scene test.
- **P / R / F1** đo ở score ≥ 0.3 trên 20 scene test (17251 vật, 795 keyframe). Cột "F1 tốt nhất" là F1 cao nhất trong 4
  ngưỡng 0.05 / 0.1 / 0.3 / 0.5. Vì ngưỡng đó được chọn ngay trên tập test, cột này chỉ để tham khảo.
- **Thời gian** đo trên RTX 4050 với 1076 keyframe. Ensemble là tổng thời gian chạy 4 mô hình cộng bước gộp và track
  (khoảng 0.085 s trên CPU).

Nhận xét:

- **CenterPoint voxel là mô hình đơn tốt nhất** ở mọi chỉ số, trừ tốc độ.
- **Mô hình camera kém xa LiDAR:** mAP 0.34–0.40, sai số vận tốc 1.3–1.7 m/s so với khoảng 0.3 m/s.
- **PGD cho điểm rất thấp:** ở score ≥ 0.3 gần như không ra box (recall 0.012). Mô hình này chỉ dùng được với ngưỡng
  khoảng 0.1.
- **Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel** làm precision tăng mạnh (0.625 → 0.783) vì box phải được nhiều mô hình đồng ý. Tinh chỉnh theo
  track bù lại recall (0.788 → 0.809) và giảm sai số hướng (0.274 → 0.220 rad).
- **Thêm 2 mô hình camera** tăng precision nhưng giảm mạnh recall, mAP giảm từ 0.668 xuống 0.662, và chậm gấp 3 lần.

Biểu đồ: [Đánh đổi tốc độ – độ chính xác](figures.ipynb) (mục 2 trong notebook).

Biểu đồ: [Precision / Recall / F1 3D](figures.ipynb) (mục 3 trong notebook).

**AP từng lớp** (test 24 scene):

| Mô hình | car | truck | bus | trailer | constr. vehicle | pedestrian | motorcycle | bicycle | traffic cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|
| FCOS3D | 0.486 | 0.244 | 0.444 | 0.119 | 0.165 | 0.439 | 0.268 | 0.256 | 0.631 | 0.310 |
| PGD | 0.535 | 0.298 | 0.439 | 0.376 | 0.215 | 0.460 | 0.332 | 0.316 | 0.675 | 0.342 |
| SSN | 0.821 | 0.434 | 0.680 | 0.386 | 0.249 | 0.711 | 0.085 | 0.248 | 0.408 | 0.386 |
| PointPillars | 0.826 | 0.357 | 0.538 | 0.629 | 0.202 | 0.771 | 0.124 | 0.308 | 0.573 | 0.401 |
| CenterPoint pillar | 0.851 | 0.516 | 0.682 | 0.508 | 0.278 | 0.840 | 0.269 | 0.240 | 0.686 | 0.414 |
| CenterPoint voxel | 0.858 | 0.501 | 0.707 | 0.319 | 0.318 | 0.882 | 0.496 | 0.435 | 0.803 | 0.458 |
| CenterPoint voxel + track | 0.869 | 0.548 | 0.727 | 0.361 | 0.398 | 0.895 | 0.579 | 0.510 | 0.813 | 0.464 |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel | 0.878 | 0.547 | 0.780 | 0.554 | 0.439 | 0.891 | 0.479 | 0.502 | 0.803 | 0.498 |
| **Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track (mặc định)** | **0.886** | **0.587** | 0.803 | **0.620** | **0.473** | 0.900 | 0.555 | 0.561 | 0.802 | 0.495 |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + 2 camera + track | 0.886 | 0.572 | **0.812** | 0.470 | 0.468 | **0.903** | **0.593** | **0.582** | **0.834** | **0.503** |

Biểu đồ: [AP từng lớp 3D](figures.ipynb) (mục 4 trong notebook).

**Precision / recall từng lớp ở score ≥ 0.3** (test 20 scene):

| | car | truck | bus | trailer | constr. vehicle | pedestrian | motorcycle | bicycle | traffic cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|
| P · CenterPoint voxel | 0.82 | 0.55 | 0.77 | 0.13 | 0.34 | 0.67 | 0.12 | 0.29 | 0.65 | 0.45 |
| R · CenterPoint voxel | 0.89 | 0.72 | 0.86 | 1.00 | 0.60 | 0.92 | 0.66 | 0.58 | 0.89 | 0.84 |
| P · mặc định | 0.85 | 0.70 | 0.91 | 0.36 | 0.80 | 0.84 | 0.61 | 0.94 | 0.83 | 0.53 |
| R · mặc định | 0.90 | 0.75 | 0.94 | 1.00 | 0.49 | 0.85 | 0.41 | 0.41 | 0.70 | 0.78 |

Ensemble mạnh nhất ở xe lớn: trailer +0.30 AP, xe công trình +0.16, xe đạp +0.13. Với các lớp nhỏ như xe máy, xe đạp và
cone, ensemble đổi recall lấy precision ở cùng ngưỡng score.

## 2b. BEVFusion, TransFusion-L và các biến thể so với mô hình cũ 

Từ 05/10 mặc định của sản phẩm đổi từ bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel sang **BEVFusion + tinh chỉnh theo track** (dữ liệu
không đủ 6 camera: TransFusion-L + track). Bảng dưới so mọi mô hình cũ với hai mô hình mới và các biến thể gộp, chấm
trong **cùng một lần chạy** trên PC RTX 3090.

**Tập chấm khác mục 2**, nên không so trực tiếp số giữa hai mục: 26 scene val có đủ file trên PC, tách **dev** = 3 scene
demo (119 keyframe) và **held-out** = 23 scene còn lại (916 keyframe). Trên tập này bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track đạt 0.641 / 0.703,
thấp hơn 0.668 / 0.713 của mục 2 (24 scene). Thứ tự giữa các cấu hình mới là điều đọc được từ bảng.

Mỗi ô là mAP / NDS so với nhãn gốc nuScenes. Mọi cấu hình "+ track" dùng cùng `refine3d.refine_tracks` (nối box qua
keyframe bằng khớp tham lam theo vị trí dự đoán từ vận tốc, kiểu tracker của CenterPoint, rồi làm mượt kích thước, hướng,
vận tốc, điểm theo track); gộp nhiều mô hình bằng `refine3d.fuse` (gom box cùng lớp theo khoảng cách tâm, trung bình có
trọng số điểm, kiểu WBF).

| Cấu hình | Cảm biến | dev (3 scene) | **held-out (23 scene)** | s / keyframe (3090) |
|---|---|---|---|---|
| **Mô hình đơn, cũ** | | | | |
| FCOS3D | camera | 0.281 / 0.330 | 0.329 / 0.418 | 0.82 |
| PGD | camera | 0.324 / 0.356 | 0.372 / 0.443 | 0.96 |
| SSN | LiDAR | 0.451 / 0.510 | 0.406 / 0.552 | 0.27 |
| PointPillars | LiDAR | 0.394 / 0.503 | 0.438 / 0.550 | 0.32 |
| CenterPoint pillar | LiDAR | 0.427 / 0.520 | 0.508 / 0.603 | 0.19 |
| CenterPoint voxel | LiDAR | 0.527 / 0.566 | 0.582 / 0.658 | 0.29 |
| **Mô hình đơn, mới** | | | | |
| TransFusion-L | LiDAR | 0.595 / 0.603 | 0.632 / 0.695 | 0.25 |
| BEVFusion | LiDAR + 6 camera | 0.630 / 0.621 | 0.660 / 0.710 | 0.54 |
| **Có tinh chỉnh theo track** | | | | |
| CenterPoint voxel + track | LiDAR | 0.562 / 0.594 | 0.615 / 0.692 | 0.29 |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track (mặc định cũ) | LiDAR | **0.653** / 0.647 | 0.641 / 0.703 | 1.05 |
| TransFusion-L + track | LiDAR | 0.613 / 0.627 | 0.653 / 0.718 | 0.25 |
| **BEVFusion + track (mặc định mới)** | LiDAR + 6 camera | 0.646 / 0.653 | **0.677 / 0.729** | 0.54 |
| **Biến thể gộp với mô hình mới (đều + track)** | | | | |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + TransFusion-L | LiDAR | 0.652 / 0.648 | 0.660 / 0.717 | 1.30 |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + BEVFusion | LiDAR + 6 camera | 0.662 / 0.657 | 0.666 / 0.718 | 1.59 |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + BEVFusion (trọng số 2) | LiDAR + 6 camera | 0.664 / 0.661 | 0.679 / 0.727 | 1.59 |
| TransFusion-L + BEVFusion | LiDAR + 6 camera | 0.642 / 0.647 | 0.677 / 0.731 | 0.78 |
| CenterPoint voxel + TransFusion-L + BEVFusion | LiDAR + 6 camera | 0.633 / 0.636 | 0.678 / 0.734 | 1.07 |

Nhận xét:

- **Một mô hình mới đã hơn cả bản gộp cũ.** Trên held-out, BEVFusion chưa track (0.660) hơn bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track (0.641);
  thêm track lên 0.677 / 0.729, tức +0.036 mAP và +0.026 NDS so với mặc định cũ, mà nhanh gấp đôi (0.54 so với 1.05 s).
- **Không cần camera vẫn hơn:** TransFusion-L + track 0.653 / 0.718, hơn mặc định cũ +0.012 / +0.015 và nhanh gấp 4.
- **Gộp thêm không đáng:** các biến thể gộp với BEVFusion nằm trong khoảng 0.666–0.679 mAP, tức bằng hoặc kém
  BEVFusion + track một mình (0.677) với thời gian gấp 1.4–3 lần. Biến thể tốt nhất về NDS (CenterPoint voxel +
  TransFusion-L + BEVFusion, 0.734) chỉ hơn 0.005.
- **Dev đánh lừa:** trên 3 scene dev bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel (0.653) vẫn nhỉnh hơn BEVFusion + track (0.646); held-out lớn hơn 7 lần
  cho kết quả ngược lại. Quyết định đổi mặc định dựa trên held-out.
- **Tinh chỉnh theo track** cộng 0.017–0.033 mAP cho mọi mô hình đơn (CenterPoint voxel +0.033, TransFusion-L +0.021,
  BEVFusion +0.017).

**AP từng lớp trên held-out**, mặc định cũ → mặc định mới:

| | car | truck | bus | trailer | constr. vehicle | pedestrian | motorcycle | bicycle | traffic cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track | 0.90 | 0.60 | 0.85 | 0.21 | 0.50 | 0.89 | 0.56 | 0.59 | 0.80 | 0.50 |
| BEVFusion + track | 0.91 | 0.69 | 0.86 | 0.19 | 0.49 | 0.92 | **0.73** | 0.64 | 0.85 | 0.49 |

Lớp hơn rõ là motorcycle (+0.17), truck (+0.09), bicycle và traffic cone (+0.05). trailer, construction vehicle và
barrier vẫn yếu ở mọi cấu hình: đổi mô hình không giải quyết được.

Ở score ≥ 0.3 (khớp cùng lớp, tâm < 2 m): gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track precision 0.80 / recall 0.81; BEVFusion + track 0.87 / 0.79, tức
ít box sai phải xoá hơn, số vật sót tương đương. Sai số trên box đúng: vận tốc 0.32 → 0.29 m/s, hướng 0.22 → 0.20 rad.

Giới hạn của phép so này:

- Chưa có bảng sai số đầy đủ (mATE, mASE…), P / R / F1 và AP từng lớp cho **từng** biến thể trên held-out; mới có cho
  hai cấu hình mặc định cũ và mới.
- Thời gian đo trên RTX 3090, không so được với cột thời gian của mục 2 (RTX 4050). Trên RTX 4050, BEVFusion chạy
  1.75 s / keyframe với 2.1 GB VRAM (một dự án 40 keyframe, 05/10).
- BEVFusion cần đủ 6 camera kiểu nuScenes (1600×900, có hiệu chuẩn); chưa thử trên dữ liệu ngoài nuScenes.
- Hai mô hình mới không có TTA lật trục.

Chi tiết và lệnh chạy: `eval/results/det3d_strong.md`; số liệu thô: `eval/results/det3d/summary_strong.json`.

## 2c. Dựng box 3D từ box 2D ("2D → 3D") thay mô hình 3D? (thêm 16/10)

Gợi ý nhận được: detector 2D đã tốt, có thể chỉ chiếu 2D lên 3D một cách đơn giản thay vì chạy mô hình 3D. Đã thử và đo
bằng đúng bộ chấm của mục 2b (`tools3d/lift2d.py`, `tools3d/lift2d_eval.py`; số liệu `eval/results/lift2d/lift2d_summary.md`):
box 2D của v2 trên **6 camera** của 1.035 keyframe (26 scene: 3 dev + 23 held-out) → điểm LiDAR (5 sweep) nằm trong
frustum của box và trên mặt đất → cụm điểm lớn nhất → box 3D (kích thước theo lớp, hướng từ cụm điểm; cùng mã
`fill3d.propose` mà sản phẩm đang dùng để **gợi ý thêm box** ở chỗ mô hình 3D bỏ sót), điểm = điểm box 2D. Không cần mô hình
3D, 0,05 s / ảnh (GPU) + 0,5 s / keyframe (CPU).

| Cấu hình | dev mAP / NDS | **held-out mAP / NDS** | AP held-out: car · ped · truck · bus · cone · barrier · bike · moto · trailer · constr | mATE (m) | mAOE (rad) |
|---|---|---|---|---|---|
| 2D → 3D (box 2D của v2, 6 cam) | 0.234 / 0.240 | **0.225 / 0.231** | 0.26 · 0.43 · 0.19 · 0.26 · 0.42 · 0.22 · 0.14 · 0.30 · 0.00 · 0.02 | 0.79 | 1.59 |
| 2D → 3D + tinh chỉnh theo track | 0.270 / 0.259 | **0.254 / 0.245** | 0.29 · 0.50 · 0.21 · 0.27 · 0.48 · 0.25 · 0.15 · 0.35 · 0.00 · 0.04 | 0.80 | 1.56 |
| BEVFusion + track (đang dùng, mục 2b) | 0.652 / 0.656 | **0.684 / 0.734** | 0.91 · 0.92 · 0.70 · 0.86 · 0.85 · 0.49 · 0.65 · 0.77 · 0.19 · 0.50 | 0.24 | 0.19 |
| BEVFusion + track ∪ 2D → 3D ở chỗ BEVFusion không có box cùng lớp trong 1,5 m (điểm × 0,6) | 0.552 / 0.599 | 0.597 / 0.675 | 0.79 · 0.88 · 0.54 · 0.79 · 0.77 · 0.49 · 0.50 · 0.72 · 0.09 · 0.41 | 0.25 | 0.24 |
| *FCOS3D / PGD (mô hình camera thuần, mục 2, tập 24 scene)* | | *0.336 / 0.421 · 0.399 / 0.458* | | *0.68 / 0.60* | *0.45 / 0.38* |

Đọc kết quả:

- **2D → 3D đơn giản thua xa:** 0,25 mAP so với 0,68 của BEVFusion, thua cả mô hình camera thuần không dùng LiDAR
  (FCOS3D 0,34, PGD 0,40). Detector 2D tốt (mAP50 0,79 trên nuImages) không chuyển thành box 3D tốt vì phần khó nằm ở
  bước sau: vị trí sai 0,79 m (BEVFusion 0,24 m; mAP nuScenes khớp theo khoảng cách 0,5–4 m nên lệch 0,8 m mất hẳn
  mức 0,5 m), hướng sai 1,59 rad (gần như ngẫu nhiên: hướng lấy từ hình dạng cụm điểm, LiDAR chỉ thấy một mặt của xe),
  không có vận tốc (track bù được một phần: +3 điểm), và cụm điểm trong frustum hay dính nền / vật đứng cạnh nên recall
  chỉ 54% ở ngưỡng 0,05 (P 0,61) dù detector 2D recall 0,79.
- **Trộn vào BEVFusion làm giảm 9 điểm** (0,684 → 0,597): box 2D → 3D thêm vào chỗ BEVFusion "không có" phần lớn là box
  sai hoặc trùng vật đã có nhưng lệch > 1,5 m; chúng vào với điểm 0,6 × điểm 2D (trung bình 0,45) nên kéo precision
  xuống ở mọi ngưỡng. Trong sản phẩm bước này chỉ là **gợi ý** cho người duyệt xác nhận (fill3d), không tự ghi nhãn — đo
  này cho thấy đúng là không nên tự ghi.
- trailer / construction vehicle ≈ 0 ở cả 2D → 3D: kích thước theo lớp cố định không hợp các xe dài, cụm điểm bị cắt.
- Biến thể "dùng mask thay box 2D" cho số giống hệt vì v2 là bản detect (không có đầu mask); muốn mask phải gọi SAM
  từng box (0,15 s / vật, mục 3e), chưa thử.
- Kết luận: mô hình 3D (LiDAR + camera) vẫn là bắt buộc; 2D → 3D chỉ hợp làm gợi ý bổ sung và cho dự án **không có mô hình
  3D hợp taxonomy** (khi đó 0,25 mAP vẫn hơn không có gì, người duyệt sửa vị trí / hướng). Muốn nâng 2D → 3D phải học
  hồi quy vị trí / hướng từ dữ liệu (tức là một mô hình 3D).

## 3. Detector 2D

Biểu đồ: [Chọn detector 2D và fine-tune](figures.ipynb) (mục 5 trong notebook).

| Detector | Tập | mAP50 | mAP70 | P | R | F1 | Thời gian / ảnh (1280 px) |
|---|---|---|---|---|---|---|---|
| YOLO-World v2-L (từ vựng COCO, không có lớp barrier) | 40 keyframe | 0.311 | 0.208 | — | — | — | 3.75 s CPU |
| YOLO26-L (tập lớp COCO, không có lớp barrier) | 40 keyframe | 0.398 | 0.265 | — | — | — | 2.14 s CPU |
| YOLOE-26-L zero-shot | 40 keyframe | **0.452** | **0.278** | 0.506 | 0.616 | 0.556 | 3.31 s CPU |
| YOLOE-26-L zero-shot | dev 119 keyframe | 0.392 | — | 0.566 | 0.578 | 0.572 | |
| YOLOE-26-L linear probe nuImages | dev 119 keyframe | 0.429 | — | 0.525 | 0.633 | 0.574 | |
| YOLOE-26-L fine-tune toàn mạng nuImages | dev 119 keyframe | **0.616** | — | 0.472 | **0.825** | **0.600** | |
| YOLOE-26-L zero-shot | test 957 keyframe | 0.312 | — | **0.499** | 0.523 | 0.511 | như dòng dưới |
| YOLOE-26-L linear probe nuImages | test 957 keyframe | 0.366 | — | 0.484 | 0.581 | 0.528 | 0.076 s GPU |
| YOLOE-26-L fine-tune toàn mạng nuImages (mặc định 04/10–08/10) | test 957 keyframe | 0.589 | — | 0.487 | 0.806 | 0.607 | 0.069 s GPU |
| YOLOE-26-L fine-tune toàn mạng nuImages | held-out 4852 keyframe | 0.585 | — | 0.530 | 0.782 | 0.632 | 0.069 s GPU |
| **YOLOE-26-L đa miền (mặc định từ 09/10, mục 3c)** | **held-out 4852 keyframe** | **0.596** | — | 0.539 | 0.782 | 0.638 | **0.069 s GPU** |

Ghi chú:

- **Bộ 40 keyframe** (scene-0031, 0065) chỉ có nhãn của 6 lớp, nên mAP ở đây cao hơn trên test 10 lớp.
- **Bản fine-tune toàn mạng** (mặc định từ 04/10): 30 epoch ở 1280 px trên nuImages, RTX 3090, mở cả backbone, neck và
  nhánh box; checkpoint chọn theo nuImages val (mAP50 0.782). Trên UI là lựa chọn "v1"; "v1 mini" là
  linear probe, "v0" là bản zero-shot, "v2" là bản đa miền (mục 3c).
- **Bản linear probe:** 10 epoch ở 1280 px trên nuImages, chạy trên RTX 3090. Checkpoint chọn theo nuImages
  val (mAP50 0.509). Linear probe chỉ học lại đầu phân lớp, nên kiến trúc và tốc độ không đổi.
- **Thời gian zero-shot trên GPU:** lần chấm đó đọc từ cache detection nên không có số riêng.

Biểu đồ: [AP50 từng lớp 2D](figures.ipynb) (mục 6 trong notebook).

| Lớp | barrier | bicycle | bus | car | constr. | motorcycle | pedestrian | traffic cone | trailer | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| AP50 zero-shot | 0.127 | 0.123 | 0.805 | 0.707 | 0.019 | 0.210 | 0.226 | 0.390 | 0.000 | 0.518 |
| AP50 linear probe | 0.333 | 0.233 | 0.779 | 0.728 | 0.029 | 0.275 | 0.294 | 0.500 | 0.015 | 0.470 |
| AP50 fine-tune toàn mạng | **0.676** | **0.630** | **0.887** | **0.853** | **0.111** | **0.541** | **0.563** | **0.798** | **0.224** | **0.611** |
| Số vật trong nhãn gốc | 744 | 134 | 210 | 2375 | 112 | 81 | 1604 | 908 | 22 | 543 |

Linear probe tăng ở 8/10 lớp (barrier ×2.6, xe đạp ×1.9, cone +0.11), bus và truck giảm nhẹ. Fine-tune toàn mạng tăng ở
cả 10 lớp so với cả hai bản trước; recall 0.523 → 0.806, còn precision gần như không đổi (0.499 → 0.487), tức người
duyệt vẫn phải xoá khoảng một nửa số box ở ngưỡng 0.30. Hai lớp còn yếu là construction vehicle (0.111) và trailer
(0.224, chỉ 22 vật trên test). Hai bản fine-tune chỉ nhận tập lớp đóng gồm 10 lớp nuScenes; dự án dùng lớp khác phải
quay về bản zero-shot (open-vocab).

**Các biến thể TTA đã thử** (dev 119 keyframe, YOLOE zero-shot):

| Biến thể | mAP50 | P | R | F1 |
|---|---|---|---|---|
| **Gốc (prompt config, 1280 px)** | **0.395** | **0.568** | 0.580 | **0.574** |
| Prompt mở rộng theo định nghĩa lớp nuScenes | 0.392 | 0.549 | 0.579 | 0.564 |
| + prompt gây nhiễu | 0.392 | 0.549 | 0.579 | 0.564 |
| + lật ảnh ngang | 0.381 | 0.518 | **0.592** | 0.552 |
| Ảnh 1600 px | 0.365 | 0.520 | 0.555 | 0.537 |

Không biến thể nào tốt hơn cấu hình gốc, nên không dùng.

**Toàn bộ pipeline 2D của sản phẩm.** Gồm detector, fusion, ngưỡng 0.30 và QA, chạy với model zero-shot trên test 20
scene (795 keyframe):

| Chỉ số | Giá trị |
|---|---|
| mAP50 | 0.296 |
| mAP70 | 0.077 |
| Precision | 0.486 |
| Recall | 0.524 |
| F1 | 0.504 |

Chạy lại ngày 04/10 với model fine-tune toàn mạng trên cùng 795 keyframe (`eval/results/temporal/full_heldout20.json`):

| Chỉ số | Zero-shot | Fine-tune toàn mạng |
|---|---|---|
| mAP50 | 0.296 | **0.611** |
| mAP70 | 0.077 | **0.269** |
| Precision | 0.486 | 0.475 |
| Recall | 0.524 | **0.815** |
| F1 | 0.504 | **0.600** |
| Vật sót phải vẽ thêm | 2565 | **994** |
| Box sai phải xoá | 2980 | 4851 |
| Box sai lọt vào nhóm low (duyệt theo lô) | 1632 | 3621 |

Vật sót giảm 61%, đổi lại box sai tăng vì mô hình ra nhiều box hơn mà precision không đổi. QA Agent bắt lỗi kém hơn
với detector mới (tỉ lệ box sai được gắn cờ 45% → 25%), nên ngưỡng risk cần dò lại (xem mục 9). Lan truyền nhãn với
cấu hình mặc định trên cùng tập: nhãn đúng 4074 / 5139 box ghi ra (79.3%), đổi ID 225, box sai 840; chi tiết ở
`eval/results/temporal/report.md`, mục 0b.

## 3b. Nâng lớp yếu của detector 2D với ít nhãn (thêm 07/10)

Mentor gợi ý thử active learning, transfer learning và domain adaptation thay vì fine-tune nặng. Mục này tóm tắt; bảng
AP từng lớp, số box và mọi biến thể ở [`eval/results/label_efficiency_2d.md`](../results/label_efficiency_2d.md).
Tất cả chạy trên RTX 3090, YOLOE-26-L, ảnh 1280 px. Mỗi lần train là fine-tune toàn mạng từ trọng số gốc (AdamW lr 2e-4,
cosine, batch 4), trừ khi ghi khác.

### Kỹ thuật của từng hướng

| Hướng | Kỹ thuật | Script |
|---|---|---|
| Active learning | Mô phỏng bằng nhãn nuImages: vòng 0 là 2,000 frame ngẫu nhiên, mỗi vòng thêm 2,000 và train lại (8 epoch). Chiến lược **weak**: mô hình vòng trước chấm 30,000 frame chưa gán nhãn; điểm frame = tổng của 5 box cao nhất theo (trọng số lớp × độ không chắc của điểm tin cậy), cộng thưởng khi hai box khác lớp chồng nhau IoU > 0.7; trọng số lớp = (1 − AP50 val)²; mỗi chuyến xe tối đa 2% và mỗi camera tối đa 30% số frame của vòng. So với **random** | `tools2d/al_sim.py` |
| Transfer learning nhẹ | Trên đúng 8,000 frame weak: (a) đóng băng backbone, layer 0–10; (b) lặp frame có lớp yếu, mỗi frame xuất hiện 1 + 2 × trọng số lớp yếu nhất trong frame; (c) cả hai; (d) đối chứng 13 epoch không lặp, cùng số bước với (b) | `tools2d/tl_light.py` |
| Đổi miền (KITTI) | (a) chấm mô hình nuImages trên KITTI val, không train, 3 lớp chung; (b) fine-tune 500 / 2,000 frame KITTI, khởi đầu từ YOLOE gốc hoặc từ backbone + neck + nhánh box của mô hình nuImages; (c) lặp lại active learning trên KITTI, 500 → 2,000 frame | `tools2d/kitti_exp.py`, `al_sim.py` |

### Active learning: weak so với random

mAP50 và AP50 trên nuImages val (16,178 ảnh), trung bình 2 seed:

| Frame đã gán | random mAP50 | weak mAP50 | random trailer | weak trailer | random constr. vehicle | weak constr. vehicle |
|---|---|---|---|---|---|---|
| 2,000 (chung) | 0.640 | 0.640 | 0.133 | 0.133 | 0.328 | 0.328 |
| 4,000 | 0.676 | 0.715 | 0.171 | 0.314 | 0.426 | 0.586 |
| 6,000 | 0.699 | 0.739 | 0.221 | 0.385 | 0.477 | 0.619 |
| 8,000 | 0.709 | **0.755** | 0.231 | **0.412** | 0.500 | **0.653** |

weak hơn random 3.7–4.7 điểm mAP50 ở mọi vòng của cả hai seed (hai seed lệch nhau nhiều nhất 0.6 điểm); weak với 4,000
frame đã hơn random với 8,000 frame. Frame weak chọn đông vật hơn: 8,000 frame có khoảng 112,000 box so với 64,000.

### Transfer learning nhẹ trên 8,000 frame weak

| Cách train | mAP50 | trailer | constr. vehicle | bus | truck |
|---|---|---|---|---|---|
| 8 epoch (mốc) | 0.754 | 0.412 | 0.650 | 0.712 | 0.732 |
| đóng băng backbone | 0.713 | 0.353 | 0.572 | 0.648 | 0.689 |
| lặp frame có lớp yếu | **0.770** | **0.482** | 0.674 | 0.730 | 0.752 |
| đóng băng + lặp | 0.730 | 0.409 | 0.608 | 0.673 | 0.706 |
| 13 epoch, không lặp | 0.767 | 0.437 | 0.672 | 0.736 | 0.754 |

Đóng băng backbone có hại. Lợi ích mAP của lặp frame chủ yếu do train nhiều bước hơn (0.770 so với 0.767 của đối chứng);
phần riêng chỉ thấy ở trailer (+4.5 điểm). Một seed.

### So với fine-tune nặng, trên dữ liệu chưa thấy

nuScenes held-out: CAM_FRONT, 4,852 keyframe val (`tools2d/eval2d.py`; tập này lớn hơn tập 957 keyframe của bảng đầu mục 3
nên số của bản fine-tune toàn mạng lệch nhẹ).

| Mô hình | Frame train | nuImages val mAP50 | held-out mAP50 | held-out trailer | held-out constr. vehicle |
|---|---|---|---|---|---|
| YOLOE gốc (zero-shot) | 0 | 0.389 | 0.266 | 0.00 | 0.10 |
| random | 8,000 | 0.707 | 0.524 | 0.14 | 0.09 |
| weak | 8,000 | 0.754 | 0.563 | 0.31 | 0.12 |
| weak + lặp frame | 8,000 | 0.770 | 0.573 | **0.34** | 0.12 |
| fine-tune toàn mạng, 30 epoch | 65,597 | **0.782** | **0.585** | 0.24 | 0.10 |

Với 12% số nhãn, mô hình kém bản fine-tune nặng 1.2 điểm mAP50 trên cả hai tập và hơn ở trailer. Construction vehicle
quanh 0.10 ở mọi mô hình kể cả zero-shot: lệch quy ước hộp giữa GT nuScenes và nuImages, train thêm không sửa được.

### Đổi miền sang KITTI

Bản KITTI của Ultralytics (5,985 ảnh train, 1,496 ảnh val, 8 lớp), 12 epoch, một seed.

| Thí nghiệm | Kết quả trên KITTI val |
|---|---|
| Chấm chéo, không train (AP50 trung bình car / truck / pedestrian) | YOLOE gốc 0.481 · nuImages random 8,000 frame 0.624 · weak + lặp 0.640 · fine-tune toàn mạng 0.684 |
| Fine-tune ít nhãn, khởi đầu YOLOE gốc (mAP50, 8 lớp) | 0 frame 0.296 · 500 frame 0.669 · 2,000 frame 0.838 · 5,985 frame 0.918 |
| Fine-tune ít nhãn, khởi đầu mô hình nuImages | 500 frame 0.644 · 2,000 frame 0.834 |
| Active learning, weak so với random (mAP50) | 1,000 frame 0.798 / 0.767 · 1,500 frame 0.845 / 0.802 · 2,000 frame 0.867 / 0.846 |

Mô hình học nuImages dùng thẳng trên KITTI tốt hơn YOLOE gốc 14–20 điểm, nhưng làm điểm khởi đầu để fine-tune thì không
lợi hơn YOLOE gốc. Chọn frame nhắm lớp yếu vẫn hơn chọn ngẫu nhiên 2.1–4.3 điểm trên miền mới.

## 3c. Mô hình 2D tổng quát (thêm 09/10)

Thay vì thích nghi mô hình theo từng dự án (người dùng phải đổi mô hình giữa chừng và tự kiểm tra có tụt không), tìm
một mô hình mặc định khoẻ trên nhiều miền và kiểm bằng **BDD100K val (10.000 ảnh, miền chưa từng dùng để train)**. Chi
tiết: [`eval/results/generalize.md`](../results/generalize.md), thử tự huấn luyện theo miền:
[`eval/results/self_train.md`](../results/self_train.md).

**Kỹ thuật:** tự huấn luyện (self-training). Bản full dự đoán trên ảnh không nhãn của KITTI train và 12 video dashcam
đêm Việt Nam (2 fps), giữ box điểm ≥ 0,5 làm nhãn giả (45.077 box), rồi train tiếp 8 epoch từ bản full trên 8.000 frame
nuImages có nhãn (8.000 frame "khó" chọn bằng mô phỏng active learning ở mục 3b; bản full đã học cả 65.597 frame nên ở đây chúng chỉ là lặp mẫu frame khó, không phải active learning) + ảnh có nhãn giả, kèm tăng cường mạnh hơn (`scale 0.9` cho vật sát ống kính bị cắt mép, `hsv_v 0.6`
cho ảnh tối / chói, `translate 0.2`). Đã thử và bỏ: lọc nhãn giả bằng đồng thuận zero-shot, trần tỉ lệ lớp, Optimal
Transport (đều làm sụp lớp ít box), vòng 2, gộp full + zero-shot (tụt nuImages, chậm gấp đôi).

AP50 (BDD, KITTI, nuImages: bộ chấm của `generalize.py`; held-out nuScenes CAM_FRONT 4852 keyframe: `tools2d/eval2d.py`):

| Mô hình | Held-out nuScenes 4852 | nuImages val 2k | KITTI val 3 lớp | BDD val | BDD đêm | BDD mưa |
|---|---|---|---|---|---|---|
| v1 — fine-tune toàn mạng (mặc định cũ) | 0.585 | 0.774 | 0.691 | 0.467 | 0.355 | 0.441 |
| Train thêm chỉ trên nuImages (đối chứng) | — | 0.783 | 0.652 | 0.389 | 0.273 | 0.371 |
| Thích nghi chỉ KITTI | — | 0.783 | 0.723 | 0.447 | 0.325 | 0.442 |
| **v2 — đa miền (mặc định mới)** | **0.596** | **0.786** | **0.725** | **0.475** | **0.364** | **0.456** |

- Train thêm trên một miền làm mô hình kém tổng quát (chỉ nuImages: BDD −7,8 điểm; chỉ KITTI: −2,0). Nhãn giả nhiều miền
  mới vượt bản full ở mọi tập.
- Dashcam đêm (video để riêng, định tính): xe máy sát ống kính đạt 0,52 / 0,27 / 0,48 ở 8,0 / 8,5 / 11,0 s (bản full
  0,23 / 0,23 / 0,16). Xe bị chói đèn pha vẫn hụt.
- Giới hạn: 1 seed; motorcycle trên BDD giảm nhẹ (0,357 → 0,339). Bản full, linear probe và zero-shot vẫn chọn được ở tab
  ⚙ Cài đặt > "Mô hình phát hiện 2D".

## 3d. Thử nghiệm 10–13/10: gợi ý dưới ngưỡng, nhãn thật miền đích, domain adaptation, RAG, VLM

Video Việt Nam "phan 1" (65 keyframe ban đêm, 484 vật, 22 xe ngược chiều bị lóa đèn) **chỉ dùng để chấm**, không dùng
để train hay dò tham số. Chi tiết: doc dự án `goi-y-duoi-nguong-va-al-2026-10-13`, `da-rag-thu-nghiem-2026-10-13`,
`vlm-qa-buoc-cuoi-2026-10-10`.

**Box gợi ý dưới ngưỡng (đưa vào sản phẩm, mặc định 0.15).** Recall khi người duyệt nhận đúng các gợi ý trúng vật thật:

| Tập | Recall ở ngưỡng 0.30 | Recall + gợi ý | Gợi ý / ảnh | Gợi ý đúng |
|---|---|---|---|---|
| phan 1 | 85.1% | **88.6%** | 0.97 | 38% |
| nuImages (2.000 ảnh) | 81.2% | **86.4%** | 1.31 | 31% |
| BDD (10.000 ảnh) | 47.6% | **51.9%** | 0.93 | 56% |
| KITTI | 88.6% | **90.0%** | 0.53 | 13% |

**Active learning với nhãn thật của miền đích (thí nghiệm).** Chọn 300 ảnh BDD ban đêm, trộn vào dữ liệu train của v2.
Chọn bằng điểm bất định của v2 (L_al) được nhiều người đi bộ gấp ~9 lần so với chọn ngẫu nhiên (L_rand). AP50:

| Mô hình | BDD | BDD đêm | BDD mưa | BDD người đi bộ | nuImages | phan 1 @0.30 |
|---|---|---|---|---|---|---|
| v2 | 0.475 | 0.364 | 0.456 | 0.582 | 0.786 | 85.1% |
| + 300 ảnh ngẫu nhiên | 0.497 | 0.460 | 0.491 | 0.604 | 0.782 | 85.1% |
| + 300 ảnh active learning | **0.519** | **0.477** | **0.524** | **0.652** | 0.777 | 84.9% |

Chưa thay v2: BDD vẽ người lái xe máy thành box riêng, khác quy ước của nhóm (gộp người với xe), cần chuẩn hoá rồi chạy
lại.

**Domain adaptation (không đưa vào sản phẩm).** Cùng công thức train của v2, đo so với nhiễu giữa hai seed của v2:

| Hướng | Kỹ thuật | Kết quả |
|---|---|---|
| A1 | Ngưỡng nhãn giả theo lớp (0.3 cho lớp hiếm) | Không vượt nhiễu; box thừa trên phan 1 49 → 95 |
| A2 | Thêm 612 ảnh nhãn giả từ 6 video khác | Ngang v2 |
| A3 | Dán vật lớp hiếm (cắt bằng mask SAM 2.1) | Kém hơn ở phan 1 (82.4%) |
| A4 | Đổi ảnh ngày thành đêm bằng InstructPix2Pix | BDD đêm tụt 0.364 → 0.320 |
| A6 | Mean Teacher | KITTI +0.022 nhưng BDD −0.041, phan 1 68% |
| A7 | DANN (bộ phân miền + đảo gradient) | Gần v2 nhất, không vượt nhiễu |
| A8 | AdaBN / TENT (thích nghi lúc chạy) | Kém hơn ở mọi bộ |

**RAG cho QA (không đưa vào sản phẩm).** Detector chỉ sai lớp ~2–4% box, nên mọi cách tự đề xuất sửa lớp đều làm hỏng
nhiều hơn sửa đúng: kNN trên đặc trưng DINOv2 (B1) và Qwen3-VL-8B kèm quy tắc / ảnh mẫu (B2) đều ròng âm; visual prompt
của YOLOE (B3) kém prompt chữ (BDD AP50 0.21 so với 0.40); quy tắc "xe máy chở hàng cồng kềnh" (B4) chỉ có ~2 ca thật
trong 1.694 frame, chưa đủ để đo.

**VLM kiểm tra cuối (tuỳ chọn, mặc định tắt).** Cờ đèn chói bắt 14/15 xe ngược chiều mà detector sót. Chạy thật trên
phan 1: xe ngược chiều 7/22 → **13/22**, 0 box đề xuất sai, 1.1 s / frame, 17.8 GB VRAM (RTX 3090). Kiểm lớp bằng VLM
tắt vì sai nhiều hơn đúng (24 cờ: 5 đúng, 13 sai).

## 3e. SAM ở bước detector: nắn box và bấm chọn (thêm 15/10)

Góp ý mentor: đã dùng SAM để vẽ box thì nên dùng ở detector. Mục 3d đã so SAM 3 zero-shot (0.481) với YOLOE fine-tune
(0.751) trên held-out nuScenes, là so lệch; cùng zero-shot trên **1.000 ảnh nuImages val** (nhãn 2D vẽ tay, bộ chấm
`tools2d/sam3_detect.py`, prompt = tên lớp): YOLOE gốc 0.405, YOLOE v2 0.778; SAM 3.1 chấm cùng điều kiện ở mục 3f
(0.482, so đủ các mô hình zero-shot với nhau, prompt của config). Hai cách dùng SAM
không cần thay detector, đo bằng `tools2d/sam_refine.py` (`eval/results/sam/sam_refine.md`):

**(1) Nắn lại box của YOLOE bằng box prompt.** Box YOLOE (điểm ≥ 0.30) ghép được nhãn gốc (6.326 / 7.999 vật) đưa vào SAM
làm box prompt, box mới = hộp bao mask; chỉ nhận khi IoU với box cũ ≥ 0.5. "IoU < 0.7" là ngưỡng box bị tính một thao tác
chỉnh box trong metric WR.

| SAM | IoU trung bình trước → sau | Box IoU < 0.7 trước → sau | Tốt lên | Xấu đi | s / box |
|---|---|---|---|---|---|
| SAM 2.1 tiny | 0.856 → 0.802 | 9.5% → 21.7% | 14.7% | 61.6% | 0.018 |
| SAM 2.1 large | 0.856 → 0.798 | 9.5% → 23.4% | 14.8% | 61.3% | 0.051 |
| SAM 3.1 (thêm 16/10) | 0.856 → 0.784 | 9.5% → 25.8% | 11.3% | 69.0% | 0.200 |

Kết luận: **không nắn**. Hộp bao mask của SAM hụt hơn box vẽ tay của nuImages (mask bỏ phần bị che, bỏ gương / đuôi xe,
cọc tiêu bị cắt), nên 61% box xấu đi; cũng cho thấy box của YOLOE v2 đã khít (chỉ 9.5% lệch quá ngưỡng), phần việc
chỉnh box không phải chỗ tốn công của annotator — chỗ tốn công là vật sót và box sai (tải kiểm tra 66%, mục 4).

**(2) Bấm một điểm ở tâm vật (công cụ "Chọn vật").** Mỗi vật trong nhãn gốc bấm đúng một điểm ở tâm box; box = hộp bao mask.

| SAM | IoU trung bình | IoU ≥ 0.5 | IoU ≥ 0.7 | s / vật (RTX 3090) |
|---|---|---|---|---|
| SAM 2.1 tiny (đang dùng, bản ONNX chạy CPU trên web) | 0.453 | 47.8% | 30.1% | 0.016 |
| SAM 2.1 large | 0.504 | 54.5% | 35.4% | 0.039 |
| SAM 3.1 (thêm 16/10) | 0.514 | 58.8% | 34.0% | 0.153 |

Một điểm ở tâm là prompt yếu (tâm box của xe đạp, rào chắn, cọc tiêu thường rơi vào nền hoặc một bộ phận), nên chỉ khoảng
một nửa số vật ra box đúng ngay; trên giao diện người dùng còn kéo khung thô, chưa đo cách đó. **SAM 3.1** (16/10, trọng
số gated tải bằng tài khoản HF của Kiên) nắn box còn xấu hơn SAM 2.1 (69% box xấu đi, cọc tiêu IoU < 0.7 12% → 44%) và
bấm chọn chỉ hơn SAM 2.1 large 4 điểm ở IoU ≥ 0.5 (58.8%) với giá 4–10 lần thời gian; kết luận "không nắn, giữ SAM 2.1
tiny cho chọn vật trên web" không đổi.

## 3f. Detector zero-shot so với nhau (thêm 15/10, tối)

Mục 3d / 3e so mô hình zero-shot với mô hình đã fine-tune, là so lệch (Kiên). Để biết **nền nào mạnh nhất khi chưa
fine-tune**, `tools2d/zeroshot_compare.py` chấm các detector prompt chữ trên cùng **1.000 ảnh nuImages val** (nhãn 2D vẽ
tay, 7.999 vật), cùng 10 lớp, cùng cụm từ prompt của `configs/autolabel.yaml`, ngưỡng điểm 0.05 để tính AP, box trùng
giữa các cụm từ gộp như sản phẩm. Số liệu: `eval/results/zeroshot/zeroshot_compare.md`.

| Mô hình (zero-shot) | mAP50 | F1 tốt nhất (ngưỡng) | P / R / F1 tại 0.30 | s / ảnh (3090) | VRAM | Lớp gần 0 |
|---|---|---|---|---|---|---|
| **YOLO-World v2 x** (ultralytics) | **0.495** | **0.594** (0.13) | 0.80 / 0.44 / 0.57 | 0.033 | 1.5 GB | trailer, construction vehicle |
| YOLO-World v2 l | 0.478 | 0.588 (0.13) | 0.80 / 0.43 / 0.56 | 0.027 | 1.4 GB | trailer, construction vehicle |
| OWLv2 base ensemble (transformers) | 0.427 | 0.509 (0.27) | 0.63 / 0.41 / 0.50 | 0.269 | 0.8 GB | trailer, barrier |
| YOLOE-26 l gốc (nền của v2) | 0.425 | 0.529 (0.27) | 0.68 / 0.43 / 0.53 | 0.044 | 1.7 GB | trailer, barrier |
| YOLOE-26 m gốc | 0.404 | 0.506 (0.29) | 0.64 / 0.42 / 0.51 | 0.035 | 1.7 GB | trailer, barrier |
| Grounding DINO tiny | 0.402 | 0.534 (0.33) | 0.52 / 0.53 / 0.53 | 0.305 | 2.0 GB | trailer, construction vehicle, barrier |
| Grounding DINO base | 0.398 | 0.520 (0.23) | 0.73 / 0.36 / 0.49 | 0.463 | 2.2 GB | trailer, construction vehicle, barrier |
| Florence-2 large-ft (phrase grounding, không có điểm) | — | 0.198 | 0.17 / 0.23 / 0.20 | 0.89 | 1.8 GB | gần hết |
| **SAM 3.1** (ultralytics `SAM3SemanticPredictor`, imgsz 1008; thêm 16/10) | 0.482 | **0.615** (0.57) | 0.38 / 0.69 / 0.49 | ~1 s (đo 7.2 s vì lượt đo lưu ảnh kết quả) | 7.8 GB | trailer (0.06), construction vehicle (0.12); barrier 0.34 là cao nhất nhóm zero-shot |
| SAM 3 (bản 3.0) | chưa chấm | | | | | không cần: 3.1 cùng detector, chỉ khác tracking |
| *Tham chiếu: YOLOE-26 l v2 (fine-tune, không zero-shot)* | *0.788* | *0.822 (0.29)* | *0.86 / 0.79 / 0.82* | *0.040* | *0.9 GB* | *không* |

AP50 từng lớp (zero-shot): car 0.66–0.73, pedestrian 0.50–0.66, cọc tiêu 0.56–0.73, xe máy 0.57–0.79 ở mọi mô hình; **trailer
0.00–0.06, construction vehicle 0.05–0.16, barrier 0.02–0.34** ở mọi mô hình. v2: trailer 0.44, construction vehicle 0.71,
barrier 0.84.

Đọc kết quả:

- Mọi mô hình zero-shot nằm trong dải **0.40–0.50 mAP50** (SAM 3.1 0.482, YOLO-World x 0.495), cách mô hình fine-tune
  **~30 điểm**; khoảng cách này không
  phải do YOLOE yếu mà do ba lớp nuScenes (trailer, construction vehicle, barrier = rào bê tông / rào tạm) không trùng
  nghĩa với cụm từ chữ của mô hình nào. Đây là lý do fine-tune (dù chỉ 500–2.000 frame, mục 3b) là bắt buộc cho taxonomy
  riêng, không thay được bằng chọn nền khác.
- Nền tốt nhất khi chưa fine-tune là **YOLO-World v2 x** (+7 điểm so với YOLOE-26 l gốc, nhanh ngang nhau). Sản phẩm vẫn
  lấy YOLOE-26 làm nền vì v2 đã fine-tune từ đó (0.788) và YOLOE-26 có nhánh mask; nếu một dự án cần dùng ngay không
  fine-tune, hoặc cho lớp người dùng thêm (open-vocab chạy kèm, mục 3e), YOLO-World x là lựa chọn đáng cân nhắc — đã
  có sẵn trong app (`detection.detectors: [yolo_world]`, `weights: yolov8x-worldv2.pt`).
- Grounding DINO và OWLv2 chậm 7–14 lần, không hơn về điểm. Grounding DINO lúc đầu chấm 0.227 vì cách ghép cụm từ của
  transformers 5.x (số nhãn lệch số box ở bản base, cụm từ gộp nhiều prompt ở ngưỡng thấp); detector của sản phẩm nay
  lấy lớp thẳng từ logit theo token (0.402), sửa trong `src/services/detectors/grounding_dino.py`.
- Florence-2 vẫn như mục 3d (07/10): phrase grounding trả một box cho mỗi cụm từ dù vật không có, precision 0.17; không
  dùng làm detector.
- SAM 3.1 (16/10): mAP50 0.482 ngang YOLO-World x, **F1 cao nhất nhóm zero-shot (0.615, recall 0.56)** và là mô hình duy
  nhất nhận ra barrier ở mức dùng được (0.34), nhưng ở ngưỡng 0.30 precision chỉ 0.38 (phải lấy ngưỡng 0.57), ~1 s / ảnh,
  7.8 GB VRAM, chưa fine-tune được trên 3090 trong khuôn khổ đồ án. Vẫn không thay YOLOE v2 (0.788); giá trị của nó là
  nền mạnh nhất nếu phải dùng zero-shot cho taxonomy lạ, và là mốc cho việc fine-tune SAM 3 sau này.

## 3g. Fine-tune SAM 3.1 trên nuImages bằng "thủ thuật" của YOLOE (thêm 16/10)

Mục 3f cho thấy SAM 3.1 là nền zero-shot mạnh nhất nhưng cách v2 ~30 điểm vì ba lớp nuScenes không khớp cụm từ chữ. Câu
hỏi: fine-tune SAM 3.1 theo cách đã làm với YOLOE (mục 3b: 8.000 frame nhắm lớp yếu, tăng cường scale) thì lên được bao
nhiêu? Bộ train của Meta (`sam3/train`, config Roboflow-VL) viết cho Linux / SLURM nhiều GPU; `tools2d/sam3_finetune/`
vá để chạy trên Windows 1 GPU (triton, DDP gloo, scheduler) và chuyển nuImages YOLO → COCO json với tên lớp = cụm từ
prompt của config.

Cấu hình: **4.000 frame** lấy ngẫu nhiên từ 8.000 frame weak-r3 (mục 3b), **trunk ViT và bộ mã hoá chữ đóng băng** (train 38M /
838M tham số), 1 epoch, batch 1, bf16, AdamW lr 0,1× của Meta (8e-5), resize ngẫu nhiên cạnh ngắn 480–1008, không mask.
RTX 3090: 7 GB VRAM, **1,9 s / ảnh → 2 giờ 2 phút**. Chấm trên **cùng 1.000 ảnh nuImages val** của mục 3f bằng API
`Sam3Processor` của Meta (16 cụm từ prompt, NMS 0,55 cùng lớp như sản phẩm, ngưỡng 0,05; `eval/results/sam3ft/sam3ft.md`).

| Mô hình | mAP50 | F1 tốt nhất (ngưỡng) | P / R / F1 tại 0,30 | car | truck | bus | trailer | constr | ped | bicycle | moto | cone | barrier | s / ảnh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SAM 3.1 gốc (API Meta) | 0.510 | 0.642 (0.43) | 0.51 / 0.68 / 0.58 | 0.73 | 0.65 | 0.61 | 0.06 | 0.12 | 0.60 | 0.56 | 0.68 | 0.61 | 0.48 | 3.6 (GPU chia với worker) |
| *SAM 3.1 gốc (ultralytics, mục 3f)* | *0.482* | *0.615 (0.57)* | *0.38 / 0.69 / 0.49* | *0.73* | *0.60* | *0.57* | *0.06* | *0.12* | *0.60* | *0.56* | *0.66* | *0.59* | *0.34* | *~1* |
| SAM 3.1 fine-tune ft1: 4.000 frame, 1 epoch, trunk đóng băng | 0.636 | 0.741 (0.55) | 0.45 / 0.82 / 0.59 | 0.85 | 0.70 | 0.66 | 0.16 | 0.31 | 0.72 | 0.69 | 0.83 | 0.77 | 0.68 | 3.6 |
| **SAM 3.1 fine-tune ft2: + 4.000 frame còn lại (đủ 8.000 weak), tiếp từ ft1** | **0.659** | **0.753 (0.57)** | 0.45 / 0.84 / 0.59 | 0.86 | 0.70 | 0.65 | 0.23 | 0.41 | 0.74 | 0.70 | 0.83 | 0.77 | 0.72 | 3.8 |
| *YOLOE-26 l fine-tune 8.000 frame weak, 13 epoch (mục 3b)* | *0.770* | | | | | | *0.48* | | | | | | | *0.04* |
| *YOLOE-26 l v2 (65.597 frame + nhãn giả, mục 3c)* | *0.788* | *0.822 (0.29)* | *0.86 / 0.79 / 0.82* | *0.91* | *0.78* | *0.75* | *0.44* | *0.71* | *0.87* | *0.84* | *0.86* | *0.89* | *0.84* | *0.04* |

Đọc kết quả:

- **Fine-tune có tác dụng rõ: +12,6 điểm mAP50 (0,510 → 0,636), F1 +10 điểm** chỉ với 4.000 frame, 1 epoch, 2 giờ, không
  đụng tới backbone. Ba lớp "không khớp chữ" là chỗ lên nhiều nhất: barrier 0,48 → 0,68, construction vehicle 0,12 → 0,31,
  trailer 0,06 → 0,16; car 0,73 → 0,85, cọc tiêu 0,61 → 0,77. Loss train giảm 192 → 139 (cửa sổ 400 bước) và chưa phẳng.
- **Vẫn kém YOLOE fine-tune 13–15 điểm** (0,636 so với 0,770 cùng cỡ tập weak; 0,788 v2) với **90 lần thời gian suy luận**
  (3,6 s so với 0,04 s / ảnh; ~1 s khi GPU rảnh) và 7 GB VRAM. Lý do: mới 1 epoch trên 4.000 frame, trunk đóng băng, lr
  thấp; YOLOE train 13 epoch toàn mạng. Trailer / construction vehicle còn cách xa (0,16 / 0,31 so với 0,44 / 0,71).
- Điểm của bản fine-tune lệch lên (ngưỡng F1 tốt nhất 0,55; ở 0,30 recall 0,82 nhưng precision 0,45): nếu dùng phải chỉnh
  ngưỡng gợi ý / tự duyệt, không dùng 0,17 / 0,40 của v2.
- Bộ train của Meta bỏ đầu mask khi `enable_segmentation: false`; checkpoint fine-tune thiếu 24 khoá của đầu mask, chấm box
  không bị ảnh hưởng (box lấy từ decoder), `eval_sam3.py --fill-from` bù lại từ trọng số gốc khi cần mask.
- ft2 (thêm 4.000 frame còn lại, tổng 8.000 frame như YOLOE mục 3b, thêm 2 giờ): 0.636 → **0.659** (trailer 0.16 → 0.23,
  construction vehicle 0.31 → 0.41, barrier 0.68 → 0.72); vẫn kém YOLOE cùng 8.000 frame (0.770) 11 điểm.

### Ở miền chưa thấy: BDD100K và KITTI (thêm 16/10 tối)

Câu hỏi của Kiên: SAM 3.1 học trên dữ liệu khổng lồ mà thua v2, vậy v2 có overfit không? Overfit theo nghĩa hẹp thì không
(0.788 là trên nuImages val v2 chưa thấy), nhưng v2 có thể **chuyên hoá theo miền** nuImages. Đo cùng tập con, cùng bộ chấm
`tools2d/generalize.py` (AP50; `tools2d/sam3_finetune/eval_domains.py`, `eval/results/sam3ft_domains/domains.md`). BDD100K
chưa từng dùng để train mô hình nào trong bảng; KITTI thì v2 đã học nhãn giả trên ảnh KITTI train (không nhãn thật).

| Mô hình | BDD val 1.000 ảnh (6 lớp) | BDD ngày (551) | **BDD đêm (388)** | BDD mưa (79) | KITTI val 500 ảnh (3 lớp) |
|---|---|---|---|---|---|
| YOLOE-26 l gốc (zero-shot) | 0.402 | 0.460 | 0.231 | 0.444 | 0.508 |
| YOLOE v2 (sản phẩm) | 0.486 | 0.539 | 0.347 | 0.442 | **0.712** |
| **SAM 3.1 gốc (zero-shot)** | 0.602 | 0.648 | **0.524** | **0.672** | 0.567 |
| SAM 3.1 ft1 (4.000 frame nuImages) | **0.613** | **0.659** | 0.482 | 0.613 | 0.607 |
| SAM 3.1 ft2 (8.000 frame nuImages) | 0.601 | 0.646 | 0.484 | 0.544 | 0.612 |

AP50 từng lớp trên BDD (car · truck · bus · pedestrian · bicycle · motorcycle): v2 0.69 · 0.50 · 0.44 · 0.58 · 0.32 · 0.39;
SAM 3.1 gốc 0.79 · 0.67 · 0.75 · 0.69 · 0.25 · 0.46; ft2 0.75 · 0.57 · 0.69 · 0.68 · 0.32 · 0.59.

- **Ý của Kiên đúng một phần:** ở miền chưa thấy, **SAM 3.1 zero-shot hơn v2 12 điểm trên BDD và 18 điểm ban đêm**
  (0.524 so với 0.347), ở mọi lớp trừ xe đạp. v2 khái quát kém hơn nền lớn khi đổi miền (ảnh đêm / mưa của Mỹ); điểm cao
  của v2 trên nuImages / KITTI đến từ việc đã thấy đúng miền đó (nuImages: nhãn thật; KITTI: nhãn giả).
- **Fine-tune SAM 3.1 trên nuImages cũng đánh đổi y như vậy:** nuImages +15 điểm, BDD tổng gần như không đổi, nhưng **BDD
  đêm −4 điểm, mưa −6 đến −13 điểm** (nuImages ít ảnh đêm), KITTI +4. Càng train nhiều nuImages (ft1 → ft2) càng mất ở mưa.
- **Hệ quả cho sản phẩm:** detector v2 vẫn đúng cho miền đã biết (nuScenes / nuImages / KITTI, nhanh 90 lần). Cho miền lạ
  (đêm, nước khác) SAM 3.1 gốc là **giáo viên / người gán nhãn máy** tốt nhất đang có — dùng để sinh nhãn cho vòng active
  learning (mục 3b) rồi train lại v2 cho miền đó, thay vì dùng SAM 3.1 làm detector chạy thường xuyên. Đã thử trên BDD đêm:
  nhãn máy v2 ∪ SAM 3.1 ft2 lấy lại ~90% mức tăng của nhãn người (mục dưới; SAM gốc làm nhãn máy kém hơn ft2).
- Lưu ý: BDD vẽ người lái (rider) riêng, quy ước dự án gộp vào xe; generalize gộp rider vào box xe máy / xe đạp chồng nhiều
  nhất, nhưng lớp xe đạp / xe máy vẫn nhiễu. SAM 3.1 dùng cụm từ của config, chỉ hỏi các lớp có trong tập (BDD 6, KITTI 3).
- Kết luận: **sản phẩm giữ YOLOE v2 làm detector**; SAM 3.1 (gốc, không fine-tune) dùng làm nguồn nhãn máy cho miền mới.
  Fine-tune SAM 3.1 có ích khi taxonomy lạ (barrier / construction vehicle) nhưng làm mất phần khái quát ở đêm / mưa.

### Active learning nhiều vòng và nhãn máy thay người gán (thêm 17–18/10)

Mục 3d (13/10): 300 ảnh BDD đêm có nhãn thật, chọn bằng active learning (AL), đưa BDD đêm từ 0.364 lên 0.477. Hai câu hỏi tiếp:
(1) **máy gán nhãn** cho đúng 300 ảnh đó thay người thì sao; (2) **vòng 2** — AL chọn thêm 300 ảnh bằng mô hình sau vòng 1 —
có lợi tiếp không, và lợi do AL chọn ảnh hay chỉ do có thêm ảnh. Cùng công thức train g2 (8.000 frame nuImages + nhãn giả
KITTI / dashcam, ảnh BDD lặp 3 lần), cùng bộ chấm, 1 seed; hàng đợi `tools2d/da_more.py` (lượt `prep_al`, `sam3label`,
`train`). Nhãn máy: v2 (điểm ≥ 0.5) và SAM 3.1 (≥ 0.55; `tools2d/sam3_finetune/label_sam3.py`), ghép **hợp** (box SAM không
trùng box v2 cùng lớp) hoặc **đồng thuận** (`fuse=agree`: WBF cặp box hai mô hình cùng thấy ở ngưỡng thấp; box một mô hình
cần v2 ≥ 0.5 hoặc SAM ≥ 0.7). P / R của nhãn máy so với nhãn thật BDD.

| Lượt | Ảnh BDD đêm thêm (nhãn) | BDD đêm | BDD | BDD mưa | BDD người | BDD moto | nuImg 2k | KITTI | held-out | phan 1 @0,30 |
|---|---|---|---|---|---|---|---|---|---|---|
| g2 (không thêm) | — | 0.364 | 0.475 | 0.456 | 0.582 | 0.339 | 0.786 | 0.725 | 0.596 | 85,1% |
| L_rand | 300 ngẫu nhiên (người) | 0.460 ▲ | 0.497 ▲ | 0.491 ▲ | 0.604 ▲ | 0.357 | 0.782 | 0.728 | 0.600 | 85,1% |
| L_al | 300 AL (người) | 0.477 ▲ | 0.519 ▲ | 0.524 ▲ | 0.652 ▲ | 0.376 ▲ | 0.777 ▼ | 0.723 | 0.597 | 84,9% |
| L_pl | 300 AL (máy: v2 ∪ SAM ft2; P 0.62 · R 0.65) | 0.465 ▲ | 0.507 ▲ | 0.515 ▲ | 0.622 ▲ | **0.386** ▲ | 0.771 ▼ | **0.735** ▲ | 0.593 | 84,9% |
| L_pl2 | 300 AL (máy: v2 ∪ SAM gốc; P 0.69 · R 0.64) | 0.426 ▲ | 0.504 ▲ | 0.490 ▲ | 0.640 ▲ | 0.383 ▲ | 0.776 ▼ | 0.725 | 0.598 | 84,1% ▼ |
| L_pl3 | 300 AL (máy: v2 ⋂ SAM ft2 đồng thuận; P 0.72 · R 0.57) | 0.463 ▲ | 0.509 ▲ | 0.506 ▲ | 0.628 ▲ | 0.385 ▲ | 0.779 | 0.729 | 0.591 ▼ | 84,1% ▼ |
| L_rand2 | 600 ngẫu nhiên (người) | 0.477 ▲ | 0.508 ▲ | 0.500 ▲ | 0.615 ▲ | 0.369 ▲ | 0.776 ▼ | 0.726 | 0.589 ▼ | 85,3% |
| **L_al2b** | **600 AL, 2 vòng (người)** | **0.518** ▲ | **0.524** ▲ | **0.530** ▲ | **0.658** ▲ | **0.401** ▲ | **0.786** | 0.729 | 0.594 | **87,0%** ▲ |

▲ / ▼: lệch khỏi g2 hơn mức nhiễu giữa hai seed (g2 so với g2s1; BDD đêm 0.024).

- **AL tiết kiệm một nửa công gán nhãn:** 300 ảnh chọn bằng AL cho BDD đêm 0.477, đúng bằng 600 ảnh ngẫu nhiên (L_rand2 0.477).
  Ở cùng 600 ảnh, AL 2 vòng hơn ngẫu nhiên **+0.041** (0.518 so với 0.477, lớn hơn mức nhiễu 0.024).
- **Vòng 2 có lợi tiếp:** 300 ảnh AL thứ hai (chọn bằng mô hình L_al) thêm +0.041 ở BDD đêm; 300 ảnh ngẫu nhiên thứ hai chỉ thêm
  +0.017. BDD ngày / mưa, người, xe máy và phan 1 (87,0%) cùng tăng; miền cũ không mất (nuImg 0.786 = g2, held-out trong nhiễu).
- **Nhãn máy lấy lại ~90% mức tăng của nhãn người** (L_pl +0.101 so với L_al +0.113 ở BDD đêm) và ngang nhãn người trên ảnh ngẫu
  nhiên; chênh rõ nhất ở lớp người (−3 điểm).
- **Recall của nhãn máy quan trọng hơn precision:** SAM gốc cho nhãn sạch hơn ft2 (P 0.69 so với 0.62) nhưng sót xe đạp (BDD xe
  đạp 0.343 so với 0.396), mô hình train ra kém hơn (BDD đêm 0.426 so với 0.465). Ghép đồng thuận nâng P lên 0.72 nhưng R tụt
  0.57, kết quả ngang ghép hợp (0.463 so với 0.465). Giữ: v2 ∪ SAM 3.1 ft2.
- Hệ quả cho sản phẩm: vòng "máy chọn frame yếu → người (hoặc máy, khi chưa có người) gán nhãn → train lại" đáng làm nhiều vòng;
  mỗi vòng 300 ảnh ≈ 2,5 giờ train trên 3090. Chưa đưa vào sản phẩm (Kiên, 17/10: để sau). Giới hạn: 1 seed, một miền (BDD đêm).

### So sánh các bản mô hình 2D trong sản phẩm, v0 → v4 (thêm 18/10)

Năm bản trong ô "Mô hình 2D" (và v1 mini) chấm lại cùng một bộ chấm, cùng tập (lượt `baseline` của `tools2d/da_more.py`;
v0 hỏi bằng tên 10 lớp như sản phẩm). Cùng kiến trúc YOLOE-26-L, cùng tốc độ (~0.07 s / ảnh trên 3090). AP50; phan 1 chỉ để
chấm.

| Bản | Là gì | Held-out nuSc | KITTI | nuImg 2k | BDD | BDD đêm | BDD mưa | BDD người | BDD moto | phan 1 @0,30 | Box thừa phan 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v0 | YOLOE-26-L gốc, zero-shot | 0.266 | 0.528 | 0.407 | 0.386 | 0.264 | 0.386 | 0.491 | 0.224 | 50,6% | 260 |
| v1 mini | v0 + linear probe nuImages (chỉ lớp cuối) | 0.305 | 0.566 | 0.504 | 0.429 | 0.303 | 0.411 | 0.552 | 0.288 | 70,2% | 76 |
| v1 | v0 fine-tune toàn mạng trên nuImages | 0.585 | 0.691 | 0.774 | 0.467 | 0.355 | 0.441 | 0.585 | 0.357 | 84,5% | 108 |
| v2 | v1 + nhãn giả KITTI / dashcam Việt Nam, tăng cường mạnh (mặc định) | **0.596** | 0.725 | **0.786** | 0.475 | 0.364 | 0.456 | 0.582 | 0.339 | 85,1% | **49** |
| v3 | v2 + 600 ảnh BDD đêm chọn bằng AL 2 vòng (nhãn người) | 0.594 | 0.729 | **0.786** | **0.524** | **0.518** | **0.530** | **0.658** | **0.401** | **87,0%** | 66 |
| v4 | v2 + 300 ảnh BDD đêm AL, nhãn máy v2 ∪ SAM 3.1 | 0.593 | **0.735** | 0.771 | 0.507 | 0.465 | 0.515 | 0.622 | 0.386 | 84,9% | 54 |

- Mỗi bước có lợi rõ: v0 → v1 (+0.32 held-out, +0.37 nuImg) là fine-tune; v1 → v2 là khái quát (KITTI +0.034, box thừa
  phan 1 108 → 49); v2 → v3 là miền đêm / mưa (+0.154 BDD đêm) mà không mất miền cũ (nuImg, held-out trong mức nhiễu).
- v1 mini chỉ hơn v0 (linear probe không đủ cho taxonomy nuScenes); không nên dùng.
- Dùng: v2 mặc định; v3 cho video ban đêm / mưa (ngang v2 ở miền cũ); v4 khi không có người gán nhãn miền mới; v0 khi
  cần lớp ngoài 10 lớp chuẩn (hoặc SAM 3.1, chính xác hơn nhưng chậm hơn ~25 lần).

## 4. QA Agent

QA Agent chấm rủi ro cho từng box. Box rủi ro thấp được duyệt theo lô, còn người duyệt chỉ xem kỹ các box bị gắn cờ.

**Công thức rủi ro 2D** (`src/agents/nodes/risk.py`, trọng số dò lại 04/10 trên dev):

```
risk = 0.60 · (1 − score) + 0.25 · LiDAR + 0 · thời gian + 0.15 · hình học
```

- **LiDAR:** box không có điểm LiDAR, hoặc cỡ box không hợp với độ sâu đo được.
- **Thời gian:** trọng số 0 vì không giúp xếp hạng, nhưng cờ `FLICKER` (vật chỉ loé ở một ảnh) vẫn giữ box ngoài nhóm duyệt lô.
- **Hình học:** box chiếm hơn 35% ảnh → 1.0 (`BOX_TOO_LARGE`); tỉ lệ rộng / cao ngoài khoảng của lớp → 0.7
  (`ASPECT_RATIO_ABNORMAL`; ví dụ car 0.5–5.0, pedestrian 0.12–1.1, barrier 0.3–14.0). Box chạm mép ảnh (≤ 4 px) bỏ
  qua quy tắc tỉ lệ vì vật bị cắt.
- Box có bất kỳ mã lỗi nào: rủi ro tối thiểu 0.17, nên không bao giờ bị duyệt theo lô.
- Mức: low < 0.17 ≤ medium < 0.40 ≤ high.

Biểu đồ: [QA Agent](figures.ipynb) (mục 10 trong notebook).

**QA 3D: kiểm chứng box bằng camera** (dev 3 scene, mỗi mô hình dùng ngưỡng điểm riêng):

| Mô hình | Số box | Tỉ lệ tự duyệt | Precision nhóm tự duyệt | Recall bắt box sai | Precision cờ | Tỉ lệ box sai | Vật bị sót |
|---|---|---|---|---|---|---|---|
| PointPillars | 2668 | 0.536 | **0.948** | 0.881 | 0.443 | 0.234 | 1514 / 3559 |
| SSN | 3468 | 0.432 | 0.920 | **0.909** | **0.607** | 0.379 | 1405 / 3559 |
| CenterPoint pillar | 3640 | 0.481 | 0.920 | 0.866 | 0.478 | 0.286 | 962 / 3559 |
| **CenterPoint voxel** | 3697 | 0.512 | 0.931 | 0.863 | 0.457 | 0.259 | **818 / 3559** |
| FCOS3D | 4111 | 0.529 | 0.798 | 0.722 | 0.590 | 0.385 | 1029 / 3559 |
| PGD | 3304 | 0.587 | 0.872 | 0.744 | 0.526 | 0.293 | 1222 / 3559 |

Với CenterPoint voxel:

- **Tự duyệt:** một nửa số box được tự duyệt, và 93% trong số đó đúng.
- **Bắt lỗi:** QA bắt được 86% box sai.
- **Vật bị sót:** mô hình này sót ít vật nhất.

**QA 2D: các cấu hình xử lý sau detector** (test 20 scene, cùng detection zero-shot):

| Cấu hình | mAP50 | P | R | F1 | Box xem tay | Box sai lọt duyệt lô | Recall cờ | Precision cờ | s / keyframe |
|---|---|---|---|---|---|---|---|---|---|
| **Mặc định** | 0.296 | 0.486 | 0.524 | 0.504 | 1707 | 1632 | **0.452** | 0.790 | **0.044** |
| + optical flow cho QA temporal | 0.296 | 0.486 | 0.524 | 0.504 | 1059 | 2082 | 0.301 | 0.848 | 0.143 |
| + tính lại score theo sweep (mean) | 0.283 | **0.582** | 0.482 | **0.527** | 648 | 1400 | 0.248 | 0.711 | 0.047 |
| flow + mean | 0.292 | 0.542 | 0.506 | 0.523 | 492 | 1906 | 0.171 | 0.801 | 0.139 |
| flow + linked | **0.304** | 0.453 | **0.546** | 0.495 | 1415 | 2319 | 0.346 | **0.866** | 0.144 |

Cấu hình mặc định giữ recall cờ cao nhất, tức là ít lỗi lọt qua nhóm duyệt lô nhất. "Tính lại score" giảm số box phải
xem tay từ 1707 xuống 648 nhưng làm sót thêm vật, nên chỉ để làm tuỳ chọn.

**QA 2D với detector fine-tune toàn mạng, trước và sau khi dò lại** (04/10, test 20 scene, 795 keyframe, 9241 box):

| Chỉ số | QA cũ | QA mới |
|---|---|---|
| Nhóm low (duyệt theo lô): số box | 7573 (82%) | 3138 (34%) |
| Nhóm low: tỉ lệ sai | 47.8% | **8.9%** |
| Box sai lọt qua duyệt theo lô | 3621 | **280** |
| Box phải xem tay | 1668 | 6103 |
| Recall cờ / precision cờ | 0.254 / 0.737 | **0.942** / 0.749 |
| Nhóm high: số box / tỉ lệ sai | 13 / 92% | 2300 / 95% |
| Đề xuất RECOVERED_BY_TRACK / trùng vật sót | 627 / 37 | 0 / 0 |

Risk cũ xếp box sai không hơn gì score của detector (AUC 0.841 cả hai); risk mới đạt 0.916 nhờ dùng số điểm LiDAR
trong box (box 0 điểm sai 96%) và ngưỡng khớp với score của detector mới. QA không làm đổi mAP / P / R / F1. Đổi lại
người duyệt phải xem 66% số box, vì detector ra 52% box sai so với nhãn gốc. Chi tiết: `eval/results/qa_tuning.md`.

## 4b. Metric sản phẩm 2D đo trên nhãn vẽ tay (thêm 15/10; số sửa 15/10 tối: thêm bước gộp box như sản phẩm)

Metric sản phẩm (docs/metric-danh-gia.md) đo bằng số thao tác annotator phải làm, không bằng mAP. `tools2d/metric_sim.py`
chạy detector v2 → gộp box trùng (`fuse_detections`, như `DetectorEnsemble`) → QA Agent (không LiDAR, không sweep) trên
**2.000 ảnh nuImages val** (15.756 vật) rồi mô phỏng người duyệt chuẩn: box medium / high được xem và sửa đúng theo nhãn
gốc, box low duyệt theo lô, gợi ý được xem và nhận nếu trùng vật chưa có box, vật còn thiếu thì vẽ thêm. Số liệu:
`eval/results/metric_sim/metric_sim.md` (bản đầu không có bước gộp box cho WR 66.6% / 52.3% / 13.9%; số dưới là bản có gộp).

| Ngưỡng medium / high | Tải kiểm tra | Vẽ thêm | Xoá | Đổi lớp | Chỉnh box | **WR** | Box sai lọt | Vật sót không nhắc | **Lỗi lọt** |
|---|---|---|---|---|---|---|---|---|---|
| 0.10 / 0.30 | 72.1% | 2307 | 1606 | 235 | 1206 | 66.0% | 52 | 2068 | 13.5% |
| **0.17 / 0.40 (config)** | **51.4%** | 2349 | 1495 | 193 | 1012 | **68.0%** | 205 | 2068 | **14.4%** |
| 0.25 / 0.50 | 37.1% | 2412 | 1271 | 130 | 684 | 71.5% | 492 | 2068 | 16.2% |
| 0.35 / 0.60 | 24.1% | 2489 | 685 | 53 | 277 | 77.8% | 1155 | 2068 | 20.5% |

- So với ngưỡng đã chốt: WR 2D 68.0% **đạt** (≥ 50%), tải kiểm tra 51.4% **chưa đạt** (≤ 50%, sát ngưỡng), lỗi lọt 14.4%
  **chưa đạt** (≤ 5%).
- Phần lỗi lọt gần như toàn bộ là vật máy không thấy (13.1%: không box, không gợi ý nào chạm tới IoU ≥ 0.3), nhiều nhất ở
  pedestrian (703 vật phải vẽ thêm), car (580), barrier (406), cọc tiêu (258). Theo cỡ vật: box cao < 16 px sót 31.5%,
  16–32 px 20.9%, 32–64 px 13.2%, 64–128 px 8.7%, ≥ 128 px 5.6% — nuImages gán cả vật rất nhỏ / bị che. Ngưỡng rủi ro chỉ
  đổi được phần box sai lọt (52 → 1155) và tải kiểm tra; QA không bù được recall của detector.
- Nới ngưỡng lên 0.25 / 0.50 cho tải kiểm tra 37% và WR 71.5% với lỗi lọt +1.8 điểm, là điểm đáng cân nhắc trên dev.
- Khác với mục 4 (nuScenes, box 3D chiếu xuống, tải kiểm tra 66%): trên nhãn vẽ tay tải kiểm tra thấp hơn vì detector
  khớp nhãn hơn; số này mới là số nên dùng cho 2D ảnh.

**Giảm lỗi lọt bằng detector (biến thể qua `--set`, cùng 2.000 ảnh, ngưỡng rủi ro config):**

| Biến thể | Detector s / ảnh | Tải kiểm tra | WR | Vật sót không nhắc | Lỗi lọt | Lỗi lọt ở 0.10 / 0.30 |
|---|---|---|---|---|---|---|
| Mặc định (ngưỡng detector 0.10, gợi ý từ 0.15) | 0.05 | 51.4% | 68.0% | 2068 (13.1%) | 14.4% | 13.5% (tải 72%) |
| Gợi ý từ 0.05 (ngưỡng detector 0.05) | 0.04 | 61.5% | 71.4% | 1316 (8.4%) | **9.7%** | 8.7% (tải 78%) |
| Lưới ô 2×2 (`yoloe.tiles: 2`) | 0.14 | 49.5% | 65.6% | 1571 (10.0%) | 12.4% | 10.6% (tải 68%) |
| Lưới ô 2×2 + gợi ý từ 0.05 | 0.13 | 61.3% | 68.5% | 957 (6.1%) | **8.5%** | **6.7%** (tải 76%) |

- Hạ ngưỡng gợi ý xuống 0.05 là cách rẻ nhất: 2.7 lần số gợi ý (2.578 → 6.949) đổi lấy lỗi lọt 14.4% → 9.7% và WR +3.4
  điểm (vật được "nhận gợi ý" thay vì vẽ tay), giá là tải kiểm tra 51% → 62%.
- Lưới ô 2×2 thêm 1.930 box (nhiều box thừa: xoá 1.495 → 2.484) nên WR giảm, chỉ có ích khi đi kèm gợi ý 0.05; vật sót
  < 16 px giảm từ 31.5% xuống 11.1%.
- **Không biến thể nào qua ngưỡng lỗi lọt 5%**: thấp nhất 6.7% với tải kiểm tra 76%. Sàn còn lại (957 vật, 6.1%) là vật
  detector không thấy ở bất kỳ ngưỡng nào, chủ yếu 16–64 px. Muốn qua 5% phải tăng recall detector với vật nhỏ (train ở
  imgsz lớn hơn / ảnh cắt) hoặc nhóm chấp nhận tải kiểm tra ~75%. Chưa đổi mặc định sản phẩm; gợi ý 0.05 là lựa chọn
  khi dự án ưu tiên không sót.

## 5. Lan truyền nhãn 2D

Đo lại ngày 14/10/2026 cho đủ 6 lựa chọn trên giao diện, với detector mặc định hiện tại (YOLOE-26-L đa miền, "v2").
Số đo cũ với detector zero-shot và v1 (gồm cả OC-SORT) giữ ở [tracking.md](../results/tracking.md); không so trực tiếp
với số ở đây vì detector khác nhau.

### 5.1 Tracker làm gì

Người duyệt xong keyframe K. Tracker mang từng vật đã duyệt đi qua mọi ảnh camera 12 Hz nằm giữa K và các keyframe sau
(tối đa 10 keyframe, tức 5 giây). Ở mỗi ảnh có ba bước:

```
box đã duyệt ở keyframe K
  │  với mỗi ảnh 12 Hz tiếp theo
  ├─ ① Dự đoán   vật đã dịch tới đâu?         vận tốc không đổi │ optical flow │ DAM4SAM
  ├─ ② Ghép      box dự đoán ứng box YOLO nào? IoU một lượt │ ByteTrack │ BoT-SORT
  └─ ③ Quản lý   giữ hay dừng track            chung cho mọi lựa chọn
  ▼
keyframe đích: ghi box YOLO đã ghép, mang ID + lớp người đã chốt; không ghép được thì không ghi
```

YOLO không tham gia bước ①: box của nó có sẵn trong cache từ lúc tự gán nhãn, tracker chỉ đọc để ghép. Box ghi ra luôn
là box YOLO, nên chất lượng detector đặt trần cho mọi lựa chọn lan truyền.

### 5.2 Lấy phần nào của phương pháp nào

| Bước | Phương pháp (bài gốc) | Phần dùng trong sản phẩm | Phần không dùng / thay bằng |
|---|---|---|---|
| ① | Vận tốc không đổi (mô hình chuyển động của SORT, Bewley 2016) | Dời box theo vận tốc trong ảnh đo từ các ảnh trước; mỗi ảnh không ghép được, vận tốc giảm ×0.8 | Bộ lọc Kalman |
| ① | Optical flow: OpenCV DIS (Kroeger 2016), theo ý tưởng Deep Feature Flow (Zhu 2017) | Trường dịch chuyển từng điểm ảnh giữa hai ảnh liền nhau (nửa độ phân giải, CPU). Mỗi cạnh box dời theo trung vị flow của dải lõi sát cạnh đó, nên box to ra / nhỏ lại theo vật | Lan truyền feature map như bài gốc (phải huấn luyện lại detector) |
| ① | DAM4SAM (Videnović 2024) = SAM 2.1 + bộ nhớ nhận biết vật gây nhiễu | Tách mask của từng vật ở ảnh mới theo bộ nhớ ngoại hình; box dự đoán = hộp bao mask. Chỉ xử lý keyframe và mỗi ảnh 12 Hz thứ 3 (stride 3), mã hoá ảnh một lần cho mọi vật, fp16. SAM mất vật thì dự đoán theo vận tốc | Mask không thành nhãn ra; không dùng vot-toolkit |
| ② | IoU một lượt (SORT) | Ghép box dự đoán với box YOLO trùng nhiều nhất (IoU ≥ 0.3) | — |
| ② | ByteTrack (Zhang 2022) | Ghép hai lượt: box YOLO điểm ≥ 0.30 trước; box điểm thấp chỉ cho track còn thiếu và phải trùng IoU ≥ 0.5, để box mờ không giành track của vật rõ | Kalman (đã có bước ①) |
| ② | BoT-SORT (Aharon 2022) | ByteTrack + ngoại hình: chi phí ghép = min(1 − IoU, khoảng cách ngoại hình), chỉ xét khi hai box đủ gần. Bù chuyển động camera (ORB + RANSAC) ở ảnh không có flow | Mạng ReID huấn luyện riêng → đặc trưng màu (histogram HSV + ảnh xám 6×6), chạy CPU |
| ③ | Chung | Khoá lớp người đã chốt theo track; dừng track sau 6 ảnh liền không ghép được, khi vật ra khỏi khung (nhìn thấy < 30%) hoặc box < 6 px | — |

6 lựa chọn trên giao diện là các tổ hợp của bước ① và ②:

| Lựa chọn trên giao diện | ① Dự đoán | ② Ghép |
|---|---|---|
| **Optical flow + ByteTrack** (mặc định) | flow ở mọi ảnh | ByteTrack |
| Optical flow + BoT-SORT | flow ở mọi ảnh | BoT-SORT (chỉ phần ngoại hình có tác dụng; flow đã bù chuyển động camera) |
| Optical flow + DAM4SAM | flow cho mọi track; DAM4SAM chỉ cho track đang mất box YOLO (thường là bị che) | ByteTrack |
| DAM4SAM + ByteTrack | DAM4SAM | ByteTrack |
| **DAM4SAM + BoT-SORT** ("Chính xác") | DAM4SAM; SAM mất vật: vận tốc + bù chuyển động camera | BoT-SORT |
| Vận tốc không đổi + IoU | vận tốc | IoU một lượt |

### 5.3 Cách đo

- **Thí nghiệm "keyframe hoàn hảo":** nhãn gốc nuScenes ở keyframe 0, 5, 10… đóng vai nhãn người đã duyệt; lan truyền
  tối đa 10 keyframe; so với nhãn gốc của cùng vật ở các keyframe sau (IoU ≥ 0.5).
- **Dữ liệu:** held-out 20 scene val (795 keyframe, 4,583 ảnh CAM_FRONT 12 Hz), không dùng để chọn tham số.
- **Máy:** RTX 3090, giới hạn 45% VRAM, chạy song song với worker của bản web. Thời gian đã trừ lúc nhường GPU cho web.
- **Chỉ số theo dõi đối tượng** (định nghĩa TrackEval; nhãn gốc chỉ gồm vật có ở keyframe bắt đầu): HOTA, AssA (giữ
  đúng ID), IDF1, MOTA.
- **Khối lượng việc** (đếm trên box sản phẩm thật sự ghi ra, xem mục 1):
  - Thao tác sửa = box sai (xoá) + box nhảy sang vật khác (sửa) + vật còn trong ảnh mà không có nhãn (vẽ lại).
  - **WR** = 1 − thao tác sửa / số vật còn trong ảnh. Gán tay tương ứng WR = 0: vẽ lại mọi vật ở mọi keyframe.

### 5.4 Kết quả (held-out 20 scene, detector v2)

| Lựa chọn | HOTA | AssA | IDF1 | MOTA | Box đúng | Box sai | Nhảy vật | Vật thiếu nhãn | Thao tác sửa / vật | **WR** | Thời gian |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Optical flow + ByteTrack** (mặc định) | **0.645** | 0.796 | 0.819 | 0.658 | 4038 | 581 | 215 | 747 | 1543 / 5208 | 70.4% | 269 s (×1) |
| Optical flow + BoT-SORT | **0.645** | 0.798 | **0.821** | **0.659** | 4063 | **566** | **192** | 753 | 1511 / 5208 | 71.0% | 281 s (×1.05) |
| **DAM4SAM + BoT-SORT** ("Chính xác") | **0.645** | **0.802** | **0.821** | 0.650 | 4138 | 578 | 204 | 690 | **1472 / 5206** | **71.7%** | 978 s (×3.6) |
| DAM4SAM + ByteTrack | 0.634 | 0.788 | 0.809 | 0.623 | 4115 | 580 | 239 | 690 | 1509 / 5206 | 71.0% | 839 s (×3.1) |
| Optical flow + DAM4SAM | 0.628 | 0.771 | 0.805 | 0.615 | **4188** | 673 | 472 | **543** | 1688 / 5210 | 67.6% | 481 s (×1.8) |
| Vận tốc không đổi + IoU | 0.614 | 0.796 | 0.766 | 0.549 | 3737 | 609 | 317 | 896 | 1822 / 5155 | 64.7% | **33 s** (×0.12) |

Số vật trong ảnh (mẫu số của WR) chênh nhau vài chục vì lần lan truyền dừng khi mọi track đã dừng.

### 5.5 Đọc kết quả

- **Lan truyền bớt khoảng 70% việc ở các keyframe sau.** Với 100 vật đã duyệt ở keyframe trước, người chỉ phải động tay
  vào khoảng 30 vật ở các keyframe sau thay vì vẽ lại cả 100.
- **Optical flow là bước có tác dụng lớn nhất.** Từ vận tốc + IoU sang flow + ByteTrack: HOTA 0.614 → 0.645, IDF1
  0.766 → 0.819, thao tác sửa −15% (1822 → 1543), vật thiếu nhãn −17%, box nhảy vật −32%.
- **Ba lựa chọn đứng đầu ngang nhau** (HOTA 0.645): flow + ByteTrack, flow + BoT-SORT, DAM4SAM + BoT-SORT. Chênh nhau
  dưới 0.002 HOTA và tối đa 1.3 điểm WR.
- **DAM4SAM giữ được vật bị che:** so với mặc định, vật thiếu nhãn −8% (747 → 690), AssA 0.796 → 0.802, thao tác sửa
  −4.6% (1543 → 1472). Đổi lại chậm ×3.6 và cần GPU.
- **Ngoại hình của BoT-SORT có ích rõ hơn khi đi cùng DAM4SAM.** Với flow, ngoại hình đổi quyết định ở 86 / 9,215 lần
  ghép (0.9%): HOTA không đổi, box nhảy vật 215 → 192, thao tác sửa −2%. Với DAM4SAM, đổi 145 / 3,505 lần ghép (4.1%), và khi SAM mất vật còn có bù chuyển động camera:
  HOTA 0.634 → 0.645, box nhảy vật 239 → 204.
- **Lai flow + DAM4SAM kém hơn cả hai thành phần.** Bắt được nhiều vật nhất (vật thiếu nhãn 543) nhưng box nhảy vật 472,
  gấp 2.2 lần mặc định, nên tổng thao tác sửa nhiều hơn (WR 67.6%). SAM chỉ được gọi sau khi track đã mất box YOLO, lúc
  vật thường đang bị che.
- **Khớp lần đo trước:** cùng detector, đo trên RTX 4050 ngày 10/10: flow + ByteTrack HOTA 0.646, DAM4SAM + BoT-SORT
  0.644 (ở đây 0.645 / 0.645).

### 5.6 Kết luận

- **Giữ mặc định Optical flow + ByteTrack:** ngang nhóm dẫn đầu về HOTA, chạy CPU, nhanh hơn DAM4SAM 3.6 lần.
- **"Chính xác" = DAM4SAM + BoT-SORT:** cho video có nhiều vật bị che khi có GPU; bớt thêm 4.6% thao tác sửa.
- **Ba lựa chọn còn lại không đem lợi:** Optical flow + BoT-SORT gần như trùng mặc định; DAM4SAM + ByteTrack và
  Optical flow + DAM4SAM kém DAM4SAM + BoT-SORT về HOTA, IDF1 và tổng thao tác sửa; vận tốc + IoU kém nhất. Có thể bỏ khỏi giao diện.
- **Chưa đo:** video dashcam Việt Nam (chưa có nhãn theo vật qua các frame).

Số liệu: `eval/results/tracking_v2/heldout.json`, `heldout.md`. Chạy lại: `tools2d/dam4sam.py --stride 3 --gpu-frac 0.45
--yield-to <worker_data>/_busy` trên workspace held-out (lệnh đầy đủ ở `eval/results/tracking.md`).

### 5.7 ReID cho tracker (thêm 15/10, góp ý mentor)

Ngoại hình trong BoT-SORT đang là histogram màu HSV + ảnh thu nhỏ. Thay bằng mạng ReID thật — OSNet x1.0 (Zhou et al.
2019), trọng số torchreid huấn luyện ReID người trên MSMT17 (`src/services/reid_osnet.py`, `propagation.botsort_reid:
osnet`) — và thử thêm cách dùng ReID đúng chỗ của nó: **nhận lại vật đã mất dấu** (`reid_revive`: track dừng vì mất dấu
chờ tối đa 24 ảnh ≈ 2 s; detection rõ không ghép được với track nào, cùng lớp, khoảng cách cosine ≤ 0.3, tâm cách chỗ
thấy cuối ≤ 2 × cạnh dài, thì sống lại với cùng track_id). Cùng bộ chấm và 20 scene held-out như 5.4:

| Cấu hình | Nhãn đúng | Box sai | Đổi ID | Mất dấu | HOTA | IDF1 | Thao tác sửa | WR | Giây |
|---|---|---|---|---|---|---|---|---|---|
| Optical flow + BoT-SORT (màu) — 5.4 | 4107 | 805 | 201 | 601 | 0.645 | 0.821 | 1511 / 5208 | 71.0% | 281 |
| + ReID OSNet thay màu | 4088 | 819 | 219 | 592 | 0.643 | 0.818 | 1537 / 5208 | 70.5% | 719 |
| + nhận lại vật mất dấu (màu) | 4242 | 1029 | 334 | 294 | 0.641 | 0.812 | 1521 / 5215 | 70.8% | 295 |
| + nhận lại vật mất dấu (ReID OSNet) | 4239 | 1047 | 339 | 285 | 0.640 | 0.810 | 1540 / 5215 | 70.5% | 980 |
| DAM4SAM + BoT-SORT (màu) — 5.4 | 4219 | 909 | 238 | 480 | 0.645 | 0.821 | 1472 / 5206 | 71.7% | 978 |
| + ReID OSNet thay màu | 4200 | 910 | 258 | 474 | 0.644 | 0.819 | 1485 / 5206 | 71.5% | 1265 |

- **Thay đặc trưng không đổi gì:** ngoại hình chỉ đổi kết quả ghép 82 / 9.222 lần (màu: 145 / 3.505 với DAM4SAM). Ghép
  từng ảnh bị chốt bởi IoU và optical flow đã dự đoán box đúng chỗ, nên ngoại hình gần như không có việc; OSNet chậm hơn
  2.5 lần vì phải đọc ảnh đủ phân giải và chạy GPU.
- **Nhận lại vật mất dấu đổi "mất dấu" lấy "box sai + đổi ID":** 150 / 205 track chờ được nhận lại, mất dấu 601 → 285
  và vật thiếu nhãn ở keyframe sau 747 → 462, nhưng box sai +230 và đổi ID +120: khoảng một nửa lần nhận lại bám vào vật
  khác cùng lớp đứng gần. Tổng thao tác sửa không đổi (WR 70.5–70.8%). Màu hay OSNet cho kết quả như nhau: trọng số
  ReID người (MSMT17) không phân biệt được hai xe cùng kiểu; chưa có trọng số ReID xe (VeRi / VehicleID) để thử.
- **Kết luận:** giữ histogram màu, `reid_revive` tắt mặc định. Muốn ReID có ích cần (a) trọng số ReID xe, hoặc (b) cách
  đo mà "vật mới" bị phạt nặng hơn "box sai" (metric WR hiện coi hai thứ ngang nhau). Chưa dò ngưỡng ngoại hình chặt hơn
  (0.15), và nếu dò thì phải dò trên dev, không trên held-out.

## 6. Lan truyền nhãn 3D

Tracker 3D ghép box theo khoảng cách tâm (kiểu CenterPoint) và dự đoán vị trí bằng vận tốc mô hình cộng ego pose. Bước
này chỉ dùng dự đoán có sẵn, không chạy lại mô hình.

- P = tỉ lệ box đúng vật.
- R = tỉ lệ vật còn trong tầm có nhãn lan truyền đúng.

Biểu đồ: [Lan truyền 3D](figures.ipynb) (mục 8 trong notebook).

| Cấu hình (test 24 scene) | Box ghi ra | Đúng | Sai | Đổi ID | P | R | F1 | Sai số tâm | Điểm dev |
|---|---|---|---|---|---|---|---|---|---|
| Giữ track 2 keyframe (cũ) | 24771 | 23355 | 946 | **470** | **0.943** | 0.643 | 0.764 | **0.189 m** | 3731 |
| Giữ 3 keyframe | 25047 | 23569 | 962 | 516 | 0.941 | 0.648 | 0.768 | 0.190 m | 3741 |
| **Giữ 4 keyframe (mặc định)** | 25242 | 23731 | 968 | 543 | 0.940 | 0.653 | 0.770 | 0.190 m | **3762** |
| Giữ 6 keyframe | 25418 | 23853 | 972 | 593 | 0.938 | 0.656 | 0.772 | 0.191 m | 3765 |
| + OC-SORT OCR | 25428 | 23872 | 980 | 576 | 0.939 | 0.656 | 0.773 | 0.191 m | 3734 |
| + OCR + ORU | 25446 | **23898** | 979 | 569 | 0.939 | **0.657** | **0.773** | 0.191 m | 3733 |
| chỉ ORU | 24802 | 23382 | 949 | 471 | 0.943 | 0.643 | 0.765 | 0.190 m | 3731 |
| chỉ OCM | 24762 | 23321 | 948 | 493 | 0.942 | 0.642 | 0.763 | 0.189 m | 3731 |

Lan truyền theo vận tốc mô hình (held-out 4 scene):

| Cấu hình | Nhãn đúng | Đổi ID |
|---|---|---|
| Chỉ bù chuyển động xe ego | 3031 | 98 |
| + vận tốc mô hình | 3475 | 67 |
| Mặc định | 3339 | 36 |

Giữ 4 keyframe được chọn theo điểm dev. OCR cho F1 cao hơn một chút trên test, nhưng trên dev lại thấp hơn, nên để tắt;
có thể bật ở tab ⚙ Cài đặt.

## 7. Lịch sử tối ưu

Biểu đồ: [Lịch sử tối ưu](figures.ipynb) (mục 9 trong notebook).

| # | Phương pháp | Phần | Chỉ số quyết định | Trước | Sau | Thời gian thêm | Dùng? |
|---|---|---|---|---|---|---|---|
| 1 | YOLOE-26-L thay YOLO-World | 2D | mAP50 (40 keyframe) | 0.311 | 0.452 | −12% (CPU) | ✅ |
| 2 | Fine-tune toàn mạng YOLOE-26-L trên nuImages (linear probe: 0.366) | 2D | mAP50 test | 0.312 | 0.589 | 0 | ✅ |
| 3 | Ngưỡng giữ box 0.30 | 2D | precision (40 keyframe) | 0.34 | 0.51 | 0 | ✅ |
| 4 | TTA: prompt, lật ảnh, 1600 px | 2D | mAP50 dev | 0.395 | 0.365–0.392 | ×1.5–2 (ước tính) | ❌ |
| 5 | Optical flow khi lan truyền | 2D | nhãn đúng / đổi ID | 2866 / 205 | 3220 / 82 | ×4.2 | ✅ |
| 6 | ByteTrack | 2D | box sai | 960 | 860 | ≈ 0 | ✅ |
| 7 | OC-SORT (OCR) | 2D | điểm lan truyền | 2096 | 2071 | < 2% | ❌ |
| 8 | OC-SORT thêm vào ByteTrack | 2D | điểm lan truyền | 2180 | 2173 | < 2% | ❌ |
| 9 | Optical flow cho QA temporal | 2D | lỗi lọt duyệt lô | 1632 | 2082 | +0.10 s / keyframe | ❌ |
| 10 | Tính lại score theo sweep | 2D | box phải xem tay | 1707 | 648 | +0.003 s / keyframe | tuỳ chọn |
| 11 | Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel | 3D | mAP | 0.578 | 0.637 | ×4.1 | ✅ |
| 12 | Tinh chỉnh theo track | 3D | mAP / NDS | 0.637 / 0.690 | 0.668 / 0.713 | +0.005 s | ✅ |
| 13 | Thêm 2 mô hình camera | 3D | mAP | 0.668 | 0.662 | ×3.1 | ❌ |
| 14 | Kiểm tra chéo 3D bằng 2D | 3D | box sửa đúng / làm hỏng (dev) | — | 14 / 39 | — | ❌ |
| 15 | VESPA: box 3D từ mask 2D + LiDAR | 3D | mAP dev | 0.644 | 0.627 | — | ❌ |
| 16 | VESPA: hướng theo chuyển động, cỡ theo lớp | 3D | NDS | 0.713 | 0.712–0.713 | ≈ 0 | ❌ |
| 17 | Lan truyền 3D theo vận tốc mô hình | 3D | đổi ID (held-out 4) | 98 | 36 | ≈ 0 | ✅ |
| 18 | Giữ track 3D 4 keyframe (ý OC-SORT) | 3D | điểm dev / nhãn đúng test | 3731 / 23355 | 3762 / 23731 | ≈ 0 | ✅ |
| 19 | OC-SORT OCR / ORU / OCM cho 3D | 3D | điểm dev | 3762 | 3731–3734 | ≈ 0 | ❌ |
| 20 | Gộp box 3D chiếu xuống ảnh vào nhãn 2D (01/10, đo lại 6 camera 04/10) | 2D | mAP50 / box phải sửa (test 5742 ảnh) | 0.560 / 23432 | 0.672 / 15184 | cần chạy mô hình 3D; phần gộp trên CPU | ✅ |
| 21 | Hạ điểm ×0.3 cho box chỉ camera thấy mà không có điểm LiDAR | 2D | box phải sửa (test, 6 camera) | 17348 | 15184 | 0 | ✅ |
| 22 | Ngưỡng ghép box 2D với box 3D chiếu: `match_iou` 0.5 → 0.4 | 2D | cặp box trùng / F1 test | 662 / 0.708 | 242 / 0.722 | 0 | ✅ |
| 23 | Toạ độ box trùng hai nguồn = trung bình detector và box 3D chiếu (`box_blend` 0.5) | 2D | mAP50 / F1 ở IoU 0.75 (CAM_FRONT test) | 0.677 / 0.367 | 0.687 / 0.394 | 0 | ✅ |
| 24 | Giữ box detector ≥ 0.8 dù không có điểm LiDAR (`keep_det_score`, sửa box nhấp nháy giữa keyframe) | 2D | recall / box phải sửa (CAM_FRONT test) | 0.800 / 3581 | 0.813 / 3925 | 0 | ✅ (nhãn gốc không gán vật thiếu điểm LiDAR nên số "phải sửa" thiên lệch) |
| 25 | Làm mượt box sweep khi phát video (khớp đường thẳng qua box keyframe, chặn ±20%) | 2D | cặp ảnh giật > 5% (dashcam) | 43.3% | 2.8% | ≈ 0 | ✅ |
| 26 | Dò lại QA Agent 2D cho detector fine-tune toàn mạng | 2D | box sai lọt duyệt theo lô (held-out) | 3621 | 280 | 0 | ✅ (box phải xem tay 18% → 66%) |
| 27 | DAM4SAM + BoT-SORT (luồng "Chính xác") | 2D | HOTA / IDF1 held-out | 0.563 / 0.705 | 0.573 / 0.725 | ×3.4 | tuỳ chọn |
| 28 | BoT-SORT thay ByteTrack sau optical flow | 2D | HOTA held-out | 0.563 | 0.564 | ×1.5 | ❌ |
| 29 | Chọn frame gán nhãn nhắm lớp yếu (active learning, mục 3b) | 2D | mAP50 nuImages val, 8,000 frame, TB 2 seed | 0.709 (ngẫu nhiên) | 0.755 | chấm điểm 30,000 frame ≈ 10 phút / vòng (3090) | thí nghiệm, chưa vào sản phẩm |
| 30 | Đóng băng backbone khi fine-tune (mục 3b) | 2D | mAP50 nuImages val | 0.754 | 0.713 | train −33% | ❌ |
| 31 | Lặp frame có lớp yếu khi fine-tune (mục 3b) | 2D | AP50 trailer, so với đối chứng cùng số bước | 0.437 | 0.482 | train ×1.6 | thí nghiệm; mAP50 chỉ +0.003 so với đối chứng |
| 32 | Fine-tune ít nhãn KITTI khởi đầu từ mô hình nuImages thay vì YOLOE gốc (mục 3b) | 2D | mAP50 KITTI val, 500 frame | 0.669 | 0.644 | 0 | ❌ |
| 33 | Florence-2 làm detector (`<OD>`, large-ft) thay YOLOE (07/10, dev 119 keyframe) | 2D | F1 | 0.572 (YOLOE gốc) | 0.452 | 4.07 s / ảnh (RTX 4050) | ❌ |
| 34 | Florence-2 kiểm lớp trên vùng cắt (07/10, 382 vật held-out) | 2D | tỉ lệ đúng lớp | — | 0.589 (0/40 barrier, 0/40 construction vehicle, 0/22 trailer) | 0.53 s / vùng | ❌ (chỉ dùng được cho car, truck, bus, pedestrian) |
| 35 | Tiền xử lý ảnh đêm chói đèn: gamma, CLAHE, giảm chói (07/10, 4 frame dashcam) | 2D | box xe máy bị chói đèn pha | không có box | không có box | — | ❌ (CLAHE chỉ nâng xe máy sát ống kính không bị chói, 0.16 → 0.51 ở frame 11,0 s) |
| 36 | `track_min_score` 0.1 → 0.05 khi tinh chỉnh theo track | 3D | mAP / NDS test (bộ chấm không AAE) | 0.666 / 0.714 | 0.671 / 0.719 | 0 | ✅ |
| 37 | BEVFusion + tinh chỉnh theo track thay bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel (mục 2b) | 3D | mAP / NDS held-out 23 scene | 0.641 / 0.703 | 0.677 / 0.729 | 1.05 → 0.54 s / keyframe (3090) | ✅ |
| 38 | Thêm bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel vào BEVFusion + track (mục 2b) | 3D | mAP / NDS held-out 23 scene | 0.677 / 0.729 | 0.666 / 0.718 | 0.54 → 1.59 s / keyframe | ❌ |
| 39 | Radar: trộn 50/50 vận tốc xuyên tâm với vận tốc box | 3D | AVE / NDS test (bộ chấm không AAE) | 0.329 / 0.675 | 0.290 / 0.679 | chưa đo | ❌ (lợi nhỏ, chưa đưa vào) |
| 40 | Radar: cứu box điểm thấp có target radar động | 3D | mAP dev | 0.654 | 0.639 | — | ❌ |
| 41 | Radar làm tín hiệu QA | 3D | AUC xếp box sai (test) | 0.837 | 0.827 | — | ❌ |
| 42 | Tinh chỉnh góc xoay ngoại vi LiDAR–camera bằng cạnh ảnh (mục 8b) | nhập dữ liệu | góc lệch còn lại khi lệch 2–3° | 2–3° | 0.4–0.65° | 30–60 s / camera | ✅ (mặc định chỉ cảnh báo khi lệch > 1°) |
| 43 | Tự huấn luyện nhãn giả cho riêng miền KITTI, không dùng nhãn KITTI (mục 3c) | 2D | AP50 KITTI val 3 lớp / BDD val | 0.684 / 0.467 | 0.712 / 0.447 | 2.5 giờ train | ❌ (tụt trên miền khác) |
| 44 | Gộp full + YOLOE gốc zero-shot (mục 3c) | 2D | AP50 BDD val / nuImages val 2k | 0.467 / 0.774 | 0.478 / 0.764 | ×2 | ❌ |
| 45 | Mô hình đa miền: nhãn giả KITTI + dashcam Việt Nam, tăng cường scale / độ sáng (mục 3c) | 2D | AP50 held-out nuScenes 4852 / BDD val (chưa train) | 0.585 / 0.467 | 0.596 / 0.475 | 0 | ✅ mặc định từ 09/10 |
| 46 | DAM4SAM + BoT-SORT thay Optical flow + ByteTrack, detector v2 (mục 5) | 2D | HOTA / WR held-out 20 scene | 0.645 / 70.4% | 0.645 / 71.7% | ×3.6, cần GPU | tuỳ chọn "Chính xác" |
| 47 | Box gợi ý dưới ngưỡng 0.15–0.30, người bấm nhận (mục 3d) | 2D | recall phan 1 / nuImages | 85.1% / 81.2% | 88.6% / 86.4% | 0 | ✅ |
| 48 | Kiểm tra cuối bằng VLM Qwen3-VL-8B (mục 3d) | 2D | xe ngược chiều lóa đèn bắt được / 22 | 7 | 13 | 1.1 s / frame, 17.8 GB | tuỳ chọn, mặc định tắt |
| 49 | Domain adaptation A1–A8: ngưỡng nhãn giả theo lớp, thêm miền, dán vật, ngày → đêm, Mean Teacher, DANN, AdaBN / TENT (mục 3d) | 2D | trung bình AP50 KITTI / nuImages / BDD | v2 | không lượt nào vượt nhiễu seed | 2–4 giờ train / lượt | ❌ |
| 50 | RAG sửa lớp: kNN DINOv2, VLM + quy tắc / ảnh mẫu, visual prompt (mục 3d) | 2D | box sửa đúng − làm hỏng | — | âm ở mọi cách | — | ❌ |
| 51 | 300 ảnh BDD đêm nhãn thật chọn bằng active learning (mục 3d) | 2D | AP50 BDD đêm | 0.364 | 0.477 (ngẫu nhiên 0.460) | 166 phút train | thí nghiệm, chưa thay v2 |
| 52 | ReID OSNet thay histogram màu trong BoT-SORT (mục 5.7) | video | HOTA / WR (held-out 20) | 0.645 / 71.0% | 0.643 / 70.5% | ×2.5 | ❌ |
| 53 | Nhận lại vật mất dấu bằng ngoại hình, màu / OSNet (mục 5.7) | video | mất dấu / box sai / WR | 601 / 805 / 71.0% | 294 / 1029 / 70.8% · 285 / 1047 / 70.5% | ≈ 0 / ×3.5 | ❌ (tắt mặc định) |
| 54 | SAM 2.1 nắn box YOLOE bằng box prompt (mục 3e) | 2D | box IoU < 0.7, nuImages val 1k | 9.5% | 21.7% (tiny) · 23.4% (large) | +0.11 s / ảnh | ❌ |
| 55 | Bấm chọn một điểm: SAM 2.1 tiny → large (mục 3e) | 2D | IoU ≥ 0.5 | 47.8% | 54.5% | ×2.5 | chưa đổi (web chạy CPU) |
| 56 | Open-vocab chạy kèm cho lớp người dùng thêm (`yoloe.extra_open_vocab`) | 2D | — | phải đổi mô hình | tự động | +1 lượt detector | ✅ |
| 57 | Đo metric sản phẩm 2D bằng mô phỏng người duyệt trên nuImages val (mục 4b) | 2D | WR / tải kiểm tra / lỗi lọt | chưa đo | 68.0% / 51.4% / 14.4% (có gộp box; bản đầu 66.6 / 52.3 / 13.9) | — | số nền để tối ưu |
| 58 | So 8 detector zero-shot với nhau, cùng prompt, nuImages val 1k (mục 3f) | 2D | mAP50 | YOLOE-26 l gốc 0.425 | YOLO-World x 0.495 (tốt nhất); fine-tune v2 0.788 | ≈ | nền giữ YOLOE-26 (đã fine-tune); YOLO-World x cho dùng ngay / lớp thêm |
| 59 | Grounding DINO: lớp lấy theo token logit thay ghép cụm từ của transformers (mục 3f) | 2D | mAP50 zero-shot | 0.227 | 0.402 | ≈ | ✅ |
| 61 | SAM 3.1 cùng điều kiện zero-shot (mục 3f) và nắn box / bấm chọn (mục 3e), 16/10 | 2D | mAP50 · bấm chọn IoU ≥ 0.5 | YOLO-World x 0.495 · SAM 2.1 l 54.5% | 0.482 (F1 0.615, cao nhất) · 58.8% | ~1 s / ảnh · ×4–10 | ❌ (giữ v2 và SAM 2.1 tiny) |
| 60 | Giảm lỗi lọt: gợi ý từ 0.05 · lưới ô 2×2 · cả hai (mục 4b) | 2D | lỗi lọt / tải kiểm tra / WR | 14.4% / 51% / 68.0% | 9.7% / 62% / 71.4% · 12.4% / 50% / 65.6% · 8.5% / 61% / 68.5% | ≈ · ×2.6 · ×2.6 | chưa đổi mặc định (không qua 5%) |
| 62 | Fine-tune SAM 3.1 trên 8.000 frame lớp yếu (ft1 4.000 + ft2 4.000), trunk đóng băng (mục 3g), 16/10 | 2D | mAP50 nuImages val 1k (API Meta) | 0.510 (gốc) | 0.636 → 0.659 (v2 0.788) | 4 giờ train; 3.6 s / ảnh | ❌ (giữ v2; nền mạnh cho taxonomy mới) |
| 63 | Dựng box 3D từ box 2D của v2 qua frustum LiDAR, thay / bổ sung mô hình 3D (mục 2c), 16/10 | 3D | mAP / NDS held-out 23 scene | BEVFusion + track 0.684 / 0.734 | 0.254 / 0.245 (thay); 0.597 / 0.675 (trộn vào BEVFusion) | 0.5 s / keyframe CPU | ❌ (chỉ làm gợi ý fill3d) |
| 64 | SAM 3.1 gốc / fine-tune so với v2 ở miền chưa thấy (BDD 1k, KITTI 500; mục 3g), 16/10 | 2D | AP50 BDD / BDD đêm / KITTI | v2 0.486 / 0.347 / 0.712 | SAM gốc 0.602 / 0.524 / 0.567 · ft2 0.601 / 0.484 / 0.612 | ×90 thời gian | ⏳ SAM 3.1 gốc làm nhãn máy cho miền mới (đang thử) |
| 65 | Nhãn máy (v2 ∪ SAM 3.1 ft2) thay nhãn người cho 300 ảnh BDD đêm chọn bằng AL; thử thêm SAM gốc, ghép đồng thuận (mục 3g), 17/10 | 2D | AP50 BDD đêm / BDD | g2 0.364 / 0.475 · nhãn người 0.477 / 0.519 | ft2 hợp 0.465 / 0.507 · SAM gốc 0.426 / 0.504 · đồng thuận 0.463 / 0.509 | 15 phút gán nhãn máy | ✅ v2 ∪ SAM ft2 (≈ 90% mức tăng) |
| 66 | Active learning vòng 2 (thêm 300 ảnh BDD đêm chọn bằng mô hình vòng 1) so với ngẫu nhiên cùng 600 ảnh (mục 3g), 18/10 | 2D | AP50 BDD đêm / BDD / nuImg | ngẫu nhiên 600: 0.477 / 0.508 / 0.776 | 0.518 / 0.524 / 0.786 | 2,5 giờ train / vòng | ✅ AL 300 ảnh = ngẫu nhiên 600 ảnh |
| 67 | Chấm lại v0 / v1 mini / v1 / v2 / v3 / v4 cùng bộ chấm (mục 3g), 18/10 | 2D | AP50 held-out / BDD đêm | v0 0.266 / 0.264 | v2 0.596 / 0.364 · v3 0.594 / 0.518 | 0.3 giờ GPU | ✅ v3 thêm vào sản phẩm, mặc định giữ v2 |

Dòng 20–42 thêm ngày 07/10, gom các tối ưu từ 01/10 đến 07/10 chưa có trong bảng. Nguồn: `eval/results/lidar2d.md` (20–24,
36), `playback_jitter.md` (25), `qa_tuning.md` (26), `tracking.md` (27–28), `label_efficiency_2d.md` (29–32),
`det3d_strong.md` (37–38), `radar.md` (39–41), `calib/README.md` (42). Dòng 33–35 lấy từ thử nghiệm trên laptop ngày 07/10
(`tools2d/eval_vlm.py`, `eval/results/vlm_spike.json`, `data/edge/`), chưa có chi tiết trong report này. Các dòng đo trên
tập khác nhau (ghi ở cột chỉ số), không so chéo giữa các dòng được. Dòng 43–45 thêm 09/10: `eval/results/self_train.md`, `generalize.md`, `det2d_multidomain.json`. Dòng 46 thêm 14/10: `tracking_v2/heldout.json`. Dòng 47–51 thêm 15/10 từ doc dự án ngày 10–13/10 (mục 3d). Dòng 52–57 thêm 15/10: `tracking_v2/heldout.json`, `sam/sam_refine.json`, `metric_sim/metric_sim.json`.

## 8. Thời gian suy luận

Biểu đồ: [Thời gian suy luận](figures.ipynb) (mục 11 trong notebook).

| Bước | GPU laptop (RTX 4050) | CPU |
|---|---|---|
| Detector 2D YOLOE-26-L, mỗi ảnh | 0.076 s | 3.31 s |
| Toàn pipeline 2D, mỗi keyframe (detect keyframe + 4 sweep, chiếu LiDAR, QA) | ~1 s | detect 17.7 s |
| Xử lý sau detector khi đã có cache, mỗi keyframe | 0.044 s | — |
| Detector 3D mặc định (4 mô hình LiDAR + gộp + track), mỗi keyframe | 2.56 s | không chạy được (cần op CUDA) |
| Toàn pipeline 3D, mỗi keyframe (4 mô hình + kiểm chứng 6 camera) | ~4 s | — |
| Lan truyền 2D, mỗi lần (≤ 10 keyframe, khoảng 60 ảnh 12 Hz) | 1.39 s (0.33 s khi không flow) | — |
| Lan truyền 3D | không đáng kể | không đáng kể |

### Thời gian trước / sau mỗi lần đổi model và tối ưu

| # | Thay đổi | Đơn vị (máy) | Trước | Sau | Thời gian | Chất lượng | Dùng? |
|---|---|---|---|---|---|---|---|
| 1 | Detector 2D: YOLO-World → YOLOE-26-L | s / ảnh (CPU) | 3.75 | 3.31 | −12% | mAP50 0.311 → 0.452 | ✅ |
| 2 | Detector 2D: YOLO26 → YOLOE-26-L | s / ảnh (CPU) | 2.14 | 3.31 | +55% | mAP50 0.398 → 0.452, có lớp barrier | ✅ |
| 3 | YOLOE-26-L zero-shot → fine-tune nuImages | s / ảnh (GPU) | 0.076¹ | 0.076 | không đổi | mAP50 0.312 → 0.589 (linear probe 0.366) | ✅ |
| 4 | Detector 3D: PointPillars → CenterPoint voxel | s / keyframe (GPU) | 0.85 | 0.62 | −27% | mAP 0.473 → 0.578 | ✅ |
| 5 | CenterPoint voxel → + tinh chỉnh theo track | s / keyframe (GPU) | 0.62 | 0.63 | +1% | mAP 0.578 → 0.616 | — |
| 6 | CenterPoint voxel → gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel | s / keyframe (GPU) | 0.62 | 2.55 | ×4.1 | mAP 0.578 → 0.637 | ✅ |
| 7 | Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel → + tinh chỉnh theo track (mặc định) | s / keyframe (GPU) | 2.55 | 2.56 | +0.4% | mAP 0.637 → 0.668 | ✅ |
| 8 | Mặc định → + 2 mô hình camera | s / keyframe (GPU) | 2.56 | 8.01 | ×3.1 | mAP 0.668 → 0.662 | ❌ |
| 9 | Ngưỡng giữ box 2D 0.30 | — | — | — | không đổi | precision 0.34 → 0.51 | ✅ |
| 10 | Optical flow cho QA temporal | s / keyframe (GPU) | 0.044 | 0.143 | ×3.3 | lỗi lọt duyệt lô 1632 → 2082 | ❌ |
| 11 | Tính lại score theo sweep (mean) | s / keyframe (GPU) | 0.044 | 0.047 | +7% | box xem tay 1707 → 648 | tuỳ chọn |
| 12 | Optical flow khi lan truyền 2D | s / lần lan truyền (GPU) | 0.33 | 1.39 | ×4.2 | nhãn đúng 2866 → 3220, đổi ID 205 → 82 | ✅ |
| 13 | ByteTrack (có flow) | s, dev (cùng máy) | 67.6 | 67.4 | ≈ 0 | box sai 960 → 860 | ✅ |
| 14 | OC-SORT OCR, không ByteTrack | s, scene-0093 (VM)² | 16.2 | 16.5 | +2% | điểm 2096 → 2071 | ❌ |
| 15 | OC-SORT OCR thêm vào ByteTrack | s, scene-0093 (VM)² | 16.4 | 16.2 | ≈ 0 | điểm 2180 → 2173 | ❌ |
| 16 | TTA lật ảnh / ảnh 1600 px | s / ảnh | — | — | chưa đo (ước tính ×2 / ×1.6) | mAP50 dev 0.395 → 0.381 / 0.365 | ❌ |
| 17 | Lan truyền 3D: vận tốc, giữ 4 keyframe, OC-SORT 3D | — | — | — | ≈ 0, không chạy mô hình | đổi ID 98 → 36; nhãn đúng +1.6% | ✅ / ❌ |

Ghi chú:

1. Lần chấm zero-shot trên GPU đọc lại từ cache, nên không có số riêng. Hai bản cùng kiến trúc YOLOE-26-L và cùng 1280
   px; linear probe chỉ học lại đầu phân lớp, bản toàn mạng đo được 0.069 s / ảnh (957 ảnh / 66.5 s).
2. Đo trên máy ảo CPU với optical flow đã tính sẵn, để so riêng phần ghép của tracker.

GPU mạnh hơn không làm accuracy cao hơn khi dùng cùng một mô hình, vì cấu hình CPU và GPU giống hệt nhau, chỉ khác FP16.
GPU cho phép chạy được những phần tăng accuracy: 4 mô hình LiDAR, fine-tune, ảnh 1280 px.

## 8b. Hiệu chuẩn LiDAR–camera khi người dùng tải dữ liệu rời (thêm 05/10)

Khảo sát các thuật toán đồng bộ thời gian và hiệu chuẩn ngoại vi (PPS / PTP, FAST-LIVO2, bảng hiệu chuẩn, CalibNet /
LCCNet / Calib-Anything, deskew, màn trập cuộn) cho thấy phần lớn thuộc về khâu lắp cảm biến hoặc SLAM thời gian thực,
ngoài phạm vi công cụ gán nhãn offline; nuScenes và KITTI đã đồng bộ và hiệu chuẩn sẵn. Chỗ dùng được là luồng "LiDAR
rời + camera", nơi người dùng tự khai `calib.json`. Bốn ý được thử trên nuScenes mini (2 scene val, 81 keyframe,
CAM_FRONT; `eval/results/calib/README.md`):

| Ý | Kết quả | Đưa vào sản phẩm |
|---|---|---|
| Kiểm tra hiệu chuẩn bằng điểm khớp tuyệt đối | lệch 1° chỉ giảm điểm 2–3%, nhỏ hơn biến thiên giữa frame (12%) | Không |
| Tinh chỉnh 3 góc xoay bằng cạnh ảnh (Calib-Anything rút gọn, Nelder-Mead nhiều điểm xuất phát, ~30 keyframe) | lệch 2–3° kéo về 0.4–0.65° (6/6 lần); 5°: 1/2 lần; ngoại vi đúng dịch 0.27–0.59° trên 6 camera (không báo nhầm); ~30–60 s CPU mỗi camera | **Có**: bước Nhập dữ liệu cảnh báo khi tinh chỉnh dịch > 1° (`calib_refine`) |
| Bù chuyển động ego giữa mốc camera và LiDAR (35 ms trên nuScenes) | đã có trong `lidar_in_image`; bỏ bù: điểm vật lệch trung vị 7.4 px, điểm vật vào box detector 0.930 → 0.899 | Giữ |
| Deskew đám mây điểm theo ego | không đổi, kể cả xe > 5 m/s | Không |

Xoay ngoại vi 1° đã làm 7% điểm LiDAR của vật rơi ra ngoài box detector, 2° làm hỏng một phần tư; tịnh tiến tới 0.2 m
gần như vô hại, và cũng không quan sát được từ cạnh ảnh nên không tinh chỉnh. Ngoại vi tinh chỉnh cách ngoại vi gốc
nuScenes ~0.45° một cách nhất quán nhưng cho điểm vật vào box detector cao hơn (0.946 so với 0.928); không khẳng định được
cái nào đúng hơn nếu không có bảng hiệu chuẩn. Mặc định chỉ cảnh báo, không tự thay ngoại vi.

## 9. Hạn chế và việc tiếp theo

- **Bảng lan truyền 2D và QA Agent 2D** ở các mục trên vẫn là số đo với detection zero-shot / linear probe. Số với model
  fine-tune toàn mạng ở `eval/results/temporal/report.md`, mục 0b (chạy 04/10).
- **Kiểm tra hiệu chuẩn** (8b) mới thử với nhiễu loạn tổng hợp trên nuScenes, chưa có bộ dữ liệu rời hiệu chuẩn sai thật;
  điểm khớp dựa vào chỉ số tia của LiDAR quay, LiDAR rắn thì suy tia từ góc ngẩng, chưa đo.
- **Gộp 2D + 3D** đã đo trên 6 camera với detector fine-tune toàn mạng; CAM_BACK_RIGHT yếu nhất sau khi gộp (F1 0.674),
  chưa tìm nguyên nhân. QA Agent 2D và lan truyền 2D vẫn chỉ đo trên CAM_FRONT.
- **Metric sản phẩm 2D (mục 4b):** lỗi lọt 14.4% chủ yếu do detector không thấy vật nhỏ / bị che trên nuImages (16–64 px);
  gợi ý từ 0.05 + lưới ô 2×2 hạ xuống 6.7–8.5% với tải kiểm tra 61–76%, chưa biến thể nào qua 5%. Mô phỏng chưa có cho
  video (vật mới xuất hiện) và 3D.
- **Detector zero-shot (mục 3f):** mọi nền zero-shot 0.40–0.50 mAP50 trên taxonomy nuScenes vì trailer / construction
  vehicle / barrier không khớp cụm từ chữ; YOLO-World x tốt nhất (0.495) nhưng sản phẩm giữ YOLOE-26 đã fine-tune (0.788).
  SAM 3.1 chấm cùng điều kiện (16/10): 0.482, F1 cao nhất nhóm zero-shot nhưng ~1 s / ảnh, không thay v2.
- **SAM 3.1 (mục 3g):** fine-tune 8.000 frame, trunk đóng băng: 0.659 (v2 0.788); chưa thử mở trunk, nhiều epoch, mask.
  Ở miền chưa thấy SAM 3.1 gốc hơn v2 rõ (BDD đêm 0.524 so với 0.347) và fine-tune làm mất một phần (0.484): chưa có cách
  giữ cả hai (thử: trộn ảnh đêm / nhãn máy khi fine-tune, hoặc chỉ dùng SAM gốc làm nguồn nhãn máy).
- **2D → 3D (mục 2c):** chỉ thử cách hình học đơn giản (frustum + cụm điểm); hướng lấy từ cụm điểm gần như ngẫu nhiên; chưa
  thử dùng mask SAM cho frustum, hướng theo track / theo làn, hay học hồi quy vị trí từ box 2D.
- **QA Agent 2D** đã dò lại cho detector fine-tune toàn mạng (mục 4): box sai lọt duyệt theo lô 3621 → 280, nhưng người
  phải xem 66% số box. Nhóm high (25% số box, 95% sai) chưa có thao tác xoá theo lô trên giao diện.
- **Precision của detector 2D** vẫn quanh 0.48 ở ngưỡng 0.30; construction vehicle và trailer còn yếu (AP50 0.11 / 0.22).
- **P/R/F1 của 3D** đo trên 20/24 scene test. Đây là phần có sẵn bảng nhãn đã lọc trên máy; mAP và NDS vẫn dùng đủ 24
  scene.
- **Ngưỡng score 0.3** dùng chung cho mọi mô hình 3D nên không công bằng với PGD, vốn cho điểm thấp.
- **Kiểm tra temporal của QA** so box bằng IoU mà không bù chuyển động, nên báo sai với vật ở gần đang chạy nhanh qua ảnh
  (`docs/eval-evidence.md`, TC-11).
- **3D mới (mục 2b)** chấm trên tập khác mục 2 (23 so với 24 scene held-out) và chưa có bảng sai số / P / R / F1 đầy
  đủ cho từng biến thể; chưa chấm lại các mô hình mới trên đúng 24 scene của mục 2.
- **Ít nhãn cho lớp yếu 2D (mục 3b):** transfer learning nhẹ và KITTI mới 1 seed; lợi thế của chọn frame nhắm lớp yếu
  tính theo frame, tính theo số box phải gán thì nhỏ hơn; chưa thử copy-paste lớp yếu (cần mask) và domain adaptation
  không nhãn; chưa đưa gợi ý frame nên gán trước vào sản phẩm.
- **Chưa làm:** TTA lật trục cho BEVFusion / TransFusion-L, ByteTrack cho 3D.
- **Góp ý mentor 15/10, đã đối chiếu:**
  - *Active learning chưa có trong sản phẩm.* Mục 3b là mô phỏng trên tập đã có nhãn; v2 chỉ dùng 8.000 frame đó làm lặp mẫu.
    Vòng kín thật (máy chọn frame → người sửa → train lại từ log sửa) mới có nửa đầu (hàng đợi theo rủi ro) và log sửa;
    chưa có bước train lại.
  - *SAM làm detector.* Mục 3d so SAM 3 zero-shot (0.481) với YOLOE đã fine-tune (0.751) là so lệch; cùng zero-shot thì SAM 3 hơn
    YOLOE gốc (0.266) rõ rệt. Kết luận "không thay detector" chỉ đúng khi chưa fine-tune SAM 3 (Meta có code fine-tune,
    `README_TRAIN.md`; 848M tham số, chưa rõ vừa 24 GB). SAM nắn lại box của YOLOE đã đo (mục 3e): làm box xấu đi.
  - *v2 là tập lớp đóng (10 lớp nuScenes).* Từ 15/10 detector tự chạy kèm YOLOE gốc (open-vocab) cho riêng lớp người dùng
    thêm và nối kết quả; lớp thêm có độ chính xác zero-shot (YOLOE gốc trên nuImages val mAP50 0.389), chưa đo riêng.
  - *ReID cho tracker:* đã thử OSNet thay histogram màu và nhận lại vật mất dấu bằng ngoại hình (mục 5.7): không giảm
    thao tác sửa; cần trọng số ReID xe mới thử tiếp.
  - *SAM 2.1* dùng cho chọn vật (ONNX, CPU trên máy chủ web) và DAM4SAM; SAM 3.1 đã đo 16/10 (mục 3e / 3f): bấm chọn hơn 2.1
    large 4 điểm với giá 4 lần thời gian, nắn box xấu hơn — giữ 2.1. Ultralytics mới hỗ trợ 3.1 cho ảnh, chưa cho video.

## Nguồn số liệu

| Phần | File |
|---|---|
| 3D mAP / NDS / sai số / AP từng lớp | `eval/results/det3d/heldout24.json`, `det3d_heldout.md` |
| 3D P / R / F1 | `eval/results/det3d/pr_test20.json` |
| 3D BEVFusion, TransFusion-L, biến thể gộp (mục 2b) | `eval/results/det3d_strong.md`, `det3d/summary_strong.json` |
| 3D thời gian, VRAM | `eval/results/det3d/*/run.json` |
| QA 3D | `eval/results/det3d/*/verify_eval.json` |
| Detector 2D | `eval/results/det2d_finetune.json`, `det2d_variants.json`, `compare/*/autolabel2d_eval.json`, `compare/speed.json` |
| Ít nhãn cho lớp yếu 2D (mục 3b) | `eval/results/label_efficiency_2d.md`, `label_efficiency/*.json` |
| Pipeline và QA 2D | `eval/results/temporal/gpu_heldout20.json` |
| Lan truyền 2D | `eval/results/tracking_v2/heldout.json` (mục 5, 14/10; thêm ReID 15/10); đợt cũ: `tracker_test20.json`, `ocsort.json`, `temporal/bytetrack.json` |
| SAM nắn box / bấm chọn, SAM 3 zero-shot (mục 3e) | `eval/results/sam/sam_refine.json`, `sam_refine.md`, `sam3_detect.md` |
| Detector zero-shot so với nhau (mục 3f) | `eval/results/zeroshot/zeroshot_compare.json`, `zeroshot_compare.md` |
| Fine-tune SAM 3.1 (mục 3g) | `eval/results/sam3ft/sam3ft.json`, `sam3ft.md`; miền chưa thấy `eval/results/sam3ft_domains/domains.json`, `domains.md` |
| 2D → 3D (mục 2c) | `eval/results/lift2d/lift2d_summary.json`, `lift2d_summary.md` |
| Metric sản phẩm 2D (mục 4b) | `eval/results/metric_sim/metric_sim.json`, `metric_sim.md`; biến thể `metric_sim_*/` |
| Lan truyền 3D | `eval/results/ocsort.json`, `propagation3d.md` |
| Bảng các phương pháp | `eval/results/bang-so-sanh.md` |
| Gợi ý dưới ngưỡng, active learning BDD đêm, domain adaptation, RAG, VLM (mục 3d) | doc dự án `goi-y-duoi-nguong-va-al-2026-10-13`, `da-rag-thu-nghiem-2026-10-13`, `vlm-qa-buoc-cuoi-2026-10-10`; docstring `src/services/vlm_qa.py` |
| Test case thủ công | `docs/eval-evidence.md` |
