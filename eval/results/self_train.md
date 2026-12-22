# Domain adaptation cho detector 2D bằng tự huấn luyện với nhãn giả có lọc (07–08/10/2026)

Mentor gợi ý domain adaptation để detector 2D (YOLOE-26L, bản fine-tune full trên nuImages) bớt hụt khi gặp miền mới
mà không cần gán nhãn thêm. File này ghi kết quả thử self-training: mô hình thầy gán nhãn giả trên ảnh miền đích
không nhãn, lọc nhãn giả, rồi học trò học tiếp trên nhãn thật miền nguồn cộng nhãn giả miền đích.

Code: `tools2d/self_train.py` (chạy lại được, bước nào xong thì bỏ qua, `--smoke` để chạy thử). Kết quả thô (nhãn giả,
trọng số, metrics JSON, ảnh xem) để ngoài git, trên PC 3090 tại `Final\results\self_train` và
`Final\results\self_train_dashcam`.

## Tóm tắt

| Câu hỏi | Kết quả | Kết luận |
|---|---|---|
| Tự huấn luyện có nâng mô hình trên miền mới (KITTI) không? | Bộ lọc a, 1 vòng: AP50 3 lớp chung 0,712 so với 0,684 của mô hình full và 0,658 của lượt đối chứng không nhãn giả; truck 0,625 so với 0,559 | Có, lợi chủ yếu ở truck |
| Lọc chặt hơn (b, c, d) có tốt hơn lọc theo điểm tin cậy (a) không? | b 0,623; c giống hệt b; d (OT) 0,370 | Không, cả ba đều tệ hơn mốc |
| Vòng 2 có thêm lợi không? | a-r2 0,698 < a-r1 0,712 | Không |
| Có quên miền nguồn không? | nuImages val mAP50 0,792–0,795 ở mọi lượt (full 0,782) | Không |
| Trên dashcam đêm Việt Nam (video để riêng) có khá hơn không? | Bắt xe máy sát ống kính ở 8,0 s (0,43); ít box rác ở 35 s; vẫn không bắt xe chói đèn | Khá hơn chút ở mặt định tính, chưa đo được |

**Nên đưa vào sản phẩm:** bộ lọc a, 1 vòng, làm tuỳ chọn "Thích nghi với dữ liệu dự án". **Không dùng** b, c, d.

## 1. Cách làm

- Mô hình thầy: `weights/yoloe-26l-nuimages-full-1280.pt` (fine-tune toàn mạng 30 epoch trên nuImages).
- Học trò: khởi đầu từ chính trọng số thầy, train 8 epoch, AdamW lr 2e-4, cosine, 1280 px, batch 4, seed 0.
- Dữ liệu nguồn có nhãn: 8.000 frame nuImages "nhắm lớp yếu, seed 0" (`results\al_sim\sets\weak-r3.txt`) để mỗi lượt
  train khoảng 1,5–2,5 giờ thay vì 57 giờ.
- Miền đích: ảnh KITTI train (5.985 ảnh, split của Ultralytics), **không dùng nhãn KITTI train ở bất kỳ bước nào**.
- Mô hình thầy dự đoán trên ảnh đích (conf ≥ 0,05), rồi qua bộ lọc thành nhãn giả. Ảnh không còn box nào bị bỏ.
- Chấm: KITTI val (1.496 ảnh) trên 3 lớp chung, như `kitti_exp.py`: car (car + van), pedestrian (pedestrian + person
  sitting), truck. Kèm nuImages val (16.178 ảnh) để xem có quên miền nguồn không.
- Đối chứng (ctrl): train y hệt trên 8.000 frame nguồn, không nhãn giả. So với ctrl để tách lợi ích của nhãn giả khỏi
  lợi ích của việc train thêm 8 epoch.

### Bốn bộ lọc

| Bộ lọc | Giữ box khi | Ý tưởng |
|---|---|---|
| a | điểm tin cậy ≥ 0,5 | cách phổ biến nhất |
| b | (a) VÀ mô hình YOLOE gốc zero-shot cũng thấy box đó (IoU ≥ 0,5, cùng lớp, conf zero-shot ≥ 0,1) | hai mô hình học khác nhau cùng đồng ý thì bớt nhãn giả sai |
| c | (b) rồi giới hạn mỗi lớp không vượt 1,5 × tỉ lệ của lớp đó ở vòng 1 | chặn một lớp lấn át dần qua các vòng |
| d | Optimal Transport (Sinkhorn, POT): đặc trưng backbone của vùng cắt 96 px, chi phí = khoảng cách tới tâm lớp (tâm lấy từ ≤ 300 box thật mỗi lớp của tập nguồn), phân phối lớp đích = số box của thầy; giữ box mà OT gán đúng lớp của thầy | gán lại nhãn theo phân phối lớp toàn tập thay vì từng box |

Vòng 2: mô hình học trò vòng 1 làm thầy, gán lại nhãn giả, train lại từ trọng số full.

## 2. Thí nghiệm 1: nuImages → KITTI

| Lượt | Bộ lọc | Vòng | KITTI AP50 3 lớp | car | truck | pedestrian | nuImages val mAP50 | Ảnh nhãn giả | Box nhãn giả | Tỉ lệ lớp nhãn giả | Train (phút) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full (mốc) | – | 0 | 0,684 | 0,889 | 0,559 | 0,604 | 0,782 | – | – | – | – |
| ctrl | – | 1 | 0,658 | 0,878 | 0,501 | 0,596 | 0,795 | – | – | – | 82 |
| **a-r1** | a | 1 | **0,712** | 0,895 | **0,625** | 0,616 | 0,793 | 5.977 | 38.076 | car 79%, ped 13%, truck 3% | 153 |
| a-r2 | a | 2 | 0,698 | 0,897 | 0,591 | 0,605 | 0,792 | 5.982 | 36.828 | car 80%, ped 13%, truck 3% | 154 |
| b-r1 | b | 1 | 0,623 | 0,859 | 0,561 | 0,451 | 0,793 | 5.523 | 25.652 | car 91%, truck 4%, ped 1% | 149 |
| b-r2 | b | 2 | 0,530 | 0,843 | 0,517 | 0,229 | 0,794 | 5.517 | 24.288 | car 92%, truck 4%, ped < 1% | 150 |
| c-r2 | c | 2 | 0,530 | 0,843 | 0,517 | 0,229 | 0,794 | 5.517 | 24.288 | giống b-r2 | 150 |
| d-r1 | d | 1 | 0,370 | 0,908 | 0,015 | 0,186 | 0,792 | 5.586 | 28.756 | car 95%, ped 5% | 152 |
| d-r2 | d | 2 | 0,322 | 0,908 | 0,024 | 0,036 | 0,792 | 5.504 | 27.161 | car 99%, ped 1% | 152 |

c-r1 dùng lại b-r1 vì vòng 1 chưa có tỉ lệ tham chiếu để giới hạn. Thời gian train của lượt có nhãn giả gần gấp đôi
ctrl vì mỗi epoch có khoảng 14.000 ảnh thay vì 8.000.

**Đọc kết quả:**

- **a-r1 hơn ctrl 5,4 điểm và hơn mốc 2,8 điểm**, chủ yếu nhờ truck (+6,6 so với mốc, +12,4 so với ctrl).
  Ctrl thấp hơn mốc: train thêm 8 epoch chỉ trên 8.000 frame nuImages làm mô hình lệch hơn về nuImages; nhãn giả
  KITTI kéo lại và vượt mốc.
- **Vòng 2 không thêm lợi** (0,698 < 0,712): nhãn giả vòng 2 gần như giống vòng 1 (36.828 box so với 38.076), học trò
  học lại chính lỗi của mình.
- **b và c làm sụp pedestrian** (0,604 → 0,451 → 0,229). YOLOE gốc zero-shot hiếm khi thấy người trên KITTI, nên điều
  kiện "hai mô hình cùng đồng ý" bỏ gần hết box người (4.964 box ở a còn 145 ở b-r1 và 65 ở b-r2). Học trò học rằng
  KITTI ít người, rồi vòng sau càng ít hơn (thiên kiến xác nhận).
- **c giống hệt b từng box:** car chiếm 91% nhãn giả vòng 1, trần 1,5 × 91% = 136% không bao giờ chạm tới; lớp nhỏ
  cũng không lớn lên được vì trần chỉ chặn trên. Đây là hạn chế của cách định nghĩa bộ lọc, không phải lỗi code.
- **d (OT) bỏ hết truck và gần hết người.** Đặc trưng lấy từ vùng cắt 96 px chạy qua backbone không tách lớp tốt:
  truck và car gần nhau trong không gian đặc trưng, tâm car áp đảo nên kế hoạch vận chuyển dồn box về car. Muốn thử
  nghiêm túc cần đặc trưng ROI pooling từ chính đầu dò (feature map của neck tại vị trí box) thay vì cắt ảnh.
- **Không quên miền nguồn:** nuImages val 0,792–0,795 ở mọi lượt, nhỉnh hơn mốc 0,782 do train thêm.

## 3. Thí nghiệm 2: dashcam đêm Việt Nam (định tính)

- 13 video dashcam trong `dashcam_vn.7z` (Google Drive, SHA-256 `38bbeee8…a4fd` đã khớp); tổng 679 giây.
- Để riêng `Nguyen Van Cu - Mau Than - phan 1.mp4` làm tập xem, **không dùng để tự huấn luyện**.
- 12 video còn lại cắt 2 fps → 1.240 frame, thầy = full, bộ lọc a (tốt nhất ở thí nghiệm 1), 1 vòng.
  Nhãn giả: 1.201 ảnh, 7.000 box (car 53%, motorcycle 28%, barrier 5%, pedestrian 5%). Train 85 phút.
- nuImages val sau thích nghi: 0,795 (không quên).

Số box có điểm ≥ 0,30 trên 5 frame cố định của video để riêng (không có nhãn, chỉ đếm):

| Giây | full | zero-shot | thích nghi (a) | thích nghi (b, tham khảo) |
|---|---|---|---|---|
| 8,0 | 4 | 8 | 5 | 4 |
| 8,5 | 7 | 7 | 4 | 3 |
| 11,0 | 6 | 4 | 4 | 3 |
| 20,0 | 12 | 10 | 10 | 8 |
| 35,0 | 35 (23 barrier) | 13 | 24 (13 barrier) | 8 |

Lượt b là do script chạy nhầm bộ lọc ở lần đầu; giữ lại để so.

**Hai trường hợp khó (xem ảnh):**

- **Xe máy sát ống kính, bên trái, chiếm nửa khung (8,0–11,0 s):**
  - 8,0 s: full 0,23 (dưới ngưỡng); zero-shot 0,53; a **0,43, đúng lớp, box bao trọn xe**; b không có box.
  - 8,5 s: full 0,23; zero-shot 0,49; a chỉ có "car 0,19" (sai lớp, dưới ngưỡng); b không có box.
  - 11,0 s: full 0,16 kèm một box sai "car 0,35" trên đuôi xe; zero-shot 0,11 / 0,23; a không có box; b 0,24.
  - Tóm lại: thích nghi a bắt được 1/3 frame, zero-shot 2/3, full 0/3 (lại có box sai lớp). Chưa giải quyết.
- **Xe bị chói đèn pha, giữa-phải (8,5 s, 11,0 s):** chỉ zero-shot bắt được một chiếc ở 8,5 s (motorcycle 0,36). Full,
  a và b đều bỏ qua. Ở 11,0 s cụm xe máy chói đèn không mô hình nào bắt; full còn đóng một box lớn "car 0,61" ở mép
  phải lên đám xe máy, a bỏ được box sai đó. Chưa giải quyết.
- **Khác:** ở 35 s, a gọn hơn hẳn full: bỏ phần lớn box trùng và box rác (box "truck" trên xe đẩy bán hàng), điểm xe
  máy cao hơn (0,79 / 0,83). Ở 8,0 s, xe máy bên phải vẫn bị gọi là "bicycle 0,79" (b gọi đúng "motorcycle").

Ảnh có box: `Final\results\self_train_dashcam\view\<giây>s_<teacher0|zeroshot|a-r1|b-r1>.jpg`.

## 4. Giới hạn

- Một seed cho mỗi lượt; chênh 2–3 điểm AP50 trên KITTI val có thể một phần do nhiễu giữa các lần train.
- KITTI dùng split của Ultralytics (5.985 / 1.496), không phải split chính thức; chỉ chấm 3 lớp chung.
- Học trò train trên 8.000 frame nguồn chứ không phải toàn bộ 65.597; với nguồn đầy đủ, khoảng lợi có thể khác.
- Dashcam chỉ định tính: không có nhãn, chỉ 5 frame của 1 video, đếm box không phải độ chính xác.
- Bộ lọc c theo định nghĩa đã chọn không bao giờ cắt box khi một lớp áp đảo; bộ lọc d dùng đặc trưng vùng cắt 96 px,
  không phải ROI pooling, nên kết quả d chỉ nói về cách cài này chứ không về OT nói chung.
- Mỗi lần thích nghi mất 1,5–2,5 giờ trên RTX 3090, chưa phù hợp để chạy ngay trong UI mà cần hàng đợi nền.

## 5. Chạy lại

```bash
# Thí nghiệm 1 (KITTI); --kitti là thư mục kết quả của kitti_exp.py (có prepare.json); --smoke để chạy thử
python tools2d/self_train.py kitti --data D:/Data/nuimages_yolo/data.yaml \
  --src-set results/al_sim/sets/weak-r3.txt --teacher weights/yoloe-26l-nuimages-full-1280.pt \
  --kitti results/kitti --out results/self_train --filters ctrl a b c d --rounds 2
# Thí nghiệm 2 (dashcam)
python tools2d/self_train.py dashcam --data D:/Data/nuimages_yolo/data.yaml \
  --src-set results/al_sim/sets/weak-r3.txt --teacher weights/yoloe-26l-nuimages-full-1280.pt \
  --videos <dashcam_vn/video da cat> --holdout "Nguyen Van Cu - Mau Than - phan 1.mp4" \
  --filter a --out results/self_train_dashcam
```
