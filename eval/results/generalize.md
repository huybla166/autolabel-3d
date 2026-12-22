# Mô hình 2D tổng quát: chấm nhiều miền, train đa miền (08–09/10/2026)

Mục tiêu: thay vì thích nghi theo từng dự án (người dùng phải đổi mô hình giữa chừng và tự kiểm tra có tụt không), tìm
**một** mô hình 2D mặc định khoẻ trên nhiều miền, kiểm bằng một miền **chưa từng dùng để train** (BDD100K).

Code: `tools2d/generalize.py` (chạy lại được, `--smoke`). Kết quả thô: `Final\results\generalize\` trên PC 3090
(`summary.md` có AP50 từng lớp mọi tập). Mọi số là AP50 do `generalize.py` tự tính (nội suy 101 điểm như Ultralytics,
IoU ≥ 0,5, dự đoán điểm ≥ 0,01): so giữa các mô hình là công bằng; bản full ra 0,691 trên KITTI so với 0,684 của
`model.val()`.

## Các mô hình

| Tên | Là gì |
|---|---|
| full | mô hình mặc định hiện tại (fine-tune toàn mạng nuImages 30 epoch) |
| zeroshot | YOLOE-26L gốc, prompt chữ 10 lớp |
| ctrl | full + 8 epoch trên 8.000 frame nuImages, không nhãn giả (đối chứng) |
| kitti_a | full + nhãn giả KITTI (bộ lọc a, `self_train.py`) |
| dash_a | full + nhãn giả dashcam (bộ lọc a, `self_train.py`) |
| **g1** | full + 8.000 frame nuImages + nhãn giả (điểm ≥ 0,5 của full) trên KITTI train (5.977 ảnh) và 1.201 frame dashcam: 45.077 box, 8 epoch, 132 phút |
| **g2** | như g1 + tăng cường mạnh hơn: `scale 0.9` (vật sát ống kính, bị cắt mép), `hsv_v 0.6` (tối / chói), `translate 0.2` |
| full+zeroshot | gộp không train: giữ mọi box của full, thêm box zero-shot không trùng box cùng lớp của full, điểm × w |

Không dùng nhãn KITTI train, không dùng BDD và video dashcam để riêng ở bất kỳ bước train nào.

## Kết quả

| Mô hình | KITTI val 3 lớp | nuImages val 2k | **BDD val 6 lớp** | BDD 4 lớp | BDD ngày | **BDD đêm** | BDD mưa |
|---|---|---|---|---|---|---|---|
| full | 0,691 | 0,774 | 0,467 | 0,522 | 0,502 | 0,355 | 0,441 |
| zeroshot | 0,528 | 0,407 | 0,386 | 0,475 | 0,431 | 0,264 | 0,386 |
| ctrl | 0,652 | 0,783 | 0,389 | 0,450 | 0,431 | 0,273 | 0,371 |
| kitti_a | 0,723 | 0,783 | 0,447 | 0,507 | 0,492 | 0,325 | 0,442 |
| dash_a | 0,684 | 0,790 | 0,461 | 0,518 | 0,497 | 0,346 | 0,448 |
| **g1** | 0,720 | 0,783 | **0,478** | 0,536 | 0,512 | **0,367** | **0,471** |
| **g2** | **0,725** | **0,786** | 0,475 | 0,530 | 0,512 | 0,364 | 0,456 |
| full+zeroshot w=0,3 | 0,692 | 0,764 | 0,478 | 0,542 | 0,515 | 0,360 | 0,459 |
| full+zeroshot w=0,5 | 0,692 | 0,754 | 0,478 | 0,545 | 0,516 | 0,359 | 0,461 |

BDD val: 10.000 ảnh, 123.069 box (car, truck, bus, pedestrian, bicycle, motorcycle; box người lái gộp vào box xe như
quy ước nuImages). BDD 4 lớp = bỏ bicycle / motorcycle (lệch quy ước vẽ box nhiều nhất).

AP50 từng lớp trên BDD val:

| Mô hình | car | truck | bus | pedestrian | bicycle | motorcycle |
|---|---|---|---|---|---|---|
| full | 0,696 | 0,440 | 0,367 | 0,585 | 0,359 | **0,357** |
| g1 | 0,698 | 0,463 | 0,398 | 0,586 | 0,376 | 0,346 |
| g2 | 0,692 | 0,469 | 0,379 | 0,582 | 0,389 | 0,339 |

**Đọc kết quả:**

- **g1 và g2 hơn full trên mọi tập có nhãn**, kể cả BDD chưa từng thấy: BDD +1,1 / +0,8 điểm, ban đêm +1,2 / +0,9,
  mưa +3,0 / +1,5, KITTI +2,9 / +3,4, nuImages +0,9 / +1,2. Mức tăng trên miền lạ nhỏ nhưng cùng chiều ở mọi cột.
- **Train thêm chỉ trên một miền làm mô hình kém tổng quát:** ctrl (chỉ nuImages) tụt 7,8 điểm trên BDD; kitti_a tụt
  2,0 dù tăng 3,2 trên KITTI; dash_a tụt 0,6. Gộp nhãn giả của **nhiều** miền (g1, g2) mới vượt full: đúng là lý do nên
  làm một mô hình chung thay vì thích nghi theo dự án.
- **Ngoại lệ:** motorcycle trên BDD giảm nhẹ (0,357 → 0,346 / 0,339). Xe máy ở BDD ít và vẽ box khác quy ước, nhưng đây
  là lớp quan trọng với đường phố Việt Nam nên cần theo dõi.
- **Gộp full + zero-shot:** BDD ngang g1 nhưng nuImages tụt 1,0–2,0 điểm (trailer 0,470 → 0,435 / 0,376) và chạy chậm
  gấp đôi: không dùng.
- **g1 so với g2:** chênh 0,3–1,5 điểm, đổi chiều tuỳ tập: trong mức nhiễu của 1 seed. Khác biệt rõ nằm ở dashcam (dưới).

## Dashcam đêm Việt Nam (video để riêng, định tính)

Điểm của box xe máy sát ống kính bên trái (chiếm nửa khung), ngưỡng hiển thị 0,30:

| Mô hình | 8,0 s | 8,5 s | 11,0 s |
|---|---|---|---|
| full | 0,23 | 0,23 | 0,16 (kèm box sai "car 0,35") |
| zero-shot | 0,53 | 0,49 | 0,23 |
| g1 | 0,43 | 0,12 | 0,10 |
| **g2** | **0,52** | 0,27 | **0,48** |

- g2 là mô hình train duy nhất giữ được box đúng lớp, bao trọn xe ở cả 3 frame: tăng cường `scale 0.9` có tác dụng
  đúng chỗ.
- Xe bị chói đèn pha (giữa-phải): chưa mô hình nào đạt 0,30 (g2 0,24 ở 8,0 s).
- g2 vẫn gọi xe máy bên phải ở 8,0 s là "bicycle 0,55" (g1 gọi đúng "motorcycle 0,61").
- Ở 35 s, g2 gọn hơn full (28 box so với 36, bớt box trùng).

## Kết luận

- **Đề xuất thay mô hình 2D mặc định bằng g2**: không tụt ở tập nào so với full, tăng trên miền chưa thấy (BDD, cả ban
  đêm và mưa) và xử lý được trường hợp xe sát ống kính mà full hụt. Người dùng không phải đổi mô hình giữa chừng.
- Giữ bản full làm lựa chọn trong tab Cài đặt để quay lại nếu cần.
- Không dùng cách gộp full + zero-shot, không thích nghi theo từng dự án.

## Giới hạn

- 1 seed cho mỗi lượt train; chênh dưới khoảng 1 điểm giữa g1 và g2 chưa phân biệt được.
- AP50 tự tính trên dự đoán điểm ≥ 0,01; tập nuImages là 2.000 ảnh ngẫu nhiên của val (không phải cả 16.178).
- BDD: nhãn định dạng 2018 (bản Kaggle solesensei); quy ước box xe đạp / xe máy khác nuImages dù đã gộp người lái.
- Dashcam vẫn chỉ định tính (5 frame của 1 video, không nhãn).
- Mới có 2 miền nhãn giả (KITTI, dashcam); thêm ảnh train BDD (không nhãn) và nhiều video Việt Nam hơn có thể tăng tiếp.

## Chạy lại

```bash
python tools2d/generalize.py --data D:/Data/nuimages_yolo/data.yaml --src-set results/al_sim/sets/weak-r3.txt \
  --teacher weights/yoloe-26l-nuimages-full-1280.pt --kitti results/kitti \
  --dashcam-frames results/self_train_dashcam/frames --videos "dashcam_vn/video da cat" --holdout "phan 1" \
  --bdd D:/Data/bdd100k --model ctrl=<...>/ctrl/weights/last.pt --out results/generalize
```
