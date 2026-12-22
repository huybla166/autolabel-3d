# Nâng lớp yếu của detector 2D với ít nhãn: tổng hợp kết quả (05–07/10/2026)

Mentor gợi ý tìm hiểu active learning, transfer learning và domain adaptation để nâng các lớp yếu thay vì fine-tune nặng.
File này gom mọi số đã đo. Tất cả chạy trên PC RTX 3090, YOLOE-26L, ảnh 1280 px. Số gốc (JSON) nằm trong
`eval/results/label_efficiency/`.

## Tóm tắt

| Hướng | Kỹ thuật | Kết quả chính | Kết luận |
|---|---|---|---|
| Active learning | Chọn frame nhắm lớp yếu + trần đa dạng, so với chọn ngẫu nhiên | nuImages 8.000 frame: mAP50 0,755 so với 0,709 (2 seed); trailer 0,412 so với 0,231. nuScenes held-out: 0,563 so với 0,524. KITTI 2.000 frame: 0,867 so với 0,846 | Có lợi, lặp lại được trên 2 seed, 2 tập chấm và 2 miền |
| Transfer learning nhẹ | Đóng băng backbone | mAP50 0,713 so với 0,754 | Có hại |
| Transfer learning nhẹ | Lặp frame có lớp yếu | mAP50 0,770 so với 0,754; trailer 0,482 so với 0,412 | Lợi ích mAP chủ yếu do train nhiều bước hơn; riêng trailer +4,5 điểm so với đối chứng cùng số bước |
| Transfer learning nhẹ | Train lâu hơn (13 epoch) | mAP50 0,767 so với 0,754 | Có lợi, rẻ |
| Đổi miền | Chấm mô hình nuImages trên KITTI, không train | AP50 3 lớp chung 0,684 so với 0,481 của YOLOE gốc | Tri thức nuImages chuyển được sang KITTI |
| Đổi miền | Fine-tune ít nhãn KITTI, khởi đầu từ mô hình nuImages thay vì YOLOE gốc | 500 frame: 0,644 so với 0,669; 2.000 frame: 0,834 so với 0,838 | Không lợi |
| So với fine-tune nặng | 8.000 frame nhắm lớp yếu (12% dữ liệu) so với 65.597 frame, 30 epoch | nuImages val 0,770 so với 0,782; nuScenes held-out 0,573 so với 0,585; trailer hơn ở cả hai | Gần bằng với 1/8 số nhãn |

Chưa làm: copy-paste vật thuộc lớp yếu (dataset YOLO hiện chỉ có box, không có mask); domain adaptation không nhãn
(tự huấn luyện kiểu Mean Teacher).

## 0. Mốc: YOLOE gốc, linear probe, fine-tune toàn mạng

**Kỹ thuật** (`tools2d/finetune_yoloe.py`, đã có từ trước):

- zero-shot: trọng số gốc `yoloe-26l-seg.pt`, tên 10 lớp làm prompt chữ.
- linear probe: chỉ học lớp cuối của nhánh phân lớp (khởi tạo từ text embedding tên lớp), 10 epoch, toàn bộ 65.597 frame.
- fine-tune toàn mạng: AdamW lr 2e-4, cosine, weight decay 0,025, 30 epoch, toàn bộ 65.597 frame (khoảng 57 giờ vì
  autobatch chọn batch = 1).

AP50 trên nuImages val (16.178 ảnh):

| Mô hình | mAP50 | mAP50-95 | car | truck | bus | trailer | constr. vehicle | pedestrian | bicycle | motorcycle | traffic cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOE gốc (zero-shot) | 0,389 | 0,201 | 0,661 | 0,470 | 0,463 | 0,011 | 0,124 | 0,428 | 0,567 | 0,608 | 0,535 | 0,018 |
| linear probe | 0,509 | 0,276 | 0,743 | 0,565 | 0,531 | 0,128 | 0,215 | 0,642 | 0,621 | 0,695 | 0,584 | 0,370 |
| fine-tune toàn mạng | 0,782 | 0,557 | 0,925 | 0,789 | 0,776 | 0,385 | 0,637 | 0,860 | 0,827 | 0,891 | 0,907 | 0,823 |

Lớp yếu nhất sau fine-tune toàn mạng: trailer (0,385) và construction vehicle (0,637).

## 1. Active learning

**Kỹ thuật** (`tools2d/al_sim.py`): mô phỏng bằng nhãn có sẵn của nuImages, chỉ dùng nhãn của frame đã "chọn".

- Vòng 0: 2.000 frame ngẫu nhiên từ pool 65.597 frame (6 camera), chung cho hai chiến lược. Mỗi vòng thêm 2.000, tới 8.000.
- Mỗi vòng train lại từ trọng số gốc trên tập đã chọn: fine-tune toàn mạng, AdamW lr 2e-4, cosine, 8 epoch, batch 4.
- **random**: chọn ngẫu nhiên.
- **weak**: mô hình vòng trước chạy trên 30.000 frame chưa gán nhãn (ngưỡng tin cậy 0,05). Điểm của frame:
  - mỗi box: trọng số lớp × (0,3 + 0,7 × độ không chắc), độ không chắc = 1 − |2·conf − 1|; cộng 5 box cao nhất;
  - trọng số lớp = (1 − AP50 của lớp trên val)², chuẩn hoá để lớp yếu nhất = 1;
  - cộng thêm khi hai box khác lớp chồng nhau IoU > 0,7 (dấu hiệu nhầm lớp, ví dụ trailer / truck / car).
- Đa dạng: lấy từ điểm cao xuống, mỗi chuyến xe (log) tối đa 2% ngân sách vòng, mỗi camera tối đa 30%.

### nuImages val, hai seed

Trong ngoặc: số box của lớp trong tập đã gán nhãn.

| Chiến lược | Frame | Seed | mAP50 | mAP50-95 | trailer | constr. vehicle | bus | truck | Tổng box |
|---|---|---|---|---|---|---|---|---|---|
| chung | 2.000 | 0 | 0,640 | 0,430 | 0,141 (99) | 0,330 (128) | 0,612 (205) | 0,625 (812) | 16.043 |
| chung | 2.000 | 1 | 0,640 | 0,426 | 0,125 (69) | 0,325 (130) | 0,604 (165) | 0,621 (816) | 15.773 |
| random | 4.000 | 0 | 0,676 | 0,457 | 0,170 (186) | 0,418 (251) | 0,644 (413) | 0,666 (1.712) | 32.168 |
| random | 4.000 | 1 | 0,676 | 0,457 | 0,171 (169) | 0,434 (280) | 0,629 (356) | 0,655 (1.716) | 31.877 |
| weak | 4.000 | 0 | 0,714 | 0,488 | 0,321 (975) | 0,581 (1.379) | 0,663 (605) | 0,682 (3.325) | 50.178 |
| weak | 4.000 | 1 | 0,717 | 0,491 | 0,306 (929) | 0,591 (1.399) | 0,661 (543) | 0,693 (3.334) | 49.235 |
| random | 6.000 | 0 | 0,696 | 0,477 | 0,207 (300) | 0,476 (390) | 0,665 (598) | 0,686 (2.641) | 48.736 |
| random | 6.000 | 1 | 0,702 | 0,480 | 0,234 (284) | 0,478 (420) | 0,664 (554) | 0,684 (2.664) | 48.035 |
| weak | 6.000 | 0 | 0,740 | 0,513 | 0,390 (1.600) | 0,622 (2.190) | 0,691 (1.130) | 0,717 (6.170) | 83.021 |
| weak | 6.000 | 1 | 0,739 | 0,510 | 0,380 (1.651) | 0,615 (2.235) | 0,696 (1.127) | 0,718 (6.035) | 81.597 |
| random | 8.000 | 0 | 0,707 | 0,487 | 0,218 (389) | 0,494 (525) | 0,685 (818) | 0,700 (3.459) | 64.246 |
| random | 8.000 | 1 | 0,710 | 0,489 | 0,243 (390) | 0,505 (547) | 0,675 (765) | 0,698 (3.547) | 64.301 |
| weak | 8.000 | 0 | 0,754 | 0,524 | 0,412 (2.057) | 0,650 (2.792) | 0,712 (1.678) | 0,732 (8.776) | 113.398 |
| weak | 8.000 | 1 | 0,756 | 0,525 | 0,411 (2.100) | 0,656 (2.826) | 0,719 (1.716) | 0,738 (8.498) | 110.886 |

Đủ 10 lớp ở 8.000 frame (AP50):

| Mô hình | mAP50 | mAP50-95 | car | truck | bus | trailer | constr. vehicle | pedestrian | bicycle | motorcycle | traffic cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random, seed 0 | 0,707 | 0,487 | 0,888 | 0,700 | 0,685 | 0,218 | 0,494 | 0,833 | 0,771 | 0,838 | 0,877 | 0,770 |
| random, seed 1 | 0,710 | 0,489 | 0,888 | 0,698 | 0,675 | 0,243 | 0,505 | 0,835 | 0,770 | 0,842 | 0,879 | 0,767 |
| weak, seed 0 | 0,754 | 0,524 | 0,893 | 0,732 | 0,712 | 0,412 | 0,650 | 0,835 | 0,768 | 0,844 | 0,890 | 0,806 |
| weak, seed 1 | 0,756 | 0,525 | 0,893 | 0,738 | 0,719 | 0,411 | 0,656 | 0,836 | 0,764 | 0,845 | 0,892 | 0,803 |

- weak hơn random 3,7 đến 4,7 điểm mAP50 ở mọi vòng của cả hai seed; hai seed lệch nhau nhiều nhất 0,6 điểm.
- weak với 4.000 frame (0,714 và 0,717) đã hơn random với 8.000 frame (0,707 và 0,710).
- Lớp mạnh không tụt: car, pedestrian, bicycle, motorcycle của weak ngang random.
- Cơ chế: weak gom khoảng 5 lần số box trailer và construction vehicle.
- Giá phải trả: frame weak chọn đông vật hơn, 8.000 frame có khoảng 111.000–113.000 box so với 64.000 của random.
- Camera của frame weak chọn không đều, ví dụ vòng cuối seed 0: BACK 527, BACK_LEFT 181, BACK_RIGHT 206, FRONT 600, FRONT_LEFT 256, FRONT_RIGHT 230.

### nuScenes held-out

`tools2d/eval2d.py`: CAM_FRONT, 4.852 keyframe của các scene val mà không mô hình nào thấy khi train. GT là hộp 3D chiếu
xuống ảnh nên rộng hơn hộp của nuImages; đọc để so thứ hạng, không so trị tuyệt đối với bảng trên.

| Mô hình | Frame train | mAP50 | P | R | car | truck | bus | trailer | constr. vehicle | pedestrian | bicycle | motorcycle | traffic cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOE gốc (zero-shot) | 0 | 0,266 | 0,50 | 0,48 | 0,64 | 0,43 | 0,59 | 0,00 | 0,10 | 0,17 | 0,21 | 0,12 | 0,32 | 0,06 |
| linear probe | 65.597 | 0,305 | 0,50 | 0,53 | 0,67 | 0,42 | 0,54 | 0,03 | 0,01 | 0,22 | 0,28 | 0,24 | 0,42 | 0,22 |
| random | 8.000 | 0,524 | 0,54 | 0,74 | 0,79 | 0,55 | 0,71 | 0,14 | 0,09 | 0,51 | 0,55 | 0,54 | 0,71 | 0,66 |
| weak | 8.000 | 0,563 | 0,54 | 0,76 | 0,78 | 0,58 | 0,81 | 0,31 | 0,12 | 0,51 | 0,56 | 0,54 | 0,73 | 0,69 |
| weak + lặp frame | 8.000 | 0,573 | 0,52 | 0,77 | 0,78 | 0,61 | 0,80 | 0,34 | 0,12 | 0,51 | 0,57 | 0,57 | 0,73 | 0,70 |
| weak, 13 epoch | 8.000 | 0,572 | 0,53 | 0,77 | 0,78 | 0,61 | 0,81 | 0,33 | 0,11 | 0,50 | 0,58 | 0,55 | 0,73 | 0,70 |
| fine-tune toàn mạng, 30 epoch | 65.597 | 0,585 | 0,53 | 0,78 | 0,80 | 0,63 | 0,80 | 0,24 | 0,10 | 0,52 | 0,63 | 0,63 | 0,75 | 0,74 |

- Thứ hạng giữ nguyên: weak hơn random 3,9 điểm mAP50, trailer 0,31 so với 0,14.
- weak 8.000 frame kém bản 65.597 frame 1,2 đến 2,2 điểm mAP50 và hơn ở trailer (0,31–0,34 so với 0,24).
- construction vehicle quanh 0,10 ở mọi mô hình kể cả zero-shot: lệch quy ước hộp giữa GT nuScenes và nuImages, train
  thêm không sửa được.
- Số box GT: trailer 401, construction vehicle 285, bus 791, truck 2.609.

## 2. Transfer learning nhẹ

**Kỹ thuật** (`tools2d/tl_light.py`): train trên đúng tập 8.000 frame weak của seed 0, cấu hình như mục 1, chỉ đổi một thứ:

- **đóng băng backbone**: `freeze=11`, layer 0–10 không học, chỉ học neck và head.
- **lặp frame có lớp yếu** (repeat sampling): mỗi frame xuất hiện 1 + 2 × (trọng số lớn nhất của các lớp có trong frame)
  lần mỗi epoch; trọng số lớp như mục 1 (trailer 1,0; construction vehicle 0,36; bus 0,24; truck 0,21). 8.000 frame
  thành 13.053 lượt mỗi epoch.
- **đóng băng + lặp**: cả hai.
- **13 epoch, không lặp**: đối chứng có cùng số bước train với bản lặp frame (104.000 lượt).

AP50 trên nuImages val:

| Mô hình | mAP50 | mAP50-95 | car | truck | bus | trailer | constr. vehicle | pedestrian | bicycle | motorcycle | traffic cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 epoch (mốc) | 0,754 | 0,524 | 0,893 | 0,732 | 0,712 | 0,412 | 0,650 | 0,835 | 0,768 | 0,844 | 0,890 | 0,806 |
| đóng băng backbone | 0,713 | 0,492 | 0,866 | 0,689 | 0,648 | 0,353 | 0,572 | 0,812 | 0,736 | 0,826 | 0,860 | 0,766 |
| lặp frame có lớp yếu | 0,770 | 0,536 | 0,898 | 0,752 | 0,730 | 0,482 | 0,674 | 0,840 | 0,767 | 0,844 | 0,896 | 0,813 |
| đóng băng + lặp | 0,730 | 0,505 | 0,873 | 0,706 | 0,673 | 0,409 | 0,608 | 0,816 | 0,743 | 0,828 | 0,868 | 0,781 |
| 13 epoch, không lặp | 0,767 | 0,536 | 0,900 | 0,754 | 0,736 | 0,437 | 0,672 | 0,842 | 0,768 | 0,851 | 0,896 | 0,816 |

Thời gian train: mốc 70 phút, đóng băng 47 phút, lặp frame 109 phút, đóng băng + lặp 71 phút, 13 epoch 125 phút.

- Đóng băng backbone làm tụt 4,1 điểm mAP50 và tụt ở mọi lớp.
- Lặp frame đạt 0,770, nhưng 13 epoch không lặp cũng đạt 0,767: phần lớn lợi ích là do train nhiều bước hơn.
- Phần riêng của việc lặp đúng frame chỉ thấy ở trailer: 0,482 so với 0,437.
- Một seed.

## 3. Đổi miền: KITTI

Dữ liệu: bản KITTI của Ultralytics (5.985 ảnh train, 1.496 ảnh val, 8 lớp, split có sẵn). 12 epoch, cấu hình train như mục 1.

### 3.1 Chấm chéo, không train trên KITTI

**Kỹ thuật** (`tools2d/kitti_exp.py`, phần cross): chấm mô hình trên KITTI val, chỉ trên 3 lớp chung. Nhãn KITTI được
đổi sang lớp nuImages: car + van thành car, truck giữ nguyên, pedestrian + person sitting thành pedestrian; lớp khác bỏ.

| Mô hình | Trung bình AP50 | car | truck | pedestrian |
|---|---|---|---|---|
| YOLOE gốc (zero-shot) | 0,481 | 0,684 | 0,443 | 0,316 |
| nuImages, random 8.000 frame | 0,624 | 0,881 | 0,389 | 0,603 |
| nuImages, weak 8.000 frame + lặp | 0,640 | 0,876 | 0,467 | 0,577 |
| nuImages, fine-tune toàn mạng 65.597 frame | 0,684 | 0,889 | 0,559 | 0,604 |

Mô hình học nuImages hơn YOLOE gốc 14 đến 20 điểm trên KITTI dù chưa thấy ảnh KITTI nào.

### 3.2 Fine-tune với ít nhãn KITTI

**Kỹ thuật** (phần adapt): fine-tune toàn mạng trên 500 / 2.000 frame KITTI ngẫu nhiên, 8 lớp gốc của KITTI, hai cách
khởi đầu:

- **base**: trọng số YOLOE gốc, lớp phân loại cuối khởi tạo từ text embedding tên lớp KITTI.
- **nu**: nạp trọng số gốc rồi đè các tầng trùng tên và kích thước của mô hình nuImages (fine-tune toàn mạng); 1.080
  trên 1.206 tầng được đè (backbone, neck, nhánh box). Lớp phân loại cuối vẫn khởi tạo như base, vì mô hình đã fine-tune
  không còn nhánh text.

AP50 trên KITTI val:

| Mô hình | mAP50 | mAP50-95 | car | van | truck | pedestrian | person sitting | cyclist | tram | misc |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLOE gốc (zero-shot) | 0,296 | 0,154 | 0,713 | 0,374 | 0,443 | 0,324 | 0,053 | 0,098 | 0,359 | 0,003 |
| base, 500 frame | 0,669 | 0,417 | 0,923 | 0,678 | 0,777 | 0,656 | 0,489 | 0,628 | 0,740 | 0,459 |
| nu, 500 frame | 0,644 | 0,418 | 0,937 | 0,723 | 0,828 | 0,685 | 0,180 | 0,652 | 0,755 | 0,391 |
| base, 2.000 frame | 0,838 | 0,576 | 0,954 | 0,891 | 0,957 | 0,729 | 0,667 | 0,773 | 0,937 | 0,799 |
| nu, 2.000 frame | 0,834 | 0,577 | 0,957 | 0,890 | 0,945 | 0,745 | 0,704 | 0,766 | 0,916 | 0,746 |
| base, 5.985 frame | 0,918 | 0,693 | 0,977 | 0,970 | 0,989 | 0,849 | 0,798 | 0,862 | 0,956 | 0,943 |

- 500 frame đưa mAP50 từ 0,296 lên 0,669; 2.000 frame (một phần ba dữ liệu) đạt 0,838 so với 0,918 khi dùng hết.
- Khởi đầu từ mô hình nuImages không lợi: ngang ở 2.000 frame, kém ở 500 frame vì person sitting tụt (0,180 so với 0,489).

### 3.3 Active learning trên KITTI

**Kỹ thuật**: như mục 1, vòng 0 là 500 frame, mỗi vòng thêm 500, chấm điểm toàn bộ phần chưa gán nhãn; KITTI một
camera nên bỏ trần theo camera và chuyến xe.

| Chiến lược | Frame | mAP50 | mAP50-95 | car | van | truck | pedestrian | person sitting | cyclist | tram | misc | Tổng box |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chung | 500 | 0,669 | 0,417 | 0,923 | 0,678 | 0,777 | 0,656 | 0,489 | 0,628 | 0,740 | 0,459 | 2.725 |
| random | 1.000 | 0,767 | 0,504 | 0,938 | 0,805 | 0,873 | 0,685 | 0,591 | 0,732 | 0,867 | 0,648 | 5.529 |
| weak | 1.000 | 0,798 | 0,542 | 0,936 | 0,785 | 0,878 | 0,753 | 0,746 | 0,722 | 0,845 | 0,717 | 6.875 |
| random | 1.500 | 0,802 | 0,547 | 0,946 | 0,869 | 0,926 | 0,716 | 0,560 | 0,752 | 0,913 | 0,732 | 8.299 |
| weak | 1.500 | 0,845 | 0,588 | 0,945 | 0,845 | 0,918 | 0,796 | 0,764 | 0,796 | 0,887 | 0,808 | 10.587 |
| random | 2.000 | 0,846 | 0,587 | 0,957 | 0,903 | 0,951 | 0,760 | 0,686 | 0,807 | 0,909 | 0,795 | 10.978 |
| weak | 2.000 | 0,867 | 0,627 | 0,951 | 0,876 | 0,931 | 0,799 | 0,763 | 0,821 | 0,929 | 0,868 | 13.702 |

- weak hơn random 3,1, 4,3 và 2,1 điểm mAP50 ở 1.000, 1.500 và 2.000 frame; weak 1.500 frame ngang random 2.000 frame.
- Lớp mạnh hơi kém: car, van, truck của weak thấp hơn random 0,6 đến 2,7 điểm ở 2.000 frame.
- person sitting đứng yên sau vòng 1: weak đã gom gần hết frame có lớp này (172 rồi 174 box).

## Giới hạn

- Active learning trên nuImages có 2 seed; transfer learning nhẹ và mọi thí nghiệm KITTI chỉ 1 seed.
- Trọng số lớp của chiến lược weak lấy từ AP trên chính tập val dùng để báo cáo (10 con số mỗi vòng).
- Tính theo số box phải gán thì lợi thế của weak nhỏ hơn tính theo frame.
- Split KITTI là của Ultralytics, chưa kiểm tra có tách theo chuyến xe không.
- Chấm chéo trên KITTI: KITTI vẽ một hộp cyclist cho cả người và xe, nuImages tách riêng, nên người đi xe đạp bị tính là
  phát hiện sai của pedestrian.
- KITTI không có trailer, construction vehicle, barrier, traffic cone: kiểm tra được cách làm, không kiểm tra được đúng
  các lớp yếu của sản phẩm.

## Chạy lại

```
python tools2d/al_sim.py --data D:/Data/nuimages_yolo/data.yaml --out <out>/al_sim [--seed 1]
python tools2d/tl_light.py --data D:/Data/nuimages_yolo/data.yaml --set <out>/al_sim/sets/weak-r3.txt --metrics <out>/al_sim/metrics/weak-r3.json --out <out>/tl_light [--variants epochs13]
python tools2d/kitti_exp.py --out <out>/kitti --nu full=weights/yoloe-26l-nuimages-full-1280.pt
python tools2d/al_sim.py --data <out>/kitti/kitti.yaml --out <out>/al_sim_kitti --seed-size 500 --add 500 --rounds 3 --candidates 6000 --epochs 12
```

Mỗi script có `--smoke` để chạy thử vài phút. Lưu ý: nguồn ảnh cho `model.predict` của Ultralytics phải là file .txt;
đưa list đường dẫn thì nó nạp hết ảnh vào RAM và chạy thành một batch duy nhất.
