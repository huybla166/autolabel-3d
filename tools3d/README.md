# tools3d — chạy và so sánh các mô hình 3D trên máy có GPU

Phần 3D của sản phẩm dùng mô hình đã huấn luyện sẵn trên nuScenes (MMDetection3D) để sinh pre-label box 3D, rồi
QA Agent kiểm chứng từng box bằng 6 camera (`src/services/verify3d.py`). Thư mục này chạy bước suy luận, cần GPU
NVIDIA, trong một môi trường Python riêng để không đụng tới môi trường chính của repo.

## Mô hình

| Tên (`-m`) | Mô hình | Cảm biến | mAP / NDS công bố (val đầy đủ) |
|---|---|---|---|
| `pointpillars` | PointPillars FPN (mốc so sánh, nhóm đang dùng) | LiDAR | 39.7 / 53.2 |
| `ssn` | SSN SECFPN | LiDAR | 40.9 / 54.4 |
| `ssn_regnet` | SSN RegNet-400MF (tuỳ chọn) | LiDAR | 46.7 / 58.2 |
| `centerpoint_pillar` | CenterPoint pillar 0.2 | LiDAR | 48.7 / 59.6 |
| `centerpoint_voxel` | CenterPoint voxel 0.075 (backbone SECOND) | LiDAR | 56.5 / 65.2 |
| `fcos3d` | FCOS3D | 6 camera | 32.1 / 39.3 |
| `pgd` | PGD | 6 camera | 35.8 / 42.5 |
| `transfusion_l` | TransFusion-L (config chỉ LiDAR của BEVFusion): **mặc định khi dữ liệu không đủ 6 camera** | LiDAR | 64.9 / 69.6 |
| `bevfusion` | BEVFusion: **mặc định của sản phẩm** | LiDAR + 6 camera | 68.6 / 71.4 |

Hai mô hình cuối chạy từ bản `projects/BEVFusion` đã vá trong `tools3d/third_party/mmdet3d_bevfusion/`: dùng op có sẵn
của mmcv nên **không phải biên dịch CUDA** (chi tiết bản vá ở README trong thư mục đó).

SECOND không có trọng số nuScenes trong MMDetection3D (chỉ có KITTI / Waymo); CenterPoint voxel dùng chính backbone
SECOND nên đại diện cho họ SECOND.

## Cài (một lần, ~10 phút)

```powershell
cd <repo P-130>
powershell -ExecutionPolicy Bypass -File tools3d\setup.ps1
```

Tạo `.venv-mm3d` (Python 3.10): PyTorch 2.1.2 + CUDA 11.8, mmcv 2.1.0, mmdet 3.3.0, mmdet3d 1.4.0. Cuối cùng in
tên GPU và phiên bản; báo lỗi thì dán cho nhóm.

## Chạy

```powershell
.venv-mm3d\Scripts\python tools3d\run3d.py all --dataroot ..\v1.0-trainval
```

- Tự tìm các scene thuộc **tập val** có đủ file trên máy (LiDAR keyframe + 10 lần quét trước + 6 camera). Mọi trọng
  số ở đây đều học trên tập train, chấm trên train sẽ bị ảo.
- Tải trọng số (~20–200 MB mỗi mô hình) vào `tools3d/work/ckpts/`, suy luận, chấm mAP / NDS bằng bộ chấm chính thức
  của nuScenes trên đúng các scene đã chạy.
- Một mô hình lỗi (thiếu op, hết VRAM) không chặn các mô hình còn lại; lỗi được ghi vào bảng.
- Thời gian trên RTX 4050 6 GB: vài phút mỗi mô hình LiDAR, 10–20 phút mỗi mô hình camera. Tắt game / ứng dụng
  chiếm VRAM trước khi chạy. Trên RTX 3090: 0.2–0.3 s/keyframe mỗi mô hình LiDAR, BEVFusion 0.54 s/keyframe (2.1 GB VRAM).
- Chạy nhanh để thử: thêm `--max-scenes 4`, hoặc chọn mô hình `-m pointpillars centerpoint_pillar`.

### Thêm dữ liệu (vd. v1.0-mini)

Bảng của `v1.0-trainval` đã chứa cả 850 scene, chỉ thiếu file. Chép file các scene **val** từ thư mục khác vào
dataroot là lần chạy sau tự dùng thêm các scene đó (mini có 4 scene val: 0103, 0553, 0796, 0916; 6 scene còn lại thuộc
train nên bỏ qua):

```powershell
.venv-mm3d\Scripts\python tools3d\run3d.py add-data --dataroot ..\v1.0-trainval --src ..\v1.0-mini
```

Kết quả cần gửi lại cho nhóm (nhỏ, đưa vào git được): cả thư mục `eval/results/det3d/`

- `summary.json`: bảng so sánh (mAP, NDS, AP từng lớp, sai số, precision/recall theo ngưỡng, thời gian, VRAM)
- `<mô hình>/ui_preds.json`: dự đoán của 3 scene demo (scene-0035, scene-0097, scene-0101) để đưa vào UI 3D

File dự đoán đầy đủ và trọng số nằm trong `tools3d/work/` (đã gitignore).

## Mặc định của sản phẩm: một mô hình mạnh + tinh chỉnh theo track

Từ 2026-10-05, bước "Dự đoán 3D" (`predict`) và mô hình `ensemble` trên UI dùng **BEVFusion + tinh chỉnh theo track**
thay cho bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel. Chấm trên 26 scene val có trên PC 3090 (dev 3 scene / held-out 23 scene, 916 keyframe;
chi tiết `eval/results/det3d_strong.md`):

| Cấu hình (đều + track) | mAP dev | **mAP held-out** | NDS held-out | s/keyframe (3090) |
|---|---|---|---|---|
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel (mặc định cũ, `ensemble4`) | **0.653** | 0.641 | 0.703 | 1.05 |
| TransFusion-L (`transfusion_l_track`) | 0.613 | 0.653 | 0.718 | 0.25 |
| **BEVFusion (`ensemble`)** | 0.646 | **0.677** | **0.729** | 0.54 |
| Gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + BEVFusion | 0.662 | 0.666 | 0.718 | 1.59 |

- Trên 3 scene dev bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel vẫn nhỉnh hơn, nhưng held-out (lớn hơn 7 lần) cho BEVFusion hơn 0.036 mAP; gộp thêm
  PointPillars + SSN + CenterPoint pillar + CenterPoint voxel vào BEVFusion không tăng mà chậm gấp 3.
- `predict` tự chọn: **BEVFusion** nếu mọi keyframe có đủ 6 camera kiểu nuScenes (đúng tên kênh, có file, ảnh 1600×900),
  không thì **TransFusion-L** (chỉ LiDAR: KITTI, LiDAR + một camera, video). `--lidar-only` ép dùng TransFusion-L;
  `-m ...` tự chỉ định (vd. `-m centerpoint_voxel centerpoint_pillar ssn pointpillars` để lấy lại bản gộp cũ).
- Mô hình mạnh lỗi (hết VRAM, thiếu op) thì `predict` tự lùi: BEVFusion → TransFusion-L → gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel cũ, có dòng
  "Cảnh báo:" trong log.
- Lần đầu chạy tải trọng số (BEVFusion ~160 MB) và đổi layout conv thưa một lần (`*-mmcvlayout.pth`).

## Tăng độ chính xác không cần huấn luyện: ensemble + tinh chỉnh theo track + TTA

`eval` tự thêm các "mô hình" dẫn xuất, tính từ dự đoán đã có (không suy luận lại):

| Tên | Cách làm | File |
|---|---|---|
| `centerpoint_voxel_track`, `transfusion_l_track` | một mô hình + tinh chỉnh theo track | `tools3d/refine3d.py` |
| `ensemble` | mặc định của sản phẩm: BEVFusion + track (chưa chạy BEVFusion thì TransFusion-L, rồi tới bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel) | `tools3d/refine3d.py` |
| `ensemble4` | gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel rồi tinh chỉnh theo track (mặc định cũ) | `tools3d/refine3d.py` |

**Gộp.** Gom box cùng lớp theo khoảng cách tâm, với bán kính riêng từng lớp. Điểm của box gộp là điểm trung bình nhân
với tỉ lệ mô hình đồng ý: box chỉ một mô hình thấy bị hạ điểm.

**Tinh chỉnh theo track** (kiểu "auto-label offboard": được nhìn cả trước lẫn sau):

- nối box qua các keyframe bằng vận tốc dự đoán;
- mỗi track dùng một kích thước (trung vị);
- tính lại vận tốc bằng sai phân trung tâm, nhưng chỉ khi khớp với vận tốc của mô hình;
- sửa hướng bị lật 180°;
- trộn điểm của track;
- nội suy keyframe bị sót ở giữa track, với điểm thấp để người duyệt xem lại;
- gán `tracking_id`, để xuất nuScenes nối được instance.

**`--tta`** chạy thêm 3 lượt lật trục (x, y, cả hai) cho 4 mô hình LiDAR cũ. Mỗi lượt được lật ngược kết quả về trước
khi gộp. Chậm hơn khoảng 4 lần. BEVFusion / TransFusion-L không dùng TTA (pipeline không có lượt lật, ảnh không lật theo).

Kết quả của bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel trên 3 scene dev (scene-0035/0097/0101). Tham số lấy theo mặc định của CenterPoint / bài báo, không dò trên dữ
liệu chấm:

| Cấu hình | mAP | NDS |
|---|---|---|
| CenterPoint voxel | 0.537 | 0.560 |
| + tinh chỉnh theo track | 0.573 | 0.583 |
| gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel | 0.617 | 0.621 |
| **gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track** (`ensemble`) | **0.644** | **0.643** |
| thêm 2 mô hình camera vào ensemble | 0.639 | — (không dùng) |
| CenterPoint pillar, scene-0035 (4 sweep), + TTA lật | 0.433 → 0.450 | 0.478 → 0.495 |

Những gì đã thử nhưng không dùng:

- **Chấm lại điểm bằng camera** (hồi quy logistic, kiểm tra chéo bỏ từng scene): mAP giảm từ 0.644 xuống 0.58–0.61.
- **Đổi / xoá box theo detector 2D:** sửa đúng 14 box nhưng làm hỏng 39.

**Con số quyết định phải là held-out**, tức 24 scene val còn lại mà khi làm chưa hề nhìn. Chạy trên máy GPU:

```powershell
.venv-mm3d\Scripts\python tools3d\run3d.py run --dataroot ..\v1.0-trainval -m pointpillars ssn centerpoint_pillar centerpoint_voxel --tta
.venv-mm3d\Scripts\python tools3d\run3d.py eval --dataroot ..\v1.0-trainval
```

`eval/results/det3d/summary.json` có thêm `splits.dev` / `splits.heldout` cho từng mô hình.

### Dữ liệu chưa gán nhãn (dự án của end-user)

```powershell
.venv-mm3d\Scripts\python tools3d\run3d.py predict --dataroot <dataset> --version v1.0-custom --out preds.json [--tta]
```

Web gọi lệnh này ở bước "Dự đoán 3D" của dự án: suy luận BEVFusion (hoặc TransFusion-L nếu thiếu camera), tinh chỉnh
theo track, rồi ghi dự đoán mọi keyframe. Không cần thư mục `maps/`, không cần nhãn.

## Đưa vào sản phẩm

Trong môi trường chính của repo, với `NUSCENES_DATAROOT` trỏ tới dữ liệu có 3 scene demo:

```powershell
python -m src.cli label3d --model centerpoint_voxel     # kiểm chứng bằng camera, tạo frame 3D để duyệt
python -m src.cli evaluate3d                            # kết luận kiểm chứng so với nhãn gốc
uvicorn src.main:app                                    # chọn 🧊 3D trên UI
```

## BEVFusion bản gốc đã biên dịch (không bắt buộc)

Bản đã vá trong repo đủ để suy luận. Nếu máy có CUDA Toolkit + trình biên dịch và muốn dùng op gốc (nhanh hơn một chút,
`bev_pool` tốn ít VRAM hơn), clone mmdetection3d, chạy `projects\BEVFusion\setup.py develop` rồi thêm
`--mmdet3d-repo ..\mmdetection3d` vào lệnh `run` / `predict`.

## Thí nghiệm: dựng box 3D từ box 2D ("2D → 3D", 16/10)

`lift2d.py` lấy box 2D của detector v2 trên 6 camera của mọi keyframe (cache JSON theo ảnh trong `<out>/det2d/`), rồi dùng
`src/services/fill3d.propose` (cùng mã gợi ý thêm box của sản phẩm) cho mọi lớp: điểm LiDAR (5 sweep) trong frustum của
box và trên mặt đất → cụm lớn nhất → box 3D (kích thước theo lớp, hướng từ cụm điểm). Kết quả dạng nuScenes để chấm như
các mô hình 3D; `lift2d_eval.py` (venv mm3d) chấm thô, + track, và lai với BEVFusion. Số ở REPORT mục 2c: held-out
0,254 / 0,245 (BEVFusion + track 0,684 / 0,734) — chỉ hợp làm gợi ý, không thay mô hình 3D.

```powershell
P-130\.venv-train\Scripts\python tools3d\lift2d.py --dataroot ..\nuscenes --scenes-file tools3d\scenes26.txt --out results\lift2d --sweeps 5
.venv-mm3d\Scripts\python tools3d\lift2d_eval.py --dataroot ..\nuscenes --work tools3d\work26 --lift results\lift2d\lift_mask.json --out results\lift2d
```
