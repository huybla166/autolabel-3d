# AutoLabel 3D - Auto-labeling Platform for Camera + LiDAR Data

Auto-labels 2D and 3D boxes for autonomous-driving data. YOLOE-26L pre-labels images, BEVFusion pre-labels LiDAR + camera
scenes, and a QA agent cross-checks each box so that people review only the risky ones. Labels export to COCO, YOLO,
nuScenes, KITTI and Waymo v2.

**Result (nuScenes, 23 held-out scenes):** BEVFusion with track refinement reaches mAP 0.677 / NDS 0.729
([full report](eval/report/REPORT.md)).

## Demo

[![AutoLabel 3D demo: reviewing 3D boxes on a LiDAR scene](docs/demo/preview.jpg)](https://drive.google.com/file/d/16Vkgfg2LcUbXzHQsgGdANmrhtzWqzN2X/view)

[Watch the demo (3 min)](https://drive.google.com/file/d/16Vkgfg2LcUbXzHQsgGdANmrhtzWqzN2X/view) or [download it from this repo](docs/demo/autolabel_3d_demo.mp4).

## About this copy

This is a cleaned copy of a private team repository built by a team of 4 in the VinUni AI20K Build Phase, Cohort 4.
It is a joint work of the whole team, not of one person. Development history, course material, internal logs, slides and
fine-tuned weights are not included, so some documents may mention files that are absent here.
Released under the original [MIT License](LICENSE); third-party code keeps its own license
(for example `tools3d/third_party/mmdet3d_bevfusion/LICENSE`).

**My part (Pham Quang Huy):** first version of the 2D auto-label pipeline and the LangGraph QA agent, the three-stream label
QC module (`src/services/qc/`), SAM 2.1 (ONNX) click-to-box integration, evaluation of the VLM QA step, regression testing,
and public deployment through Cloudflare Tunnel.

---

The original documentation follows (in Vietnamese).

## AutoLabel 3D — Auto-label ảnh + LiDAR (2D / 3D), QA Agent đa tín hiệu, Review by exception

> Gán nhãn cho xe tự lái tốn công vì người phải vẽ và soát từng box 2D trên ảnh, box 3D trên LiDAR. AutoLabel 3D để máy
> gán trước (YOLOE-26L cho 2D, BEVFusion cho 3D, box 3D chiếu xuống để sửa nhãn 2D), QA Agent kiểm chứng chéo từng box
> bằng LiDAR, các frame lân cận và hình học để chấm rủi ro. Người chỉ xem kỹ số ít box rủi ro cao, duyệt cả loạt phần
> còn lại, rồi nhãn đã duyệt tự lan sang các frame sau.

![Workflow](docs/workflow.png)

Giao diện thật từng bước (đăng nhập → dự án → frame → duyệt 2D / video / 3D → xuất): [UI Flow.png](UI%20Flow.png).
Kiến trúc: [ARCHITECTURE.md](ARCHITECTURE.md) và [docs/architecture_diagram.md](docs/architecture_diagram.md).

- **Live URL:** [AutoLabel 3D](https://cdanh0301.github.io/AutoLabel-Landing-Page/)
- **Video Demo:** https://drive.google.com/file/d/16Vkgfg2LcUbXzHQsgGdANmrhtzWqzN2X/view
- **Báo cáo kiểm thử:** [eval/results/report.md](eval/results/report.md)

## Workflow

| Bước | Làm gì | Code |
|---|---|---|
| 1. Dữ liệu vào | Video, ảnh, nuScenes, KITTI hoặc LiDAR + camera, tải lên ở trang Dự án. Mọi dữ liệu có LiDAR đổi về bảng nuScenes; video cắt 10 fps, keyframe 2 fps. Keyframe + sweep t-2..t+2, LIDAR_TOP, calib, ego pose | `src/services/ingest/`, `video.py`, `nuscenes_data.py` |
| 2. Gán nhãn trước | **2D:** YOLOE-26L "v2 đa miền" (fine-tune nuImages + nhãn giả KITTI / dashcam Việt Nam); giữ mọi box ≥ 0.10, người duyệt chọn ngưỡng bằng thanh Độ tin cậy (mặc định 0,30). Tuỳ chọn: v3 / v4 (v2 học thêm ảnh đêm BDD chọn bằng active learning, REPORT mục 3g), SAM 3.1 (ô "Mô hình phát hiện 2D", cho miền lạ / lớp mới), YOLOE zero-shot, YOLO26, YOLO-World, Grounding DINO, Florence-2, gộp kiểu WBF. **3D:** BEVFusion + tinh chỉnh theo track (thiếu camera: TransFusion-L). Box 3D chiếu xuống ảnh và gộp vào nhãn 2D | `src/services/detectors/`, `pipeline.py`, `lidar2d.py`, `tools3d/` |
| 3. QA Agent | LangGraph: 3.1 confidence · 3.2 LiDAR · 3.3 temporal (song song) → 3.4 issue (+ hình học) → 3.5 risk. 3D: kiểm chứng từng box bằng 6 camera + điểm LiDAR | `src/agents/`, `verify3d.py` |
| 4. Review by exception | Hàng đợi frame khó nhất trước. Rủi ro thấp duyệt cả loạt; vừa / cao: giữ / xoá / đổi lớp / sửa box; vẽ thêm, ✨ Chọn vật (SAM 2.1), nhận box gợi ý; 3D: ＋ Box bấm vào vật | `src/web/`, `review.py`, `review3d.py` |
| 5. Lan truyền | Duyệt xong một keyframe → nhãn mang sang các keyframe sau (2D: optical flow + ByteTrack hoặc DAM4SAM + BoT-SORT; 3D: vận tốc mô hình + ego pose), dừng trước frame người đã mở | `propagation.py`, `sequence.py`, `propagation3d.py` |
| 6. Correction log | Mỗi thao tác một dòng JSONL: dự đoán, risk, issue, hành động, kết quả cuối; approve / trả lại / hoàn tác ở `events.jsonl` | `corrections.jsonl`, `corrections3d.jsonl` |
| 7. QC | Kiểm lại nhãn cuối sau khi người sửa (chặn approve khi còn lỗi), audit ngẫu nhiên phần duyệt cả loạt, checklist READY, Quick Check file nhãn từ ngoài | `src/services/qc/` |
| 8. Xuất | Chỉ frame đã approve: COCO, YOLO, YOLO-seg, Pascal VOC, CVAT (2D), nuScenes, KITTI, Waymo v2 (3D) | `exporter.py`, `export_coco_client.py`, `export_formats.py`, `export_nusc.py`, `export_kitti.py`, `export_waymo.py` |

**Issue code:** `LOW_CONFIDENCE`, `CLASS_CONFLICT`, `NO_LIDAR_SUPPORT`, `SIZE_DEPTH_MISMATCH`, `FLICKER`,
`RECOVERED_BY_TRACK`, `BOX_TOO_LARGE`, `ASPECT_RATIO_ABNORMAL`; box chỉ camera thấy (dự án có LiDAR) gắn thêm `CAMERA_ONLY`;
nhãn lan truyền thêm `PROP_LOW_CONF`, `PROP_COASTING`, `PROP_CLASS_DIFFERS`.

**Risk:** `risk = 0.60·(1 − score) + 0.25·lidar + 0.0·temporal + 0.15·geometric` → low < 0.17 ≤ medium < 0.40 ≤ high (dò
lại 04/10/2026 cho detector fine-tune: nhóm low sai 9%, nhóm high sai 95% trên held-out, xem
[eval/results/qa_tuning.md](eval/results/qa_tuning.md)). Điểm temporal không giúp xếp hạng nên trọng số 0, nhưng box có
issue bất kỳ (kể cả `FLICKER`) luôn ≥ 0.17 nên không bao giờ bị duyệt theo lô. Mọi ngưỡng và trọng số nằm trong
[configs/autolabel.yaml](configs/autolabel.yaml).

## Demo nhanh (không cần GPU, không cần nuScenes)

```bash
pip install -r requirements.txt
python scripts/download_sam_onnx.py   # tuỳ chọn, 117 MB: SAM 2.1 cho nút "✨ Chọn vật" (không có vẫn chạy, dùng GrabCut)
python -m src.demo
# mở http://localhost:8000 → chọn tab Video trên thanh trên cùng
```

Lệnh này sinh một video đường phố tổng hợp 16 giây (`data/demo/street_demo.mp4`), cho nó đi qua đúng đường xử lý
của video tải lên (cắt frame 10 fps, keyframe 2 fps, detect, QA Agent) bằng một detector demo tìm vật thể theo
màu, rồi mở UI trên workspace riêng `data/demo/workspace` (không đụng dữ liệu thật). `python -m src.demo --reset` sinh
lại từ đầu, `--no-serve` chỉ sinh dữ liệu, `--port` đổi cổng. Kịch bản trình diễn từng bước:
[docs/demo-script.md](docs/demo-script.md); kịch bản video MVP 3 phút: [docs/demo-g2.md](docs/demo-g2.md).

## Web cho end-user: Dự án (tải dữ liệu lên → gán nhãn → duyệt → xuất)

```bash
uvicorn src.main:app --port 8000      # mở http://localhost:8000 → trang Dự án
```

Thanh trên cùng: **Dự án** · **Frame** (mọi frame của dự án đang mở: trạng thái, số box theo mức rủi ro, người được giao,
thêm lớp nhãn riêng) · **Xuất dữ liệu** · **Nhật ký** (nhật ký bảo mật, admin / owner) · chế độ Sáng / Tối.

**Tạo dự án mới** → kéo thả file. Mỗi dự án có thư mục riêng `data/projects/<id>/` (file tải lên, dữ liệu đã đổi sang
nuScenes, workspace nhãn, log). Các bước chạy nền, lần lượt, trên một GPU; thẻ dự án hiện tiến độ, thời gian còn lại và
cảnh báo của từng bước. Bấm **Duyệt 2D** / **Duyệt 3D** / **Duyệt video** / **Duyệt ảnh** để mở giao diện duyệt trên
đúng dự án (`/ui/?project=<id>`). Xoá dự án (owner / admin, gõ lại tên để xác nhận) đưa vào thùng rác, khôi phục được
trong 7 ngày. Tên dự án trùng thì tự thêm " (2)", " (3)"…

| Dữ liệu tải lên | Nhận dạng | Các bước |
|---|---|---|
| Video mp4 / mov / avi / mkv / webm | tự động | cắt 10 fps → gán nhãn 2D keyframe 2 fps + QA → lan truyền khi duyệt |
| Ảnh jpg / png (nhiều file hoặc .zip) | tự động | gán nhãn 2D từng ảnh + QA |
| nuScenes (.zip có `v1.0-*/`, `samples/`, `sweeps/`) | `v1.0-*/scene.json` | nhận dữ liệu → 2D + QA → dự đoán 3D → gộp box 3D vào 2D → kiểm chứng 3D |
| KITTI object (`velodyne/ image_2/ calib/`) hoặc tracking (`velodyne/0000/ image_02/0000/ calib/0000.txt`, `oxts/`) | cấu trúc thư mục | đổi sang nuScenes (trục, calib, pose từ oxts) → như nuScenes |
| LiDAR rời + camera (định dạng dưới) | `calib.json` + `lidar/` | đổi sang nuScenes → như nuScenes |

Với dữ liệu có LiDAR, phần 3D gồm:

- **Dự đoán 3D:** `tools3d/run3d.py predict` trong môi trường `.venv-mm3d`: BEVFusion nếu mọi keyframe đủ 6 camera kiểu
  nuScenes, không thì TransFusion-L; rồi tinh chỉnh theo track. Máy chưa cài môi trường 3D thì dự án chỉ có nhãn 2D và
  thẻ dự án báo rõ lý do. Ô "3D TTA" khi tạo dự án thêm 3 lượt lật trục, chỉ áp cho các mô hình LiDAR cũ (PointPillars,
  SSN, CenterPoint) khi phải lùi về chúng; BEVFusion / TransFusion-L không dùng TTA.
- **Gộp box 3D vào nhãn 2D:** box 3D chiếu xuống ảnh, gộp với box của detector ảnh (dùng lại cache detection), QA chấm
  lại; chỉ đụng frame chưa ai mở.
- **Kiểm chứng 3D:** kiểm từng box bằng 6 camera + điểm LiDAR để xếp mức rủi ro.

**Xuất dữ liệu** (trang Xuất dữ liệu, chỉ hiện định dạng hợp với dữ liệu; chỉ frame đã duyệt, tuỳ chọn kèm box 3D chưa
duyệt):

- **COCO (2D):** `annotations.json` + `images/` đã làm mờ mặt / biển số; bộ ảnh giữ tên file và cỡ gốc, video là
  `<tên video>_<số frame>.jpg`.
- **YOLO / YOLO Segmentation / Pascal VOC / CVAT XML (2D):** cùng ảnh đã làm mờ, khác file nhãn
  (`src/services/export_formats.py`): YOLO `labels/*.txt` + `data.yaml`; YOLO Segmentation mỗi dòng là polygon (box không có
  mask thì 4 góc box); Pascal VOC `Annotations/*.xml` + `JPEGImages/`; CVAT `annotations.xml` (CVAT for images 1.1). Chọn
  được ở trang Xuất dữ liệu hoặc menu **Xuất** trên thanh trên cùng của màn hình gán nhãn.
- **nuScenes (3D):** `sample_annotation` + `instance` (box cùng `track_id` là một instance), `visibility_token`,
  `attribute_tokens`, kèm các bảng nuScenes để mở bằng nuscenes-devkit.
- **KITTI (3D):** ảnh, velodyne, calib (`P0`…`P3`), `label_2` với tên lớp KITTI; đọc lại được bằng `KittiDB` của
  nuscenes-devkit.
- **Waymo v2 (3D):** `training/lidar_box/<scene>.parquet` theo LiDARBoxComponent, box cùng track cùng `laser_object_id`
  (cần `pyarrow`).

Nhãn không đổi so với lần xuất trước thì trả lại file cũ, không tạo file trùng.

**Làm việc nhiều người** (kiểu CVAT / Google Docs, `src/services/users.py`): đăng ký ở `/ui/login.html` (người đầu tiên là
admin); ở thẻ dự án bấm **Thành viên** → nhập email, chọn vai trò → **Tạo link mời** (gửi mail nếu đặt `SMTP_*`, không thì
copy link gửi tay). Người được mời mở link, hoặc đăng nhập bằng đúng email đó rồi bấm **Tham gia** ở dải lời mời trên trang
Dự án. **Chia việc** chia đều frame chưa duyệt cho các thành viên đã tick. Trong trang gán nhãn: chip **Của tôi** lọc frame
được giao, tên người duyệt lấy theo tài khoản, ai đang mở frame nào hiện 🔒 ở hàng đợi; frame người khác đang mở chỉ xem
được (có "Lấy quyền sửa"). Mỗi người có bộ cài đặt riêng ở ⚙; "Áp dụng lại" chỉ chạy trên frame của mình. Vai trò: owner
mời / chia việc / xoá dự án, reviewer duyệt / trả lại / chia việc, annotator gán nhãn. Bật `AUTH_REQUIRED=1` để bắt buộc
đăng nhập (trang chưa đăng nhập tự chuyển sang login rồi quay lại đúng chỗ). Mọi đăng nhập, tạo / xoá / khôi phục dự án,
xuất, mời, duyệt / trả lại được ghi vào `data/audit.jsonl` (trang **Nhật ký**).

**Định dạng "LiDAR rời + camera"** (zip; tên frame giống nhau giữa `lidar/` và các thư mục camera):

```
calib.json
lidar/000000.bin | .pcd | .npy     float32 x y z [cường độ]
CAM_FRONT/000000.jpg               mỗi camera một thư mục, tên = tên camera trong calib.json
poses.json       (tuỳ chọn)        {"000000": [[4x4 ego -> thế giới]], ...}   có thì gộp được nhiều lần quét + track
timestamps.json  (tuỳ chọn)        {"000000": 12.30, ...} giây; không có thì dùng frame_rate
```

```json
{
  "frame_rate": 10,
  "lidar": {"axes": "x_forward", "to_ego": [[1,0,0,0],[0,1,0,0],[0,0,1,1.8],[0,0,0,1]]},
  "cameras": {
    "CAM_FRONT": {"intrinsic": [[1266,0,816],[0,1266,491],[0,0,1]],
                  "lidar_to_camera": [[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]]}
  }
}
```

- `axes` là `x_forward` (x trước, y trái, như KITTI / Velodyne) hoặc `x_right` (như nuScenes).
- `to_ego` mặc định là LiDAR cao 1.8 m, cùng hướng xe.
- Camera đầu tiên dùng cho gán nhãn 2D.
- Khi nhập, ngoại vi `lidar_to_camera` của từng camera được kiểm tra bằng cách khớp mép vật trong LiDAR với cạnh ảnh trên
  ~30 keyframe (`src/services/calib_refine.py`, cấu hình `calib_refine` trong `configs/autolabel.yaml`). Tinh chỉnh dịch
  quá 1° thì bước Nhận dữ liệu báo "hiệu chuẩn có thể lệch" trên trang Dự án; đặt `calib_refine.apply: true` để dùng
  ngoại vi tinh chỉnh. Chỉ sửa được góc xoay lệch tới ~3°; tịnh tiến và khai sai trục phải sửa tay. Kiểm tra một bộ dữ
  liệu bất kỳ: `python tools3d/calib_check.py --dataroot <dataroot> --version <version> --cameras all`.

### Web không GPU + worker GPU (chế độ remote)

Máy chủ web (ví dụ Railway, không có GPU) đặt `PROCESSING_MODE=remote` và `WORKER_TOKEN`; máy có GPU chạy
`python -m src.worker --server https://<app>.up.railway.app` với cùng `WORKER_TOKEN`. Worker chỉ kết nối ra ngoài (không
mở cổng), nhận việc qua `/api/v1/worker/*`: xử lý dự án mới, "Áp dụng lại" cài đặt, lan truyền DAM4SAM, thêm mô hình 3D,
đánh giá trước / sau, làm mờ lại ảnh. Kết quả về theo đợt nên người dùng duyệt được trước khi cả dự án xong; file người
dùng sửa trong lúc chờ được giữ. File lớn tải lên theo phần (`/api/v1/uploads`). Hướng dẫn đầy đủ:
[docs/deploy-railway.md](docs/deploy-railway.md).

Cách nhanh hơn để cho người ngoài dùng thử, chạy luôn trên máy có GPU: `scripts\start_public.ps1` bật server và mở link
công khai `*.trycloudflare.com` qua Cloudflare Quick Tunnel (cần `cloudflared`; bật đăng nhập + tự đăng ký cho lần chạy đó,
`-InviteOnly` để chỉ vào bằng link mời; link đổi mỗi lần chạy, mỗi request tải lên tối đa 100 MB). Dừng:
`scripts\stop_public.ps1`.

## Quick Start (nuScenes thật)

Yêu cầu: Python 3.11, GPU NVIDIA (chạy được trên RTX 3060 6GB; CPU cũng chạy nhưng chậm). Mặc định
(`src/config.py`) đọc nuScenes trainval blob01 ở `./data/nuscenes-trainval` (`v1.0-trainval-blob01`: 85 scene, 3376
keyframe, đủ 6 camera + LiDAR) và ghi vào workspace `./data/workspace-trainval-yoloe`. Dùng bản mini: đặt
`NUSCENES_DATAROOT=./v1.0-mini-001`, `NUSCENES_VERSION=v1.0-mini` (và một `WORKSPACE_DIR` riêng) trong `.env`.

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-ml.txt
python scripts/download_weights.py   # YOLOE-26-L + text encoder MobileCLIP2 -> weights/ (kiểm SHA256)
pip install git+https://github.com/ultralytics/CLIP.git  # tokenizer cho YOLOE / YOLO-World

# 1-3. Auto-label + QA Agent (detection được cache theo model, chạy lại rất nhanh)
python -m src.cli run --limit 40                 # 40 keyframe đầu
python -m src.cli run                            # mọi keyframe của dataroot
python -m src.cli run --detectors yolo_world --overwrite   # đổi model (detection cũ vẫn trong cache)
python -m src.cli run --detectors yoloe yolo26 --overwrite   # gộp nhiều model

# Đánh giá so với GT (mAP + flag recall/precision) -> eval/results/autolabel2d_eval.md
python -m src.cli evaluate

# 4-6. UI review
uvicorn src.main:app --port 8000
# mở http://localhost:8000 (workspace chung: /ui/; dự án: trang Dự án)

# Lan truyền nhãn trên video (tuỳ chọn thêm detect-sweeps để tracker có detection ở mọi ảnh 12Hz)
python -m src.cli detect-sweeps --scenes scene-0061        # GPU; `run` đã cache sẵn sweep t-2..t+2
python -m src.cli propagate scene-0061_000                 # hoặc tự chạy khi duyệt frame trong UI
python -m src.cli eval-propagation                         # -> eval/results/propagation_eval.md
python -m src.cli trackeval                                # HOTA / MOTA / IDF1 của nhãn lan truyền 2D và box 3D
python -m src.cli profile --limit 10                       # thời gian từng bước, không dùng cache
```

Chỉ chạy UI / test (không cần GPU): `pip install -r requirements.txt`, rồi `pytest` hoặc `uvicorn`.

Test nhanh trên vài scene ngẫu nhiên của bản trainval (chỉ chọn scene có ảnh trên máy), rồi auto-label đúng các scene đó:

```bash
python scripts/pack_nuscenes_subset.py --dataroot ../v1.0-trainval --version v1.0-trainval \
    --random 2 --seed 20260927 --window 20 --with-lidar --workspace none --out ../nusc_random.zip
```

Giải nén zip vào thư mục repo, trỏ `.env` vào `autolabel_subset/` (README.txt trong zip), chạy `run` như trên. Bản rút
gọn (~60 MB) cũng dùng để gửi cho thành viên chưa tải đủ 48 GB dataset.

## UI

Thanh trên cùng của màn hình duyệt: tab chế độ (**Ảnh** / **2D**, **Video**, **3D**), **Phím tắt**, **Hướng dẫn** (hướng
dẫn gán nhãn: định nghĩa lớp, quy tắc vẽ box, ca dễ nhầm, `src/web/guideline.md`), toàn màn hình, ⚙ **Cài đặt**, tài khoản.
Mỗi dự án chỉ hiện tab hợp với dữ liệu: video → Video; ảnh → Ảnh; có LiDAR → 3D và 2D. Workspace chung (`/ui/` không kèm
`?project=`) có đủ Ảnh / Video / 3D. Tab **Log**, **QC**, **Metrics** dành cho người phát triển: thêm `?dev=1` vào URL.
Màn hẹp hơn 1100 px: danh sách bên trái và cột Đối tượng thành ngăn kéo. Lần đầu mở có hướng dẫn 3 bước.

Chế độ Ảnh / 2D:

- **Hàng đợi frame** sắp theo frame risk (khó nhất lên đầu), lọc theo trạng thái (chưa mở / đang sửa / đã duyệt / bị trả lại).
- **Canvas**: box tô màu theo risk (xanh / vàng / đỏ, luôn có nhãn chữ), box `RECOVERED_BY_TRACK` nét đứt, **box gợi ý**
  nét chấm "? lớp điểm" (detector thấy với điểm 0.15–0.30: bấm vào rồi Enter để nhận, hoặc "Bỏ gợi ý"; ô **Gợi ý** bật /
  tắt). Ô **LiDAR** (`L`, dự án có point cloud) phủ điểm LiDAR màu theo độ sâu. Ô **Mô hình** đổi detector 2D (v2 đa
  miền / v3, v4 học thêm ảnh đêm / v1 fine-tune / v0 open-vocab).
- **Zoom**: lăn chuột trên ảnh (phóng quanh con trỏ), `+` / `−`, `0` về vừa khung; khi phóng to kéo vùng trống để di
  chuyển ảnh. Kéo box đã có quá 3 px là vào chế độ sửa, thả là tự lưu ("Đã lưu · Ctrl+Z").
- **Tính nhất quán thời gian** t-2 … t+2: xem object đang chọn có / không ở từng sweep; click để mở sweep đó và **sửa tự
  do** (giữ / xoá / đổi lớp / sửa box / vẽ thêm, `Esc` quay về keyframe). Box ở sweep không được xuất; sửa để FLICKER /
  RECOVERED_BY_TRACK, risk và lan truyền của keyframe đúng hơn, keyframe được tính lại ngay.
- **Cột Đối tượng**: ô đếm rủi ro thấp / vừa / cao, mục **Nhãn cuối** (cảnh báo QC, có nút áp đề xuất hoặc "Đã kiểm, giữ
  nguyên"), thẻ từng box (lớp, điểm risk, khoảng cách, số điểm LiDAR, số sweep thấy, issue code, crop + lý do), nút
  **Duyệt hết rủi ro thấp** (`A`), hoàn tác / làm lại, **Trả lại** (`R`, bắt buộc lý do), **Duyệt frame** (`Enter`).

Chế độ Video:

- Danh sách video bên trái (mỗi scene nuScenes là một video; mp4 tải lên bằng nút **Tải lên mp4**, server cắt frame ngay,
  auto-label + QA chạy nền).
- **Timeline** dưới khung ảnh: mỗi keyframe một thẻ (ảnh thu nhỏ, thời điểm, số object chờ duyệt, vạch màu risk). ★ =
  người đã duyệt, ↦ = nhãn lan truyền chưa ai mở. Bấm vào thẻ, hoặc kéo thẻ thả lên khung ảnh, để mở frame đó và chỉnh
  như chế độ Ảnh. Nút đầu / trước / **▶ Phát** / sau / cuối (`Space` phát / dừng).
- **Lan truyền**: duyệt xong một frame là nhãn được mang sang các frame sau của video và UI mở luôn frame kế tiếp chưa
  duyệt. Nhãn lan truyền ghi `↦ c 0.82` (c_prop = độ tin cậy lan truyền). Box người đã xoá được tự xoá ở frame sau
  (thẻ ghi "✗ tự xoá", bấm Giữ để khôi phục). Nút **↦ Lan truyền** (`T`) chạy lại từ frame đã duyệt, ví dụ sau khi
  đổi cách lan truyền.
- Video không có LiDAR / calibration nên các check LiDAR tự bỏ qua, risk dựa trên score, temporal và hình học.

**✨ Chọn vật** (`M`, chế độ Ảnh và Video): thay vì kéo vẽ box, bấm vào vật để SAM 2.1 tự tách mask + box. Bấm thêm để mở
rộng vùng, chuột phải (hoặc `Shift` + bấm) để loại vùng thừa, hoặc kéo một khung thô quanh vật. Mặc định chạy SAM 2.1
bản ONNX, không cần GPU (tải model một lần: `python scripts/download_sam_onnx.py`, 117 MB): lần bấm đầu trên mỗi ảnh
khoảng 2 giây trên CPU, các lần sau khoảng 0,1 giây. Chưa tải model thì tự lùi về GrabCut.

**Cách lan truyền** (ô chọn cạnh nút ↦ Lan truyền): **Optical flow + ByteTrack** (mặc định) dời box theo optical flow
rồi ghép với box YOLO đã cache, chạy CPU. **DAM4SAM + BoT-SORT** bám từng vật đã duyệt bằng SAM 2.1 có bộ nhớ, ghép thêm
theo ngoại hình (cần GPU và `tools2d/DAM4SAM`, chạy nền có thanh tiến độ). Trên 20 scene held-out với detector v2, hai cách
ngang nhau về HOTA (0.645); cách thứ hai bớt việc phải sửa ở keyframe sau từ 70.4% lên 71.7% nhờ giữ được vật bị che, đổi
lại chậm ×3.6 ([eval/report/REPORT.md](eval/report/REPORT.md), mục 5).

**⚙ Cài đặt** (lưu theo dự án và theo từng người): mô hình phát hiện 2D, số keyframe lan truyền tối đa, kiểm tra cuối
bằng VLM; mục **Nâng cao**: ngưỡng giữ box, ngưỡng box gợi ý, tính lại score theo sweep, so khớp sweep bằng optical
flow, cách dự đoán / ghép của lan truyền 2D, giữ track 3D khi mất dấu, nhận lại vật bị che. Mỗi mục có ô ⓘ giải thích.
Đổi mục cần áp dụng lại thì hiện dải "N frame chưa áp dụng" + nút **Áp dụng lại** (frame chưa ai mở, dùng cache detection);
**Chạy đánh giá** so sánh trước / sau trên frame có GT.

Phím tắt (`?` mở bảng đầy đủ): `↑/↓` chọn object · `K` giữ · `D` / `Del` xoá · `C` đổi lớp · `E` sửa box · `B` vẽ box
mới · `M` chọn vật · `A` duyệt rủi ro thấp · `Enter` duyệt frame / lưu box · `R` trả lại · `N/P` frame kế / trước ·
`L` LiDAR · `+ / − / 0` zoom · `Ctrl+Z` / `Ctrl+Y` hoàn tác / làm lại · `Esc` huỷ chọn; chế độ Video thêm `T` lan
truyền · `Space` phát / dừng.

## QC (kiểm soát chất lượng)

QA Agent chỉ chấm box **detector** lúc pipeline chạy. QC lo phần còn lại: nhãn người sửa, phần duyệt theo lô, và
file nhãn từ ngoài. Cảnh báo QC của frame hiện ngay ở mục **Nhãn cuối**; tab QC (`?dev=1`) có audit, checklist và
Quick Check. Ba luồng:

| Luồng | Khi nào | Làm gì |
|---|---|---|
| **QC nhãn cuối** | Sau mỗi thao tác của người, khi approve frame, khi xuất | Box người vẽ / đã sửa / đổi lớp được kiểm lại hình học + LiDAR (`NO_LIDAR_SUPPORT`, `SIZE_DEPTH_MISMATCH`, `ASPECT_RATIO_ABNORMAL`, `BOX_TOO_LARGE`); cả frame được kiểm box trùng (`DUPLICATE_BOX`), box khác lớp chồng khít (`OVERLAP_CROSS_CLASS`), box hỏng / ra ngoài ảnh / lớp lạ (error). Còn lỗi thì **không approve được**: sửa (có nút áp đề xuất), hoặc xác nhận cảnh báo "đã kiểm, giữ nguyên" kèm lý do. Sửa box sau khi xác nhận thì cảnh báo hiện lại |
| **Audit ngẫu nhiên** | Tab QC | Object duyệt theo lô không ai xem riêng, nên tỉ lệ sửa nhóm low trong Metrics luôn ≈ 0. Audit lấy mẫu ngẫu nhiên (seed lưu lại) cho người xem từng cái (`Y` đúng / `X` sai), ước lượng tỉ lệ lỗi còn lọt bằng khoảng Wilson 95%; mẫu frame để ước lượng vật bị sót. Mẫu sai → frame mở lại, object quay về chờ duyệt (`AUDIT_FAILED`) |
| **Quick Check** | Tab QC, `POST /qc/quick-check`, `python -m src.cli quick-check` | Kiểm nhanh file nhãn (COCO `.json`, `labels.jsonl`, `{"frames": [...]}`) của người gán thuê ngoài / tool khác / bản export cũ, **không ghi gì**. Frame có trong workspace được đối chiếu thêm LiDAR và detection đã lưu: `POSSIBLY_MISSING` (detector thấy ổn định mà file không có, kèm box đề xuất), `MODEL_DISAGREES` |

**Checklist READY** (tab QC, `GET /qc/report`, `python -m src.cli qc-report`): có frame đã approve · nhãn cuối
không còn lỗi QC mở · mỗi track giữ một lớp · correction log khớp nhãn đang lưu · audit object và audit frame đạt.
Frame còn lỗi QC bị bỏ khi xuất. Bản export của workspace chung (`POST /api/v1/export`) có thêm `qa_report.md`,
`qc_log.jsonl` (mọi xác nhận / kết quả audit), và `manifest.json` ghi trạng thái READY, nguồn gốc nhãn (model / track /
human / propagated / suggestion, số object duyệt theo lô), SHA256 từng file, băm config và commit.

Đo trên 79 keyframe nuScenes thật trong workspace: QC trên output detector chưa sửa báo **0** lỗi (không làm ồn luồng
review); Quick Check GT nuScenes (nhãn đúng, 1140 box) báo nhầm ~2% nhãn (`NO_LIDAR_SUPPORT` 1.0%,
`SIZE_DEPTH_MISMATCH` 0.5%), chạy ~4 ms/frame; Quick Check bản export của chính hệ thống: 0 lỗi mở.
Ngưỡng nằm ở mục `qc:` trong [configs/autolabel.yaml](configs/autolabel.yaml).

## Phần 3D

Mô hình 3D đã huấn luyện sẵn trên nuScenes (MMDetection3D, môi trường riêng `.venv-mm3d`, xem
[tools3d/README.md](tools3d/README.md)) sinh pre-label box 3D. Mặc định của sản phẩm: **BEVFusion + tinh chỉnh theo
track** (LiDAR + 6 camera); dữ liệu không đủ 6 camera kiểu nuScenes dùng TransFusion-L + track. Các mô hình khác chọn được
ở ô "Mô hình 3D" (TransFusion-L, CenterPoint voxel / pillar, SSN, PointPillars, FCOS3D, PGD, các bản gộp). QA Agent kiểm
chứng từng box bằng 6 camera + LiDAR, không dùng nhãn gốc (`src/services/verify3d.py`, port từ `scripts/verify_objects.py`
của nhóm 3D):

| Kết luận | Mức | Ý nghĩa |
|---|---|---|
| `DUNG` | low | detector 2D thấy đúng lớp ở đúng chỗ box chiếu xuống |
| `DUNG VAT, BOX LECH` | medium | cùng lớp nhưng box chiếu lệch (IoU thấp) |
| `CAMERA KHONG XAC NHAN` | medium | ảnh rõ, detector không thấy, nhưng có điểm LiDAR trong box |
| `CHUA DU THONG TIN` | medium | bị che / tối / quá xa, không kết luận được |
| `SAI LOP` | high | detector thấy vật khác lớp ở đúng chỗ đó |
| `NGHI BAO NHAM` | high | ảnh rõ, không có vật, không có điểm LiDAR |

```bash
# 1. Suy luận + chấm mAP/NDS các mô hình trên máy có GPU (môi trường riêng, xem tools3d/README.md)
.venv-mm3d\Scripts\python tools3d\run3d.py all --dataroot ..\v1.0-trainval
#    "ensemble" = mặc định của sản phẩm: BEVFusion + tinh chỉnh theo track. Held-out 23 scene: mAP 0.677 / NDS 0.729
#    (bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel cũ, "ensemble4": 0.641 / 0.703), xem eval/results/det3d_strong.md
# 2. Kiểm chứng bằng camera, tạo frame 3D cho UI (môi trường chính)
python -m src.cli label3d --model ensemble
python -m src.cli evaluate3d --model ensemble   # kết luận kiểm chứng so với nhãn gốc
```

UI 3D: khung 3D (xoay / zoom, điểm LiDAR màu theo độ cao, box màu theo mức rủi ro), BEV nhìn từ trên (`V`), ảnh camera có
box chiếu xuống (camera tốt nhất tự chọn, `1`–`6` đổi camera). Hàng đợi keyframe sắp theo rủi ro; cột phải chia box theo
Rủi ro cao / vừa / thấp và "Đã xử lý" (sửa / xoá / khôi phục được cả box đã xử lý); từng box: giữ / xoá / đổi lớp / sửa;
**Duyệt hết rủi ro thấp** rồi **Duyệt frame**; duyệt xong một keyframe là box lan sang các keyframe sau (bù chuyển động xe +
dịch theo vận tốc, lớp / kích thước theo người, box người đã xoá tự xoá).

- **Ảnh BEV** (`I`): 6 camera ghép thành ảnh nhìn từ trên xuống bằng homography mặt đường
  (`src/services/bev.py`), trải dưới point cloud. Thấy được vạch kẻ đường, lề, vị trí xe trên làn quanh cả xe thay vì
  nhìn từng camera một. Mặt đường ghép thêm từ ±4 keyframe cùng scene (nối bằng ego pose), mỗi ô lấy từ lần camera
  nhìn gần nhất: chỗ bị xe che được lấp, ảnh ở xa hết nhoè. Lần đầu mở một frame mất vài giây (sau đó lấy từ cache).
- **＋ Box** (`B`, cho vật mô hình bỏ sót): chọn lớp rồi **bấm vào vật**: app lấy cụm điểm LiDAR quanh chỗ bấm (bỏ mặt
  đường), dựng box theo hướng có đáy nhỏ nhất, co khít và bù phía khuất bằng cỡ trung bình của lớp. Hoặc kéo trên mặt
  đường từ đuôi tới đầu vật để vẽ tay. Box tự đặt đáy lên mặt đường; `F` co khít đám điểm LiDAR. Box hiện ngay trên ảnh
  camera để so.
- **Sửa box** (`E`): kéo trong box để di chuyển, chấm góc để đổi cỡ, chấm vàng để xoay; hoặc phím `←↑→↓` (theo màn hình),
  `Q/E` xoay, `[ ]` dài, `; '` rộng, `- =` cao, `Shift` bước lớn; hoặc gõ số trong thẻ sửa. `Enter` lưu, `Esc` huỷ.
  Box gốc của mô hình được giữ trong `original_box` và log để đo mô hình lệch bao nhiêu.

Phím: `↑/↓` chọn box · `K` `D` `C` `E` · `B` ＋ Box · `A` · `Enter` · `V` đổi khung 3D / từ trên · `I` ảnh BEV ·
`L` ẩn / hiện LiDAR · `1`–`6` camera · `N/P` frame. Nút **↦ Lan truyền** chạy lại lan truyền từ keyframe đã duyệt.

## Kết quả đánh giá

Mọi số so với **nhãn gốc nuScenes**, trên tập không dùng để chọn cấu hình. Report đầy đủ:
[eval/report/REPORT.md](eval/report/REPORT.md); bảng so sánh mọi phương pháp đã dùng (có / không dùng thì tăng / giảm bao
nhiêu): [eval/results/bang-so-sanh.md](eval/results/bang-so-sanh.md); test case thủ công với output thực tế:
[docs/eval-evidence.md](docs/eval-evidence.md).

| Phần | Cấu hình đang dùng | Kết quả | Thời gian |
|---|---|---|---|
| Detector 3D | BEVFusion + tinh chỉnh theo track | **mAP 0.677 · NDS 0.729** · P 0.87 · R 0.79 (held-out 23 scene) | 0.54 s / keyframe (RTX 3090) |
| Detector 2D | YOLOE-26-L đa miền | **mAP50 0.596** · P 0.539 · R 0.782 (held-out 4,852 keyframe CAM_FRONT); BDD100K (miền chưa train) 0.475 | 0.069 s / ảnh (GPU) |
| Gộp box 3D vào 2D | Box 3D chiếu xuống ảnh, box chỉ camera thấy bị hạ điểm | 6 camera, 5,742 ảnh: mAP50 0.560 → 0.672, **box phải sửa −35%** (23,432 → 15,184) | — |
| QA Agent 2D | risk 0.60 / 0.25 / 0.15, ngưỡng 0.17 / 0.40 | Nhóm duyệt theo lô sai 8.9% (trước khi dò lại: 47.8%); box sai lọt qua duyệt lô 3,621 → 280; AUC 0.916 | 0.044 s / keyframe |
| QA Agent 3D | Kiểm chứng box bằng 6 camera | 51% box tự duyệt, 93% trong số đó đúng; bắt 86% box sai (CenterPoint voxel, 3 scene dev) | — |
| Lan truyền 2D | Optical flow + ByteTrack | HOTA 0.645 · IDF1 0.819 · **bớt 70.4% việc** ở keyframe sau (held-out 20 scene, detector v2) | 269 s / 20 scene (CPU) |
| Lan truyền 3D | Vận tốc mô hình + giữ track 4 keyframe | P 0.940 · R 0.653 · F1 0.770 | ≈ 0 |

So với điểm xuất phát: 3D mAP từ 0.578 (CenterPoint voxel, mô hình đơn tốt nhất ban đầu) lên 0.677; 2D mAP50 từ 0.312
(YOLOE zero-shot) lên 0.596. Với ít nhãn, active learning chọn 4,000 frame nhắm lớp yếu đã hơn chọn ngẫu nhiên 8,000
frame (mAP50 nuImages val 0.715 so với 0.709, REPORT mục 3b). Các thử nghiệm không đưa vào mặc định (TTA 2D, lưới ô, VESPA,
OC-SORT, rescore theo sweep, mô hình camera trong ensemble 3D) và lý do: REPORT mục 7, PRD mục "Lịch sử tối ưu".

## Biến môi trường

Chép `.env.example` thành `.env` (không commit). Mọi biến đều có mặc định trong `src/config.py`, nên không có `.env`
vẫn chạy được bản demo.

| Biến | Mặc định | Dùng để |
|---|---|---|
| `NUSCENES_DATAROOT` | `./data/nuscenes-trainval` | Thư mục nuScenes (`v1.0-*/`, `samples/`, `sweeps/`); bản mini: `./v1.0-mini-001` |
| `NUSCENES_VERSION` | `v1.0-trainval-blob01` | `v1.0-trainval-blob01`, `v1.0-trainval` hoặc `v1.0-mini` |
| `WORKSPACE_DIR` | `./data/workspace-trainval-yoloe` | Workspace chung của CLI và chế độ Ảnh / Video ngoài dự án: frame, nhãn, cache detection, correction log |
| `PROJECTS_DIR` | `./data/projects` | Dự án của end-user, mỗi dự án một thư mục con (thùng rác ở `.trash/`) |
| `AUTOLABEL_CONFIG` | `./configs/autolabel.yaml` | Mô hình, ngưỡng, trọng số QA Agent, lan truyền |
| `REVIEWER_NAME` | `annotator` | Tên ghi vào correction log khi không đăng nhập |
| `MM3D_PYTHON` | (tự tìm `.venv-mm3d`) | Python của môi trường MMDetection3D cho bước 3D |
| `SAM_ONNX_DIR` | `./weights/sam2-onnx` | Thư mục model SAM 2.1 ONNX của nút "Chọn vật" (`scripts/download_sam_onnx.py` tải về đây) |
| `SAM_ONNX_PROVIDERS` | `CUDAExecutionProvider,CPUExecutionProvider` | Thứ tự backend ONNX Runtime; không có GPU thì tự dùng CPU |
| `SAM_MIN_RAM_GB` | `2` | "Chọn vật" chỉ dùng SAM 2.1 khi máy chủ có từ ngần này GB RAM, không thì GrabCut |
| `DAM4SAM_DIR` | `./tools2d/DAM4SAM` | Bản clone DAM4SAM cho cách lan truyền "DAM4SAM + BoT-SORT" và `scripts\tasks.ps1 dam4sam` |
| `USERS_FILE` | `./data/users.json` | Tài khoản, phiên, lời mời |
| `AUTH_REQUIRED` | `false` | `true`: phải đăng nhập mới dùng API / UI |
| `AUTH_OPEN_SIGNUP` | `false` | Cho tự đăng ký sau người đầu tiên (mặc định chỉ vào qua lời mời) |
| `PUBLIC_URL` | (lấy từ request) | Gốc của link mời gửi cho người khác, vd `http://192.168.1.10:8000` |
| `SHARED_WORKSPACE_ADMIN_ONLY` | `true` | Khi `AUTH_REQUIRED`: workspace chung (`/api/v1/frames`...) chỉ admin; người dùng thường chỉ vào dự án mình là thành viên |
| `PROCESSING_MODE` | `local` | `remote`: máy chủ web không tự xử lý, máy có GPU chạy `python -m src.worker` nhận việc ([docs/deploy-railway.md](docs/deploy-railway.md)) |
| `WORKER_TOKEN` | — | Khoá bí mật dùng chung giữa máy chủ và worker (chế độ remote); trống = tắt API worker |
| `WORKER_SERVER` | — | Chỉ worker dùng: URL máy chủ web, vd `https://<app>.up.railway.app` |
| `WORKER_LEASE_S` | `600` | Worker im lặng quá ngần này giây thì việc được giao lại |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` | — | Gửi mail mời; chưa đặt thì UI hiện link để gửi tay |
| `APP_HOST`, `APP_PORT`, `APP_ENV`, `LOG_LEVEL`, `CORS_ORIGINS` | `0.0.0.0`, `8000`, `development`, `INFO`, `http://localhost:3000` | Web server |
| `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`, `LANGCHAIN_TRACING_V2` | — | Tuỳ chọn: trace QA Agent lên LangSmith |

`scripts\tasks.ps1 serve -Workspace <thư mục> -Dataroot <nuScenes>` đặt `WORKSPACE_DIR` / `NUSCENES_DATAROOT` cho một
lần chạy, không cần sửa `.env`.

## API

Mọi API duyệt (2D và 3D) dùng được cho workspace chung (`/api/v1/...`) và cho từng dự án với tiền tố
`/p/{project_id}/api/v1/...`. Tài liệu tự sinh: `http://localhost:8000/docs`.

**Duyệt 2D**

| Method | Path | Mô tả |
|---|---|---|
| GET | `/api/v1/frames?sort=risk&status=` | Hàng đợi frame + số object theo mức risk (không đếm box đã xoá) |
| GET | `/api/v1/frames/{id}` | Frame + object + kết quả QA + box gợi ý |
| GET | `/api/v1/frames/{id}/image?offset=` | Ảnh keyframe (0) hoặc sweep (±1, ±2), đã làm mờ mặt / biển số |
| GET | `/api/v1/frames/{id}/lidar`, `/gt` | Điểm LiDAR đã chiếu, GT 2D |
| GET | `/api/v1/frames/{id}/bev`, `/bev/meta` | Ảnh camera chiếu xuống mặt đường (PNG) và homography / ngoại tham số |
| POST | `/api/v1/frames/{id}/actions` | `KEEP` / `DELETE` / `CHANGE_CLASS` / `EDIT_BOX` / `ADD_BOX` / `ACCEPT_SUGGESTION` / `DISMISS_SUGGESTION` |
| POST | `/api/v1/frames/{id}/sweeps/{offset}/actions` | Sửa box ở sweep t±n (`KEEP` / `DELETE` / `CHANGE_CLASS` / `EDIT_BOX` / `ADD_BOX` / `RESTORE`), rồi tính lại QA keyframe |
| POST | `/api/v1/frames/{id}/approve-low-risk` | Duyệt theo lô nhóm low |
| POST | `/api/v1/frames/{id}/approve`, `/reopen`, `/reject` | Approve frame (409 nếu còn object chờ hoặc lỗi QC) / mở lại / trả lại (bắt buộc `reason`) |
| POST | `/api/v1/frames/{id}/undo`, `/redo`; GET `/history` | Hoàn tác / làm lại (Ctrl+Z / Ctrl+Y), 50 bước mỗi frame |
| POST / DELETE | `/api/v1/frames/{id}/lock`; GET `/api/v1/presence` | Khoá frame đang mở (409 `FRAME_LOCKED` cho người khác), ai đang mở frame nào |
| POST | `/api/v1/classes` | Thêm lớp nhãn riêng cho dự án (cũng là prompt cho YOLOE khi Áp dụng lại) |
| GET | `/api/v1/corrections?frame_id=` | Correction log |

**Video, lan truyền, chọn vật**

| Method | Path | Mô tả |
|---|---|---|
| GET | `/api/v1/videos`, `/videos/{id}` | Danh sách video (scene nuScenes + mp4 đã tải lên) và timeline của một video |
| GET | `/api/v1/videos/{id}/playback`, `/videos/{id}/image` | Danh sách ảnh để phát và ảnh từng frame (đã làm mờ) |
| POST | `/api/v1/videos/upload` | Tải lên mp4 (multipart `file`); cắt frame ngay, auto-label chạy nền |
| POST | `/api/v1/frames/{id}/propagate` | Lan truyền từ frame đã approve sang các keyframe sau còn "auto" |
| GET / POST | `/api/v1/propagation/engines`, `/frames/{id}/propagate-async`, `/propagation/job` | Cách lan truyền có sẵn; chạy lan truyền nền (DAM4SAM) và hỏi tiến độ |
| GET / POST | `/api/v1/segment/info`, `/frames/{id}/segment/preload`, `/frames/{id}/segment` | Chọn vật: engine đang dùng, mã hoá trước ảnh, bấm điểm / khung → mask + box |

**QC, cài đặt, báo cáo, xuất (workspace)**

| Method | Path | Mô tả |
|---|---|---|
| GET | `/api/v1/frames/{id}/qc`; POST `/frames/{id}/qc/ack` | QC nhãn cuối của frame; xác nhận "đã kiểm, giữ nguyên" một cảnh báo (`key`, `fingerprint`, `note`) |
| GET | `/api/v1/qc/report` | Checklist READY + lỗi còn mở, track đổi lớp, lệch log, audit |
| POST | `/api/v1/qc/quick-check` | Kiểm nhanh file nhãn (multipart `file`), không ghi gì |
| GET / POST | `/api/v1/qc/audit`, `/qc/audit/sample`, `/qc/audit/{id}` | Mẫu audit, lấy mẫu mới (`kind`, `size`, `seed`), ghi kết quả (`ok` / `error`) |
| GET / PUT / DELETE | `/api/v1/settings` | Cài đặt chỉnh trên UI (theo người khi đăng nhập, theo dự án khi không); trả `scope` |
| POST / GET | `/api/v1/relabel`, `/api/v1/eval-temporal` | Chạy nền: áp dụng lại cài đặt cho frame chưa mở; so sánh trước / sau (GET trả tiến độ và kết quả gần nhất) |
| GET | `/api/v1/metrics`, `/metrics/tracking`, `/timing` | M1, M4, flag precision/recall theo nhóm và theo issue, năng suất; HOTA / IDF1; thời gian từng bước |
| GET | `/api/v1/report.csv?kind=frames\|summary` | Báo cáo CSV: từng frame / số liệu tổng hợp (gồm năng suất) |
| POST | `/api/v1/export?require_ready=` | Xuất workspace: COCO + JSONL + log + `qa_report.md` + `manifest.json`, chỉ frame đã approve và sạch QC |
| GET | `/api/v1/exports`, `/exports/{export_id}/{filename}` | Danh sách và tải bản xuất |
| GET | `/api/v1/status`, `/config` | Trạng thái (số frame, QA Agent, làm mờ sẵn sàng chưa); lớp + màu, ngưỡng mức rủi ro |

**3D**

| Method | Path | Mô tả |
|---|---|---|
| GET | `/api/v1/3d/models`, `/3d/frames?model=` | Mô hình 3D có frame; hàng đợi frame 3D |
| GET / POST | `/api/v1/3d/models/build`, `/3d/models/{model}/build` | Thêm mô hình 3D vào dự án (chạy nền) và hỏi tiến độ |
| GET | `/api/v1/3d/frames/{m}/{f}` (+ `/points`, `/gt`, `/image/{camera}`, `/bev?range=40&res=0.1`) | Frame 3D, point cloud float32 xyzi, GT, ảnh camera, ảnh BEV ghép 6 camera |
| POST | `/api/v1/3d/frames/{m}/{f}/actions`, `/approve-low-risk`, `/approve`, `/reopen`, `/reject`, `/undo`, `/redo`, `/propagate` | Duyệt box 3D: `KEEP` / `DELETE` / `CHANGE_CLASS` / `EDIT_BOX` / `ADD_BOX`; lan truyền lại |
| GET | `/api/v1/3d/metrics?model=`, `/3d/corrections`, `/3d/compare`, `/3d/report.csv?model=` | Số liệu duyệt 3D, log, bảng so sánh mô hình, CSV |
| POST | `/api/v1/3d/export?model=`, `/3d/export-kitti?model=`; GET `/3d/exports/{name}` | Xuất box 3D đã duyệt (nuScenes detection / KITTI object) |

**Dự án, tài khoản, worker**

| Method | Path | Mô tả |
|---|---|---|
| GET / POST | `/api/v1/projects` | Danh sách dự án; tạo dự án (multipart file hoặc `upload_ids` của tải lên theo phần) |
| GET / PATCH / DELETE | `/api/v1/projects/{id}` | Chi tiết, đổi tên / tuỳ chọn, xoá vào thùng rác (owner / admin, `?confirm=<tên>` khi bắt đăng nhập) |
| GET / POST / DELETE | `/api/v1/projects/trash`, `/projects/trash/{id}/restore`, `/projects/trash/{id}` | Thùng rác: xem, khôi phục, xoá hẳn |
| POST | `/api/v1/projects/{id}/run` | Chạy lại các bước còn thiếu / lỗi |
| POST | `/api/v1/projects/{id}/export?format=coco\|nuscenes\|kitti\|waymo` | Xuất; GET `/projects/{id}/exports`, `/exports/{file}` để tải về |
| GET | `/api/v1/projects/env`, `/projects/{id}/log/{step}` | Môi trường xử lý (GPU, 3D có cài chưa); log từng bước |
| POST / PUT | `/api/v1/uploads`, `/uploads/{uid}/{index}` | Tải file lớn theo phần |
| POST | `/api/v1/auth/register`, `/auth/login`, `/auth/logout`; GET `/auth/me`, `/auth/users`, `/auth/invites` | Tài khoản, phiên cookie, lời mời đang chờ của tôi |
| GET / POST | `/api/v1/projects/{id}/invites`, `/invites/{token}`, `/invites/{token}/accept` | Tạo link mời, xem, nhận lời mời |
| GET / POST / DELETE | `/api/v1/projects/{id}/members`, `/assignments`, `/split` | Thành viên + vai trò, giao frame, chia đều |
| GET | `/api/v1/audit` | Nhật ký bảo mật (admin xem hết, owner xem dự án của mình) |
| POST / GET | `/api/v1/worker/claim`, `/worker/projects/{id}/bundle`, `/manifest`, `/heartbeat`, `/result`, `/fail` | Chế độ remote: worker nhận việc, tải bản sao dự án, gửi tiến độ và kết quả (Bearer `WORKER_TOKEN`) |

### Ví dụ gọi API

Server chạy ở `http://localhost:8000` (workspace `data/eval_temporal/ws_dev`). Output dưới đây chép từ lần chạy thật,
rút gọn; xem thêm [docs/eval-evidence.md](docs/eval-evidence.md).

```bash
# 1. Hàng đợi frame, khó nhất trước
curl "http://localhost:8000/api/v1/frames?sort=risk"
# [{"frame_id": "scene-0101_023", "frame_risk": 0.834, "counts": {"low": 18, "medium": 4, "high": 1}, "pending": 23, ...}, ...]

# 2. Chi tiết một frame: box, mức rủi ro, lý do
curl "http://localhost:8000/api/v1/frames/scene-0101_023"
# {"objects": [{"object_id": "23", "label": "traffic_cone", "score": 0.3469, "qa": {"risk": 0.834, "level": "high",
#   "issues": [{"code": "NO_LIDAR_SUPPORT", "message": "Chỉ 1 điểm LiDAR trong box cao 85px (cần ≥ 3)"}, ...]}}, ...]}

# 3. Sửa nhãn: xoá / đổi lớp / thêm box
curl -X POST "http://localhost:8000/api/v1/frames/scene-0101_023/actions" -H "Content-Type: application/json" \
     -d '{"action": "CHANGE_CLASS", "object_id": "18", "label": "barrier"}'
curl -X POST "http://localhost:8000/api/v1/frames/scene-0101_023/actions" -H "Content-Type: application/json" \
     -d '{"action": "ADD_BOX", "label": "traffic_cone", "bbox": [1500, 640, 1560, 760]}'

# 4. Duyệt theo lô nhóm low, rồi approve (409 PENDING_OBJECTS nếu còn box chưa xem)
curl -X POST "http://localhost:8000/api/v1/frames/scene-0101_023/approve-low-risk" -H "Content-Type: application/json" -d "{}"
curl -X POST "http://localhost:8000/api/v1/frames/scene-0101_023/approve" -H "Content-Type: application/json" -d "{}"

# 5. Số liệu duyệt và xuất dataset
curl "http://localhost:8000/api/v1/metrics"
# {"frames": {"total": 119, "approved": 1}, "m4_correction_rate": 0.087, "flag_recall": 1.0, ...}
curl -X POST "http://localhost:8000/api/v1/export" -H "Content-Type: application/json" -d "{}"
# {"export_id": "20261001-052938", "n_frames": 1, "n_objects": 23, "files": ["coco.json", "labels.jsonl", "corrections.jsonl", "manifest.json"]}
```

Trên PowerShell, dùng `curl.exe` thay cho `curl` (hoặc `Invoke-RestMethod`).

## Duyệt, báo cáo, quyền riêng tư

| Yêu cầu (PRD) | Làm thế nào |
|---|---|
| FR-03 làm mờ mặt / biển số | Mọi ảnh gửi tới trình duyệt và ảnh trong file xuất đều qua `src/services/privacy.py`: biển số bằng detector chuyên dụng (open-image-models, chạy cả ảnh + 4 ô), mặt bằng YOLOE "human face" / "head" chạy ở hai cỡ ảnh (640 và 1280) + vùng đầu của người đủ lớn. Ảnh BEV (2D và 3D) cũng ghép từ ảnh đã làm mờ. Không làm mờ được (thiếu thư viện, model lỗi) thì API trả 503 `PRIVACY_UNAVAILABLE` thay vì gửi ảnh gốc, và giao diện hiện dải cảnh báo (`privacy.fail_closed: true`, mặc định). Cache ở `workspace/anon/`, khoá theo nội dung ảnh + cấu hình nên đổi cấu hình thì tự làm mờ lại; ảnh gốc giữ nguyên cho model. Tắt: `privacy.enabled: false` |
| FR-04 mask sơ bộ | Mask của YOLOE-seg lưu thành đa giác trong mỗi object, xuất vào `segmentation` của COCO (bỏ khi người sửa box) |
| FR-06 ngưỡng confidence | ⚙ Cài đặt → Nâng cao: ngưỡng giữ box và ngưỡng box gợi ý, rồi **Áp dụng lại** (dùng cache detection, không chạy lại mô hình) |
| FR-09 undo / redo | Nút ↶ ↷, Ctrl+Z / Ctrl+Y; mỗi frame giữ 50 bước (`workspace/history/`), log ghi `UNDO` / `REDO` |
| FR-15 reject kèm lý do | Nút **Trả lại** (phím `R`), lý do bắt buộc; frame lên đầu hàng đợi, không được xuất cho tới khi duyệt lại |
| FR-16 lịch sử | `corrections.jsonl` (từng object) + `events.jsonl` (approve / reject / reopen / undo / redo của từng frame) + `data/audit.jsonl` (nhật ký bảo mật) |
| FR-17 xuất KITTI | Trang **Xuất dữ liệu** (cùng nuScenes, COCO, Waymo v2); đọc lại được bằng `KittiDB` của nuscenes-devkit |
| FR-19 báo cáo CSV | Tab Metrics (`?dev=1`): **CSV từng frame**, **CSV tổng hợp** (Excel mở đúng tiếng Việt); `GET /report.csv` |
| Lan truyền 3D | Duyệt một keyframe 3D (nút **↦ Lan truyền** để chạy lại): box đã duyệt sang các keyframe sau còn chưa mở, bù chuyển động xe + dịch theo vận tốc, lớp / kích thước theo người, box người đã xoá tự xoá. Held-out: 94% box lan truyền đúng vật ([eval/results/propagation3d.md](eval/results/propagation3d.md)). `POST /3d/frames/{m}/{f}/propagate` |
| Thời gian từng bước | Mỗi frame ghi giây của từng bước (detect, chiếu LiDAR, flow, QA; 3D: detect 6 camera, point cloud, kiểm chứng), thêm nạp model và làm mờ ảnh lần đầu: tab **Metrics** (`?dev=1`, `GET /timing`). Đo từ đầu không dùng cache: `python -m src.cli profile --limit 10` hoặc `scripts\tasks.ps1 profile` |
| Cài đặt trên UI | ⚙ **Cài đặt** (cũng mở từ thẻ dự án): mô hình 2D, lan truyền, ngưỡng, kiểm tra temporal, VLM — lưu theo dự án (`settings.json`) và theo người (`settings_users.json`), không phải sửa `configs/autolabel.yaml`. **Áp dụng lại** và **Chạy đánh giá** chạy nền |
| FR-27 năng suất | Tab Metrics (`?dev=1`): frame/giờ theo người và theo phiên (cách nhau > 30 phút là phiên mới); auto-label frame/giờ theo phiên chạy. Đồng hồ duyệt ẩn trên giao diện nhưng vẫn đo |

Các việc chạy trên terminal gom trong `scripts\tasks.ps1` (PowerShell): `check`, `install`, `serve`, `test`, `demozip`,
`eval3d`, `label3d`, `eval2d`, `evaltemporal`, `rescore`, `profile`, `evalprop3d`, `trackeval`, `dam4sam`, `trackall`,
`improve`, `push`, `all`. Ví dụ: `powershell -ExecutionPolicy Bypass -File scripts\tasks.ps1 check`. Trên Linux / macOS:
`make run`, `make test`, `make lint`.

## Cấu trúc

```
configs/autolabel.yaml        taxonomy, prompt, ngưỡng QA, trọng số risk, lan truyền, QC, làm mờ
src/
  main.py                     FastAPI: gắn router, phục vụ UI ở /ui/, / chuyển tới trang Dự án
  config.py                   biến môi trường (.env)
  cli.py                      python -m src.cli run | evaluate | detect-sweeps | propagate | eval-propagation |
                              trackeval | profile | label3d | evaluate3d | qc-report | quick-check
  demo.py                     python -m src.demo: demo không cần GPU / nuScenes
  worker.py                   python -m src.worker: worker GPU cho chế độ remote
  agents/                     QA Agent (LangGraph): state, graph, nodes/{confidence,lidar,temporal,issues,risk}
  models/                     schema Pydantic, đọc config
  api/
    routes.py                 REST duyệt 2D, video, lan truyền, QC, cài đặt, xuất workspace
    routes3d.py               REST phần 3D
    projects_routes.py        dự án: tạo, tiến độ, chạy lại, thùng rác, xuất, tải về
    auth_routes.py            tài khoản, lời mời, thành viên, chia việc, nhật ký
    auth_middleware.py        đăng nhập, quyền theo dự án, khoá khi worker đang chạy
    worker_routes.py          API cho worker + tải lên theo phần
  services/
    nuscenes_data.py          loader nuScenes, chiếu LiDAR -> ảnh, GT 2D
    detectors/                YOLOE (v0–v4), SAM 3.1, YOLOE-26, YOLO26, YOLO-World, Grounding DINO, Florence-2, fusion, cache; demo.py
    pipeline.py               bước 1 -> 3 (label_keyframe dùng chung cho nuScenes và video), box gợi ý
    lidar2d.py                gộp box 3D chiếu xuống ảnh vào nhãn 2D
    video.py                  chế độ Video: cắt mp4, auto-label nền, danh sách / timeline
    propagation.py flow.py    lan truyền 2D: tracker 12Hz, optical flow, c_prop
    sequence.py dam4sam.py botsort.py   lan truyền cả scene, hai cách lan truyền
    propagation3d.py          lan truyền 3D
    review.py history.py sweep_review.py   thao tác duyệt, hoàn tác, sửa ở sweep, M4, metrics
    segment.py                Chọn vật: SAM 2.1 ONNX / PyTorch / GrabCut
    qc/                       QC: checks (nhãn cuối), quick_check, audit (Wilson), report (checklist READY)
    verify3d.py label3d.py review3d.py eval3d.py   phần 3D: kiểm chứng bằng camera, tạo frame, duyệt, đánh giá
    bev.py                    ảnh BEV bằng homography mặt đường
    projects.py jobs.py       dự án của end-user: hàng đợi nền, các bước ingest -> 2D -> 3D -> gộp -> kiểm chứng, thùng rác
    ingest/                   nhận dữ liệu: giải nén an toàn, nhận dạng loại, KITTI / LiDAR+camera -> nuScenes
    calib_refine.py           kiểm tra / tinh chỉnh ngoại vi LiDAR–camera khi nhập
    exporter.py               xuất workspace (COCO + JSONL + manifest)
    export_coco_client.py export_nusc.py export_kitti.py export_waymo.py   xuất của dự án
    users.py audit.py         tài khoản, lời mời, chia việc, khoá frame; nhật ký bảo mật
    remote.py chunked.py      chế độ remote: hàng đợi worker, gộp kết quả, tải lên theo phần
    privacy.py                làm mờ mặt / biển số
    ui_settings.py relabel.py temporal_eval.py   cài đặt trên UI, áp dụng lại, đánh giá trước / sau
    trackeval.py productivity.py timing.py   HOTA / IDF1, năng suất, thời gian từng bước
    store.py fsutil.py evaluation.py   lưu JSON / JSONL (ghi nguyên tử), đánh giá 2D
  web/                        UI HTML/JS thuần: projects, frames, index (duyệt 2D / video), app3d.js (3D, three.js),
                              export, login, audit, guideline.md
tools3d/                      run3d.py + setup.ps1: suy luận và so sánh mô hình 3D trên GPU (môi trường MMDetection3D riêng)
  refine3d.py                 tinh chỉnh theo track (kích thước, vận tốc, hướng, nội suy) + gộp nhiều mô hình
tools2d/                      fine-tune YOLOE-26L (nuImages, đa miền), active learning, DAM4SAM, chấm dev / held-out
scripts/                      download_weights.py, download_sam_onnx.py, pack_nuscenes_subset.py, bench_detectors.py,
                              simulate_review.py, tasks.ps1, hook ghi log AI
eval/                         report/REPORT.md, results/, notebook so sánh detector / 3D / precision / review
tests/                        pytest, dữ liệu tổng hợp (không cần GPU / dataset)
docs/                         sơ đồ kiến trúc, workflow, kịch bản demo, triển khai Railway, hướng dẫn gán nhãn
```

## Giới hạn

- Số liệu đo trên nuScenes (val trainval); dữ liệu ngoài nuScenes (KITTI, dashcam, LiDAR khác) mới thử một phần
  (KITTI val, BDD100K cho detector 2D).
- GT 2D là hộp bao của box 3D chiếu xuống, rộng hơn box sát vật thể → AP@0.7 thấp là bình thường.
- Detector 2D mặc định (v2) là tập lớp đóng (10 lớp nuScenes). Lớp thêm trên trang Frame ("+ Thêm nhãn") được tìm bằng
  YOLOE gốc open-vocab chạy kèm chỉ cho các lớp đó (`detection.yoloe.extra_open_vocab`), chậm thêm ~1 lượt detector; độ
  chính xác của lớp thêm là độ chính xác zero-shot, kém lớp đã fine-tune.
- Chưa có: sửa mask bằng brush, hiệu chỉnh độ tin (isotonic calibration) cho risk, nối `fill3d.py` (đề xuất box 3D cho
  vật camera thấy mà mô hình 3D sót) vào pipeline.
- Làm mờ dùng detector mở (không phải EgoBlur): biển số xa / nghiêng và mặt nghiêng có thể sót, chưa đo tỉ lệ sót; người
  cao dưới 40 px không được làm mờ đầu. Lần đầu mở một ảnh chậm thêm vì phải detect (sau đó lấy từ cache); ảnh BEV 3D
  lần đầu phải làm mờ 6 camera của frame và các keyframe lân cận. Cần `requirements-ml.txt` (open-image-models,
  ultralytics): thiếu thì máy chủ không gửi ảnh.
- Florence-2 không trả confidence nên box của nó nhận score cố định trong config.
- 3D chỉ dùng trọng số có sẵn (chưa fine-tune); cần GPU. BEVFusion cần đủ 6 camera kiểu nuScenes (1600×900, có hiệu
  chuẩn); dữ liệu khác tự dùng TransFusion-L (chỉ LiDAR). Mô hình 3D học trên LiDAR 32 tia của nuScenes: với LiDAR khác
  (KITTI 64 tia, cường độ khác thang) độ chính xác giảm.
- Lan truyền 2D chạy trên một camera (CAM_FRONT hoặc video tải lên).
- Vật bị che hoàn toàn quá `max_coast_images` ảnh thì track dừng; khi hiện lại nó là object mới cần duyệt. Chạy lại `run --overwrite`
  trên frame "auto" sẽ xoá nhãn lan truyền của frame đó (dựng lại từ cache detection).
- Gửi mail mời chỉ chạy khi đặt `SMTP_*` (chưa thử với máy chủ mail thật).

Template gốc AI20K (hướng dẫn hook ghi log AI, Technical Guidebook) xem `docs/guide/`.

## License

MIT
