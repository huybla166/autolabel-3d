# Kiến trúc — AutoLabel 3D

Tài liệu này giải thích hệ thống làm gì, gồm những phần nào và dữ liệu đi qua chúng ra sao. Đọc mục 1–3 là đủ hiểu
toàn cảnh; các mục sau dành cho người cần sửa một phần cụ thể. Mọi ngưỡng nhắc tới ở đây nằm trong
[configs/autolabel.yaml](configs/autolabel.yaml), không viết cứng trong code.

## 1. Hệ thống làm gì

Gán nhãn tay từng box trên ảnh và point cloud LiDAR rất chậm. AutoLabel làm theo ba bước:

1. **Máy gán nhãn trước.** Mô hình phát hiện vật vẽ box 2D trên ảnh và box 3D trên LiDAR.
2. **Máy tự kiểm tra nhãn của chính nó.** Mỗi box được đối chiếu với các nguồn độc lập (độ tự tin của mô hình, điểm
   LiDAR, các ảnh liền trước / liền sau) và được chấm **mức rủi ro** thấp / vừa / cao.
3. **Người duyệt theo ngoại lệ.** Người vẫn duyệt 100% nhãn, nhưng box rủi ro thấp được duyệt cả loạt bằng một nút;
   thời gian dồn vào số ít box rủi ro cao. Mọi thao tác được ghi lại; chỉ frame người đã duyệt mới được xuất ra.

Trên video, người chỉ cần duyệt kỹ một keyframe; nhãn đã duyệt được **lan truyền** sang các frame sau.

### Từ ngữ dùng trong tài liệu

| Từ | Nghĩa |
|---|---|
| Keyframe | Frame được gán nhãn. nuScenes: 2 frame / giây có LiDAR. Video tải lên: 1 trong mỗi 5 frame (2 fps) |
| Sweep | Các ảnh nằm giữa hai keyframe (camera nuScenes chụp 12 ảnh / giây). Dùng để kiểm tra và lan truyền, không xuất |
| Pre-label | Nhãn máy tạo ra, chưa ai duyệt |
| Issue | Một dấu hiệu box có thể sai, ví dụ `NO_LIDAR_SUPPORT` (không có điểm LiDAR trong box) |
| Risk | Điểm 0–1 gộp từ các issue; quyết định box nằm ở nhóm thấp / vừa / cao |
| Approve | Người chốt cả frame. Frame đã approve không bao giờ bị máy ghi đè |
| Dự án | Một lần người dùng tải dữ liệu lên trang web; mỗi dự án có thư mục riêng |
| Worker | Chương trình chạy trên máy có GPU, nhận việc nặng từ máy chủ web |

## 2. Bức tranh tổng thể

```mermaid
graph LR
    IN[Dữ liệu vào<br/>video · ảnh · nuScenes · KITTI · LiDAR + camera] --> CV[Đổi về một định dạng<br/>nuScenes]
    CV --> D2[Phát hiện vật 2D<br/>YOLOE]
    CV --> D3[Phát hiện vật 3D<br/>BEVFusion / TransFusion-L]
    D3 -->|box 3D chiếu xuống ảnh| D2
    D2 --> QA[QA Agent<br/>chấm rủi ro từng box]
    D3 --> V3[Kiểm chứng 3D<br/>bằng 6 camera]
    QA --> UI[Giao diện duyệt<br/>Ảnh · Video · 3D]
    V3 --> UI
    UI -->|approve| PR[Lan truyền nhãn<br/>sang frame sau]
    PR --> UI
    UI --> QC[QC<br/>kiểm nhãn cuối, audit]
    QC --> EX[Xuất<br/>COCO · nuScenes · KITTI · Waymo v2]
```

Sơ đồ chi tiết hơn và số đo của từng khối: [docs/architecture_diagram.md](docs/architecture_diagram.md).

### Các phần chính và chỗ của chúng trong code

| Phần | Làm gì | Code |
|---|---|---|
| Nhận dữ liệu | Giải nén, nhận dạng loại dữ liệu, đổi về bảng nuScenes | `src/services/ingest/`, `video.py` |
| Phát hiện 2D | Chạy detector trên keyframe + sweep, gộp kết quả, lưu cache | `src/services/detectors/`, `pipeline.py` |
| Gộp LiDAR vào 2D | Chiếu box 3D xuống ảnh, gộp với box của detector ảnh | `lidar2d.py` |
| QA Agent | Chấm issue và risk cho từng box 2D | `src/agents/` (LangGraph) |
| Phần 3D | Dự đoán box 3D, kiểm chứng bằng camera, duyệt 3D | `tools3d/run3d.py`, `label3d.py`, `verify3d.py`, `review3d.py` |
| Lan truyền | Mang nhãn đã duyệt sang frame sau (2D và 3D) | `propagation.py`, `sequence.py`, `propagation3d.py` |
| Duyệt | Thao tác của người, hoàn tác, trả lại, số liệu | `review.py`, `history.py`, `sweep_review.py` |
| QC | Kiểm nhãn cuối, audit ngẫu nhiên, checklist trước khi xuất | `src/services/qc/` |
| Xuất | COCO (2D), nuScenes, KITTI và Waymo v2 (3D) | `exporter.py`, `export_coco_client.py`, `export_nusc.py`, `export_kitti.py`, `export_waymo.py` |
| Riêng tư | Làm mờ mặt người và biển số trước khi ảnh rời máy chủ | `privacy.py` |
| Dự án + nhiều người | Hàng đợi dự án, tài khoản, vai trò, chia việc, khoá frame | `projects.py`, `users.py`, `src/api/auth_*.py` |
| Chạy từ xa | Máy chủ web không GPU giao việc cho worker GPU | `remote.py`, `src/worker.py`, `src/api/worker_routes.py` |
| API + giao diện | FastAPI phục vụ API và trang HTML/JS thuần (không cần build) | `src/api/`, `src/web/` |

## 3. Một dự án đi qua hệ thống

Ví dụ: người dùng tải lên một file zip "LiDAR + camera" trên trang Dự án.

1. **Tải lên.** File lớn được gửi theo từng phần (`chunked.py`, vì Railway chặn request quá ~100 MB). File gốc giữ ở
   `data/projects/<id>/upload/`.
2. **Đổi định dạng (ingest).** Giải nén an toàn, nhận dạng loại dữ liệu. Dữ liệu có LiDAR (KITTI, LiDAR + camera)
   được đổi sang bảng nuScenes; video và bộ ảnh được cắt thành frame. Từ đây mọi bước chỉ cần hiểu một định dạng.
3. **Gán nhãn 2D + QA** (`label2d`). Detector chạy trên keyframe và các sweep quanh nó; QA Agent chấm risk từng box.
4. **Dự đoán 3D** (`predict3d`, chỉ khi có LiDAR). `tools3d/run3d.py` chạy trong môi trường Python riêng
   (MMDetection3D): BEVFusion nếu đủ 6 camera, không thì TransFusion-L, rồi tinh chỉnh theo track.
5. **Gộp box 3D vào nhãn 2D** (`fuse2d`). Box 3D được chiếu xuống ảnh và gộp với box của detector, rồi QA Agent chấm
   lại. Chỉ đụng frame chưa ai mở; detection đã có trong cache nên không chạy lại detector.
6. **Kiểm chứng 3D** (`verify3d`). Mỗi box 3D được chiếu lên 6 camera và đối chiếu với detector 2D cùng điểm LiDAR.
7. **Làm mờ ảnh.** Mặt người và biển số được làm mờ trước khi bất kỳ ảnh nào hiện lên trình duyệt.
8. **Duyệt.** Người mở dự án, duyệt theo thứ tự rủi ro, approve từng frame. Nhãn đã duyệt lan truyền sang frame sau.
9. **Xuất.** QC kiểm lần cuối; chỉ frame đã approve (2D: và sạch lỗi QC) được đóng gói.

Các bước chạy lần lượt trên một luồng nền (một GPU; detector không an toàn khi chạy song song). Bước nào cũng chạy
tiếp được: chạy lại dự án chỉ làm phần còn thiếu. Tiến độ ghi trong `project.json`, giao diện hỏi lại mỗi 2 giây.

## 4. Chạy ở đâu: một máy hay máy chủ + worker

| | Chế độ `local` | Chế độ `remote` |
|---|---|---|
| Ai chạy mô hình | Chính máy chủ web | Worker trên máy có GPU (`python -m src.worker --server …`) |
| Dùng khi | Chạy thử, demo trên một máy | Web công khai trên Railway (không có GPU) |
| Bật bằng | Mặc định | `PROCESSING_MODE=remote` trên máy chủ, `WORKER_TOKEN` ở cả hai bên |

Ở chế độ `remote`:

1. Máy chủ chỉ xếp việc vào hàng đợi (`queued`). Việc gồm: xử lý dự án mới, "Áp dụng lại" cài đặt, lan truyền bằng
   DAM4SAM, thêm mô hình 3D, đánh giá trước / sau, làm mờ lại ảnh.
2. Worker hỏi máy chủ để nhận việc, tải bản sao thư mục dự án (chỉ phần thay đổi), chạy đúng code như chế độ local,
   làm mờ ảnh, rồi gửi kết quả lên theo từng phần 64 MB. Worker chỉ kết nối ra ngoài: không cần mở cổng.
3. Trong lúc chạy, worker gửi nhịp tim mỗi 5 giây kèm tiến độ. Im lặng quá `worker_lease_s` (600 s) thì việc được giao
   lại; kết quả của lần giao cũ bị từ chối.
4. Khi gộp kết quả, file người dùng sửa trên máy chủ trong lúc chờ được giữ bản của máy chủ. Cài đặt (`settings.json`,
   `settings_users.json`) và chia việc / khoá (`collab.json`) luôn giữ bản của máy chủ.
5. Việc dài gửi nhãn theo từng đợt để người dùng duyệt dần, không phải chờ xong cả dự án.

Hướng dẫn triển khai: [docs/deploy-railway.md](docs/deploy-railway.md).

## 5. Gán nhãn 2D

### Detector

- **Mặc định:** YOLOE-26-L bản "v2 đa miền" (`weights/yoloe-26l-multidomain-1280.pt`). Cách train, theo thứ tự:
  fine-tune toàn mạng trên 65.597 frame nuImages (10 lớp nuScenes) → train thêm 8 epoch trên 8.000 frame "khó" (chọn
  bằng mô phỏng active learning nhắm lớp yếu; vì mô hình đã học cả tập nên đây là lặp mẫu, không phải active learning)
  cộng nhãn giả tự sinh trên KITTI train và dashcam đêm Việt Nam (self-training, điểm ≥ 0.5) với tăng cường mạnh.
  Số đo: nuImages val mAP50 0.786, KITTI val 0.725, BDD100K (chưa train) 0.475, nuScenes held-out 0.596
  (`eval/report/REPORT.md`, mục 3–3c). Đổi mô hình ở ô "Mô hình" trên thanh công cụ.
- **Tập lớp:** v2 là mô hình tập lớp đóng, chỉ 10 lớp nuScenes. Khi dự án có lớp người dùng thêm ("+ Thêm nhãn"),
  detector tự chạy kèm YOLOE gốc (open-vocab, prompt chữ) chỉ cho các lớp đó và nối kết quả (`yoloe.extra_open_vocab`,
  `yoloe.py`); lớp thêm vì thế có độ chính xác zero-shot. Tắt được trong config để chỉ dùng tập 10 lớp.
- **Tuỳ chọn khác:** YOLOE gốc (open-vocab), YOLO26, YOLO-World, Grounding DINO, Florence-2. Chạy nhiều detector thì
  kết quả được gộp kiểu Weighted Boxes Fusion (`detectors/fusion.py`). Detector không có một lớp thì không bị tính là
  phiếu chống cho lớp đó. So cùng điều kiện zero-shot trên nuImages val (report mục 3f, 15/10): YOLO-World v2 x 0.495,
  YOLOE-26 l gốc 0.425, OWLv2 0.427, Grounding DINO 0.40, Florence-2 không dùng được; mọi nền zero-shot ~0 ở trailer /
  construction vehicle / barrier nên fine-tune là bắt buộc cho taxonomy nuScenes (v2 0.788). Grounding DINO lấy lớp
  thẳng từ logit theo token của từng prompt (không qua ghép cụm từ của transformers, vốn đổi giữa các bản); Florence-2
  nạp bằng lớp có sẵn của transformers ≥ 4.57 (checkpoint `florence-community/*`), bản cũ dùng `trust_remote_code`.
- **Ba ngưỡng điểm:**

  | Ngưỡng | Giá trị | Tác dụng |
  |---|---|---|
  | `score_threshold` | 0.10 | Box thấp hơn bị bỏ ngay. Thấp để tracker và gợi ý còn dữ liệu |
  | `suggest_min_score` | 0.15 | Box từ 0.15 tới dưới 0.30 hiện thành **gợi ý** nét chấm (tối đa 20 / ảnh); người bấm "Nhận" hoặc "Bỏ gợi ý" |
  | `min_score` | 0.30 | Box từ ngưỡng này trở lên thành nhãn |

- Kết quả thô của detector được cache theo ảnh (`workspace/cache/detections/`), nên đổi ngưỡng rồi "Áp dụng lại"
  không phải chạy lại mô hình.

### Gộp box 3D vào ảnh (dự án có LiDAR)

Mô hình LiDAR thấy vật xa, tối hoặc bị che tốt hơn detector ảnh. Box 3D được chiếu xuống ảnh rồi gộp:

- Box 2D trùng hình chiếu một box 3D cùng lớp: giữ, toạ độ lấy trung bình hai nguồn.
- Box 3D không có box 2D trùng: giữ (vật camera bỏ sót).
- Box 2D không có box 3D trùng: giữ nhưng hạ điểm (LiDAR không thấy thì ít tin hơn).

Trên tập test 957 keyframe: mAP50 0.366 → 0.618. Chi tiết: [eval/results/lidar2d.md](eval/results/lidar2d.md).

### QA Agent: máy tự kiểm tra

QA Agent là một đồ thị LangGraph chạy ba kiểm tra song song cho mỗi box rồi tính risk. Mọi bước đều tất định (không
dùng LLM), nên chạy được theo lô và viết test được.

| Kiểm tra | Issue | Gắn khi |
|---|---|---|
| Độ tự tin | `LOW_CONFIDENCE` | Điểm của mô hình thấp |
| | `CLASS_CONFLICT` | Cùng chỗ có một lớp khác điểm gần bằng lớp chính |
| LiDAR | `NO_LIDAR_SUPPORT` | Box đủ lớn mà gần như không có điểm LiDAR bên trong |
| | `SIZE_DEPTH_MISMATCH` | Chiều cao thật suy từ độ sâu LiDAR không hợp với lớp (ví dụ "người" cao 4 m) |
| Thời gian | `FLICKER` | Vật chỉ hiện ở keyframe, không thấy ở các sweep quanh nó |
| | `RECOVERED_BY_TRACK` | Vật có ở ảnh trước và sau nhưng sót ở keyframe; máy đề xuất box, người xác nhận |
| Hình học | `BOX_TOO_LARGE` | Box chiếm hơn 35% ảnh |
| | `ASPECT_RATIO_ABNORMAL` | Tỉ lệ rộng / cao lạ với lớp đó |

Cách tính risk:

```
risk = 0.60 × (1 − điểm mô hình) + 0.25 × LiDAR + 0.15 × hình học      (mỗi thành phần trong khoảng 0–1)
```

Box có bất kỳ issue nào bị nâng tối thiểu lên 0.17, để không lọt vào nhóm duyệt cả loạt.
Nhóm: **thấp** < 0.17 ≤ **vừa** < 0.40 ≤ **cao**. Trọng số và ngưỡng nằm ở mục `qa.risk` của config.

Tuỳ chọn (tắt mặc định): VLM Qwen3-VL tìm xe bị đèn pha che và đề xuất box (`vlm_qa.py`); tính lại điểm theo các sweep
bằng optical flow (`temporal_fusion.py`); mang nhãn của keyframe trước sang (`carry.py`). Bật / tắt ở tab ⚙ Cài đặt.

## 6. Giao diện duyệt

| | 🖼 Ảnh | 🎞 Video | 🧊 3D |
|---|---|---|---|
| Danh sách bên trái | Frame xếp theo rủi ro | Video / scene | Frame 3D theo mô hình |
| Khung chính | Ảnh + box, dải sweep t-2 … t+2 | Ảnh + box, timeline của video | Point cloud, ảnh nhìn từ trên (BEV), ảnh camera |
| Approve xong | Mở frame rủi ro cao nhất tiếp theo | Lan truyền rồi mở frame kế tiếp | Lan truyền 3D sang keyframe sau |

Mỗi dự án chỉ hiện tab hợp với dữ liệu của nó (`ALC.projectModes` trong `src/web/common.js`): video → Video; ảnh rời →
Ảnh; có LiDAR → 3D và 2D (ảnh camera, tab Ảnh đổi tên thành "2D"). Màn hẹp hơn 1100 px: danh sách bên trái và cột Đối tượng thành ngăn kéo.

Các công cụ trong khung duyệt:

- **Giữ / xoá / đổi lớp / sửa box / vẽ thêm**, duyệt cả loạt nhóm rủi ro thấp, approve, trả lại (reject, bắt buộc
  ghi lý do).
- **Hoàn tác / làm lại** 50 bước mỗi frame (`workspace/history/`). Frame đã approve phải mở lại trước khi hoàn tác.
- **Chọn vật bằng một cú bấm** (nút ✨): bấm điểm hoặc kéo khung thô, máy trả về mask + box. Ưu tiên SAM 2.1 ONNX, không
  có thì SAM 2.1 PyTorch, cuối cùng là GrabCut của OpenCV (`segment.py`).
- **Sửa ở sweep**: sửa box ở ảnh giữa hai keyframe để giúp lan truyền; sweep không được xuất.
- **Box gợi ý**: box detector thấy với điểm 0.15–0.30 hiện nét chấm "? lớp điểm"; bấm rồi Enter để nhận, hoặc "Bỏ gợi ý".
- **Hướng dẫn gán nhãn**: nút "Hướng dẫn" mở `src/web/guideline.md`.

Mỗi thao tác ghi một dòng vào `corrections.jsonl` (2D) hoặc `corrections3d.jsonl` (3D); approve / reject / mở lại /
hoàn tác ghi vào `events.jsonl`. Năng suất (FR-27) tính từ các file này.

### Nhiều người cùng làm

- **Tài khoản và vai trò** (`users.py`): mật khẩu băm PBKDF2, phiên bằng cookie, vào dự án qua link mời. Vai trò:
  owner (mời người, chia việc), reviewer (duyệt, trả lại), annotator (gán nhãn frame được giao).
- **Chia việc và khoá frame** (`workspace/collab.json`): mỗi frame giao cho một người. Ai mở frame thì giữ khoá (hết hạn
  sau 90 giây không gia hạn); người khác thấy "đang mở" và API trả 409 `FRAME_LOCKED` nếu họ cố ghi. Không dùng
  WebSocket: giao diện hỏi `/presence` mỗi 15 giây.
- **Cài đặt riêng từng người**: người đăng nhập đổi cài đặt thì chỉ đổi bộ của mình (`workspace/settings_users.json`),
  áp đè lên cài đặt chung của dự án (`workspace/settings.json`). "Áp dụng lại" chạy theo cài đặt của người bấm và chỉ
  cho frame chưa mở được giao cho người đó hoặc chưa giao cho ai.
- Bắt buộc đăng nhập: `AUTH_REQUIRED=1`. Chưa đăng nhập thì mọi trang chuyển sang trang đăng nhập rồi quay lại đúng chỗ.
- **Xoá dự án** chỉ owner / admin, phải gõ lại tên dự án. Dự án vào **thùng rác** (`data/projects/.trash/`), khôi phục
  được 7 ngày rồi tự xoá hẳn.
- **Nhật ký bảo mật** (`src/services/audit.py` → `data/audit.jsonl`, chỉ ghi thêm): đăng nhập / đăng ký, tạo dự án
  (tên + dung lượng file), xoá / khôi phục, chạy lại, áp dụng lại, xuất, mời / đổi vai trò / gỡ thành viên, duyệt / trả
  lại frame; kèm người, vai trò, IP. Trang "Nhật ký": admin xem hết, owner xem dự án của mình. Nhật ký nằm ngoài thư mục
  dự án nên không mất khi xoá dự án.

## 7. Phần 3D

1. **Dự đoán** (`tools3d/run3d.py`, môi trường `.venv-mm3d`, cần GPU). Dùng trọng số MMDetection3D có sẵn, không train.
   Có nhiều cấu hình chọn được trên ô "Mô hình 3D": BEVFusion, TransFusion-L, gộp 4 mô hình LiDAR (PointPillars, SSN,
   CenterPoint pillar, CenterPoint voxel)… Mọi cấu hình đều qua bước **tinh chỉnh theo track**: kích thước lấy trung vị
   theo cả track, vận tốc tính lại, sửa hướng bị lật, bù keyframe bị sót. Gán nhãn được nhìn cả tương lai nên làm được
   việc này, khác với xe tự lái chạy thời gian thực. Số đo: [eval/results/det3d_strong.md](eval/results/det3d_strong.md).
2. **Kiểm chứng** (`verify3d.py`): mỗi box 3D chiếu lên 6 camera, chọn camera nhìn rõ nhất, ghép với box của detector
   2D và kiểm số điểm LiDAR. Kết luận (khớp / bị che / có thể báo nhầm…) đổi thành mức rủi ro như phần 2D. Không dùng
   nhãn gốc.
3. **Duyệt 3D** (`review3d.py`, `src/web/app3d.js` + three.js): giữ / xoá / đổi lớp, vẽ thêm và sửa box (đặt lên mặt
   đường, co khít điểm LiDAR ngay trên trình duyệt). **＋ Box**: bấm vào vật, app lấy cụm điểm LiDAR quanh chỗ bấm (bỏ
   mặt đường), dựng box theo hướng có đáy nhỏ nhất và bù phía khuất bằng cỡ trung bình của lớp; vẫn kéo đuôi → đầu để
   vẽ tay được.
4. **Ảnh nhìn từ trên (BEV)** (`bev.py`): ghép 6 camera thành ảnh mặt đường bằng homography, mặt đường lấy từ LiDAR. Vật
   cao bị kéo nhoè; ô mà camera bị vật che không lấy màu từ camera đó. Ghép thêm ±4 keyframe để lấp chỗ trống.

## 8. Lan truyền nhãn

### Trên video 2D

Khi người approve một keyframe, nhãn của frame đó được mang sang các keyframe sau:

1. **Mỗi vật người đã giữ thành một track**, lớp khoá theo người. Box máy tạo mà người đã xoá thành track "xoá" (để tự
   xoá box đó ở frame sau). Mỗi vật nhận `track_id` giữ nguyên qua các frame.
2. **Theo vật qua từng ảnh** (12 ảnh / giây với nuScenes, 10 ảnh / giây với video). Hai cách:
   - **Nhanh** (mặc định): dời box theo optical flow (OpenCV DIS) rồi ghép với detection đã cache theo kiểu ByteTrack
     (box điểm cao ghép trước, box điểm thấp chỉ cho track còn thiếu).
   - **Chính xác**: DAM4SAM + BoT-SORT, mỗi vật một tracker dựa trên SAM 2.1, ghép thêm theo ngoại hình; chạy nền, cần
     GPU, chậm ×3.6. Trên 20 scene held-out hai cách ngang nhau (HOTA 0.645), "Chính xác" bớt thêm ~1.3 điểm việc phải
     sửa nhờ giữ được vật bị che (`eval/report/REPORT.md`, mục 5).
   - **Ngoại hình trong BoT-SORT** (`botsort.py`): mặc định là histogram màu HSV + ảnh thu nhỏ (CPU, không cần trọng
     số). Tuỳ chọn `propagation.botsort_reid: osnet` dùng mạng ReID OSNet (`reid_osnet.py`, trọng số torchreid
     `weights/osnet_x1_0_msmt17.pt`, tải bằng `tools2d/get_reid_weights.py`); thiếu trọng số thì tự lui về histogram.
     Tuỳ chọn `reid_revive` nhận lại vật đã mất dấu bằng ngoại hình. Cả hai đo trên held-out không hơn histogram màu
     (ReID người không phân biệt được xe cùng kiểu) nên tắt mặc định; số ở `eval/report/REPORT.md`, mục 5.7.

   Trên giao diện chỉ còn hai lựa chọn này; approve một frame là luôn lan truyền, nút **↦ Lan truyền** (`T`) để chạy
   lại, ví dụ sau khi đổi cách lan truyền.
3. **Ở mỗi keyframe đích còn chưa ai mở**: track khớp box của detector thì thành nhãn `propagated` (lớp của người, box
   của detector). Mỗi nhãn có độ tin `c_prop` (khớp detector, liên tục, có điểm LiDAR); thấp thì vào nhóm rủi ro cao.
4. **Dừng** ở frame đầu tiên người đã mở, hết scene, hoặc khi vật mất dấu quá 6 ảnh liền.

| Quy tắc | Vì sao |
|---|---|
| Chỉ lan truyền từ frame đã approve | Chỉ mang đi quyết định đã chốt của người |
| Không ghi vào frame người đã mở | Không bao giờ ghi đè công người đã làm |
| Luôn dựng lại từ pre-label gốc | Lan truyền nhiều lần không bị cộng dồn |
| Box chỉ có dự đoán, không có detection đỡ thì không ghi ra | Chỉ ~17% loại box này đúng; ghi ra làm người phải xoá nhiều hơn |

Đánh giá không cần người: `python -m src.cli eval-propagation` lấy nhãn gốc của keyframe đầu làm "người duyệt", lan
truyền, rồi so với nhãn gốc của các keyframe sau. Chỉ số theo dõi vật (HOTA, IDF1…): `trackeval.py`.

### Trên 3D

Như 2D, nhưng box được dời theo vận tốc của mô hình và chuyển động của xe (`propagation3d.py`), rồi ghép với dự đoán
của mô hình theo khoảng cách tâm. Vật mất quá 4 keyframe thì dừng.

## 9. QC: kiểm nhãn sau khi người sửa

QA Agent chấm nhãn của máy. QC kiểm những gì xảy ra **sau** đó, khi người đã sửa:

```
thao tác của người ──► checks.py   kiểm lại nhãn cuối sau mỗi thao tác; còn lỗi thì chưa approve được
                       audit.py    lấy mẫu ngẫu nhiên phần đã duyệt cả loạt để người xem lại
                       report.py   checklist READY / NOT_READY ──► exporter.py bỏ frame còn lỗi
                       quick_check.py  kiểm một file nhãn từ bên ngoài, không ghi gì
```

- **Lỗi (error)**: lớp không có trong danh sách, box hỏng hoặc vượt khỏi ảnh. Không bỏ qua được.
- **Cảnh báo (warning)**: box trùng nhau, hai lớp chồng lên nhau, box người vẽ mà không có điểm LiDAR… Bỏ qua được
  nếu ghi lý do. Xác nhận gắn với đúng box đó; sửa box thì phải kiểm lại.
- **Audit**: chỉ lấy mẫu từ box được duyệt cả loạt, vì đó là phần không ai xem riêng. Đạt khi cận trên khoảng tin cậy
  Wilson 95% của tỉ lệ lỗi dưới ngưỡng. Mẫu sai thì frame bị mở lại.

## 10. Bảo vệ riêng tư

- Mặt người (YOLOE với prompt "human face" và "head", chạy ở hai cỡ ảnh) và biển số (YOLOv9 chuyên cho biển số, chạy
  thêm trên 4 ô cắt để bắt biển số nhỏ) được làm mờ trước khi ảnh rời máy chủ, kể cả ảnh BEV và ảnh trong file xuất KITTI.
- Ảnh gốc không bị sửa; detector và QA Agent vẫn chạy trên ảnh gốc. Ảnh đã làm mờ được cache ở `workspace/anon/`, khoá
  theo nội dung ảnh + cấu hình, nên đổi cấu hình thì tự làm mờ lại.
- Không làm mờ được thì **không gửi ảnh** (API trả 503), trừ khi đặt `privacy.fail_closed: false`.
- Ở chế độ remote, worker làm mờ sẵn mọi ảnh rồi mới gửi lên; máy chủ web không cần mô hình.

## 11. Xuất dữ liệu

| Định dạng | Nội dung | Code |
|---|---|---|
| COCO (dự án) | `annotations.json` (COCO chuẩn) + `images/` đã làm mờ; bộ ảnh giữ tên file gốc và cỡ gốc, video là `<tên video>_<số frame>.jpg` | `export_coco_client.py` |
| COCO + JSONL (workspace chung, `POST /api/v1/export`) | Nhãn 2D, log sửa, `qa_report.md`, `manifest.json` (READY / NOT_READY, SHA256 từng file) | `exporter.py` |
| nuScenes (zip) | Nhãn 3D thành `sample_annotation` + `instance` (box cùng track là một instance), `visibility_token` theo độ bị che, `attribute_tokens` theo vận tốc; kèm các bảng nuScenes | `export_nusc.py` |
| KITTI object | Ảnh, point cloud, calib (`P0`…`P3`), nhãn 3D với tên lớp KITTI (Car, Pedestrian, Cyclist…) | `export_kitti.py` |
| Waymo Open Dataset v2 | `training/lidar_box/<scene>.parquet` theo LiDARBoxComponent; box cùng track cùng `laser_object_id`. Cần `pyarrow` | `export_waymo.py` |

Chỉ frame đã approve (và với 2D, sạch lỗi QC) mới được xuất, trừ khi chọn kèm box 3D chưa duyệt. Nhãn không đổi so
với lần xuất trước thì trả lại file cũ thay vì tạo file trùng.

## 12. Dữ liệu nằm ở đâu

Không dùng cơ sở dữ liệu: mọi thứ là file JSON / JSONL, dễ xem, dễ so sánh, dễ đóng gói.

```
data/
  users.json                    tài khoản, phiên, lời mời
  audit.jsonl                   nhật ký bảo mật (ai làm gì, lúc nào, từ IP nào)
  projects/.trash/<id>/         dự án đã xoá, khôi phục được 7 ngày (trash.json: ai xoá, lúc nào)
  projects/<id>/
    project.json                trạng thái, tiến độ từng bước, thành viên
    upload/                     file người dùng tải lên (giữ nguyên)
    dataset/                    dữ liệu đã đổi sang nuScenes (dự án có LiDAR)
    work3d/                     dự đoán 3D
    workspace/
      frames/  frames3d/        nhãn 2D / 3D của từng frame
      cache/detections/         kết quả thô của detector
      anon/                     ảnh đã làm mờ
      history/                  ngăn hoàn tác
      corrections.jsonl         log sửa 2D (corrections3d.jsonl cho 3D)
      events.jsonl              approve / reject / mở lại / hoàn tác
      settings.json             cài đặt chung của dự án
      settings_users.json       cài đặt riêng từng người
      collab.json               chia việc + khoá frame
      qc/                       audit, nhật ký QC
      exports/                  file đã xuất
  workspace-trainval-yoloe/      workspace chung mặc định của CLI và chế độ Ảnh / Video ngoài dự án (WORKSPACE_DIR)
```

## 13. Vì sao chọn như vậy

| Quyết định | Chọn | Lý do |
|---|---|---|
| Định dạng trung gian | Mọi dữ liệu có LiDAR đổi sang bảng nuScenes | Mô hình 3D, kiểm chứng, xuất đều viết cho nuScenes; thêm định dạng mới chỉ cần một bộ chuyển đổi |
| Video tải lên | Cắt thành frame + keyframe giống nuScenes | Dùng lại nguyên pipeline, QA Agent, duyệt và lan truyền |
| Đọc nuScenes | Tự viết, chỉ dùng numpy | nuscenes-devkit kéo theo nhiều thư viện, pipeline chỉ cần vài bảng |
| Detector 2D | YOLOE fine-tune, không dò prompt | Đổi prompt / lật ảnh không tăng mAP trên dev; fine-tune trên nuImages tăng mAP50 0.39 → 0.79 trên nuImages val và 0.27 → 0.60 trên nuScenes held-out |
| Ngưỡng giữ box | 0.30, kèm gợi ý từ 0.15 | Precision 0.34 → 0.51; gợi ý lấy lại ~3,5% vật sót với ~1 gợi ý / ảnh |
| QA Agent | LangGraph, tất định | Chạy theo lô và test được; không có câu hỏi mở nào cần LLM |
| Mô hình 3D | Trọng số có sẵn, môi trường Python riêng | Không cần train; thư viện cũ của MMDetection3D không trộn với môi trường chính |
| Tăng độ chính xác 3D | Tinh chỉnh theo track (nhìn cả tương lai) | Gán nhãn không cần chạy thời gian thực nên được dùng thông tin hai chiều |
| Kiểm chứng 3D | Camera + LiDAR, không dùng nhãn gốc | Tách được "không thấy vì bị che" khỏi "báo nhầm" |
| Ảnh BEV | Homography mặt đường, không dùng mô hình | Không cần GPU; đủ cho việc gán nhãn (vạch đường, vị trí trên làn) |
| Lưu trữ | File JSON / JSONL | Nhóm nhỏ, một máy chủ; không cần DB, dễ diff và đóng gói |
| Giao diện | HTML/JS thuần, three.js đóng kèm | Không cần build, chạy offline, một lệnh là chạy |
| Web không GPU | Máy chủ xếp việc, worker GPU nhận việc | Railway không có GPU; worker chỉ kết nối ra ngoài nên chạy được sau NAT |
| Chặn lỗi ở đâu | Lúc approve và lúc xuất | Sửa ngay khi còn trên frame là rẻ nhất; lúc xuất là chốt cuối |
| Ảnh lộ thông tin cá nhân | Không làm mờ được thì không gửi | Lộ một ảnh là không lấy lại được; chậm một chút thì chấp nhận được |
| Demo không GPU | Video tổng hợp + detector theo màu (`detectors/demo.py`) | Chạy trên máy bất kỳ, có sẵn tình huống lỗi để trình diễn |

## 14. Chưa làm

- EgoBlur (làm mờ chính xác hơn) cần trọng số có giấy phép, chưa tích hợp.
- Chưa có chỗ cho chủ dự án sửa cài đặt chung khi đang đăng nhập (cài đặt chung cũ vẫn là nền).
- Gửi mail mời chỉ chạy khi đặt `SMTP_*` và chưa thử với máy chủ mail thật; mặc định người mời tự gửi link.
- Hiệu chỉnh độ tin (isotonic calibration) cho risk.
- Đề xuất box 3D cho vật camera thấy mà mô hình 3D bỏ sót (`fill3d.py`, gom cụm điểm LiDAR trong box 2D): code có sẵn,
  chưa nối vào pipeline.
- Vòng active learning thật trong sản phẩm: máy đã xếp frame theo rủi ro và ghi log sửa, nhưng chưa có bước train lại
  detector từ nhãn người đã duyệt.
- Nhập dữ liệu Waymo (mới có xuất Waymo v2); SAM 3.1 cho chọn vật và theo dõi video (đang dùng SAM 2.1).

## 15. Đo và đánh giá

- **Tập chấm.** nuScenes trainval chia sẵn 700 scene train / 150 scene val; mọi mô hình 3D có sẵn đã học trên 700 scene
  train. Nhóm chia 150 scene val thành **dev** (3 scene demo, 119 keyframe: mọi lựa chọn cấu hình chỉ chọn trên đây) và
  **held-out** (các scene val còn lại, không dùng để chọn gì: 24 scene cho detector, 20 scene cho lan truyền). Khi
  fine-tune v2 trên nuImages, ảnh chụp cùng xe cùng ngày với một scene val nuScenes bị loại để không rò rỉ. Nhãn 2D
  của nuScenes là box 3D chiếu xuống, nên mAP50 2D trên held-out (0.596) thấp hơn trên nuImages val (0.786) với cùng mô
  hình; các tập 2D có nhãn vẽ tay (nuImages, KITTI, BDD100K, video phan 1) dùng cho số chính của detector.
- **Số mô hình** nằm ở `eval/report/REPORT.md` (bảng "Mô hình và kỹ thuật đang dùng" ở đầu).
- **Metric sản phẩm** là số thao tác annotator phải làm, không phải thời gian: tỉ lệ giảm khối lượng việc (WR), tải kiểm
  tra và lỗi lọt, ngưỡng và hiện trạng ở [docs/metric-danh-gia.md](docs/metric-danh-gia.md). Đo bằng
  `tools2d/metric_sim.py` (mô phỏng người duyệt trên nhãn vẽ tay; chạy đúng chuỗi detector → gộp box → QA Agent của sản
  phẩm); `--set` thử biến thể detector. Mô hình nền so cùng điều kiện zero-shot bằng `tools2d/zeroshot_compare.py`.
