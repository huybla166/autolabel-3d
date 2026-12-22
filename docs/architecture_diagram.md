# Architecture Diagram — AutoLabel 3D (2D + 3D)

## Luồng tổng thể

Ảnh xuất sẵn từ đúng sơ đồ dưới: [architecture.png](architecture.png). Giải thích từng phần bằng lời:
[ARCHITECTURE.md](../ARCHITECTURE.md).

```mermaid
graph LR
    subgraph IN[1. Dữ liệu vào]
        P[Trang Dự án: tải lên<br/>video / ảnh / nuScenes / KITTI / LiDAR + camera]
        N[nuScenes: keyframe + sweep 10–12 Hz<br/>LIDAR_TOP, calib, ego pose]
        P -->|ingest: đổi sang nuScenes| N
    end
    subgraph DET[2A. Detection 2D]
        YE[YOLOE-26-L v2 đa miền<br/>mặc định]
        ALT[YOLOE zero-shot / YOLO26 /<br/>YOLO-World / Grounding DINO / Florence-2]
        FU[Fusion kiểu WBF + box 3D chiếu xuống<br/>nhãn ≥ 0.30 · gợi ý 0.15–0.30]
        YE --> FU
        ALT -. tuỳ chọn .-> FU
    end
    subgraph D3[2B. Detection 3D - GPU]
        M3[BEVFusion: LiDAR + 6 camera<br/>thiếu camera: TransFusion-L]
        TR[Tinh chỉnh theo track<br/>kích thước · vận tốc · hướng · bù keyframe]
        VF[Kiểm chứng box bằng 6 camera<br/>+ số điểm LiDAR]
        M3 --> TR --> VF
    end
    subgraph QA[3. QA Agent - LangGraph]
        Q[confidence · LiDAR · temporal · hình học<br/>→ issue code → risk low / medium / high]
    end
    N --> YE
    N --> M3
    TR -->|fuse2d| FU
    FU --> Q
    N -->|LiDAR chiếu lên ảnh| Q
    Q --> UI[4. UI review by exception<br/>Ảnh · Video · 3D]
    VF --> UI
    US[Tài khoản · link mời · vai trò<br/>chia việc · khoá frame] --> UI
    SG[Chọn vật: SAM 2.1 ONNX<br/>bấm điểm / khung thô → mask + box] --> UI
    UI -->|approve keyframe| PR[Lan truyền nhãn<br/>2D: optical flow + ByteTrack hoặc DAM4SAM + BoT-SORT<br/>3D: vận tốc mô hình + ego pose]
    PR -->|box ↦ ở keyframe sau| UI
    UI --> LOG[5. Correction log · QC · Metrics<br/>TrackEval: HOTA / IDF1]
    UI --> DS[6. Xuất COCO / nuScenes / KITTI / Waymo v2<br/>chỉ frame đã approve]
```

`fuse2d` là bước "Gộp box 3D vào nhãn 2D" của dự án có LiDAR (`src/services/lidar2d.py`): box 3D chiếu xuống ảnh rồi
gộp với box của detector ảnh, trước khi QA Agent chấm. Ở chế độ `remote`, mọi khối cần GPU chạy trên worker
(`python -m src.worker`), máy chủ web chỉ xếp việc và phục vụ UI ([deploy-railway.md](deploy-railway.md)).

Số đo của từng khối (so với nhãn gốc nuScenes, trên tập không dùng để chọn cấu hình; nguồn:
[eval/report/REPORT.md](../eval/report/REPORT.md)):

- Detector 2D, YOLOE-26-L v2 đa miền: mAP50 0.596 trên 4,852 keyframe CAM_FRONT held-out (bản v1 chỉ fine-tune nuImages:
  0.585; YOLOE zero-shot: 0.312 trên test 957 keyframe).
- Gộp box 3D vào 2D: 6 camera, 5,742 ảnh test: mAP50 0.560 → 0.672, box phải sửa (thừa + sót) 23,432 → 15,184 (−35%).
- 3D, BEVFusion + track: mAP 0.677 / NDS 0.729 trên 23 scene held-out (bản gộp PointPillars + SSN + CenterPoint pillar +
  CenterPoint voxel + track trước đây: 0.641 / 0.703).
- Kiểm chứng 3D bằng camera (đo với CenterPoint voxel, 3 scene dev): 51% box tự duyệt, 93% trong số đó đúng; bắt 86% box sai.
- Lan truyền 2D (20 scene held-out, detector v2): optical flow + ByteTrack HOTA 0.645 / IDF1 0.819, bớt 70.4% việc ở các
  keyframe sau; DAM4SAM + BoT-SORT HOTA 0.645 / IDF1 0.821, bớt 71.7% nhưng chậm ×3.6 và cần GPU.
- Lan truyền 3D: 94% box ghi ra đúng vật (P 0.940, R 0.653).

Chi tiết và so sánh từng phương pháp: [eval/results/bang-so-sanh.md](../eval/results/bang-so-sanh.md).

## QA Agent (src/agents/graph.py)

```mermaid
graph LR
    START((START)) --> A[confidence_check]
    START --> B[lidar_check]
    START --> T[temporal_check]
    A --> I[issue_generation]
    B --> I
    T --> I
    I --> R[risk_scoring]
    R --> END((END))
```

Ba check chạy song song, `issue_generation` chờ đủ cả ba (`add_edge([...], ...)`). Check hình học chạy trong
`issue_generation`. Agent tất định, không gọi LLM.

`risk = 0.60·(1 − score) + 0.25·lidar + 0.15·geometric` (trọng số temporal hiện là 0: `FLICKER` chỉ đẩy box lên tối thiểu
0.17). Nhóm: low < 0.17 ≤ medium < 0.40 ≤ high. Mọi số ở mục `qa.risk` của
[configs/autolabel.yaml](../configs/autolabel.yaml).

## Thành phần

| Thành phần | File | Vai trò |
|---|---|---|
| Loader nuScenes | `src/services/nuscenes_data.py` | Keyframe, sweep 12Hz, chiếu LiDAR→ảnh có bù ego-motion, GT 2D chiếu từ 3D |
| Detector | `src/services/detectors/` | YOLOE-26-L v2 đa miền (mặc định, `weights/yoloe-26l-multidomain-1280.pt`) / YOLOE zero-shot / YOLO26 / YOLO-World / Grounding DINO / Florence-2, fuse kiểu WBF, cache theo `sample_data` token |
| Gợi ý | `src/services/pipeline.py` (`suggest_boxes`) | Box 0.15–0.30 không thành nhãn mà thành gợi ý nét chấm; người nhận hoặc bỏ |
| Gộp 3D vào 2D | `src/services/lidar2d.py` | Chiếu box 3D xuống ảnh, gộp với box detector; box chỉ camera thấy bị hạ điểm (×0.5, ×0.3 khi không có điểm LiDAR) |
| QA Agent | `src/agents/` | 3.1–3.5, sinh issue code + risk |
| Pipeline | `src/services/pipeline.py`, `src/cli.py` | Chạy batch, ghi frame JSON vào workspace |
| Review | `src/services/review.py`, `history.py`, `sweep_review.py` | Keep / Delete / Change class / Edit box / Add box / nhận gợi ý / Batch approve, trả lại, hoàn tác, M4, flag precision/recall |
| Store | `src/services/store.py`, `fsutil.py` | File JSON + `corrections.jsonl`, ghi file nguyên tử |
| QC | `src/services/qc/` | Kiểm nhãn cuối, audit Wilson, checklist READY, Quick Check |
| Xuất | `src/services/exporter.py`, `export_coco_client.py`, `export_nusc.py`, `export_kitti.py`, `export_waymo.py` | Workspace: COCO + JSONL + manifest. Dự án: COCO (`annotations.json` + ảnh đã làm mờ), nuScenes, KITTI, Waymo v2; chỉ frame đã approve |
| Đánh giá | `src/services/evaluation.py` | mAP@0.5/0.7, flag recall/precision so với GT |
| API | `src/api/` | `routes.py` (2D), `routes3d.py`, `projects_routes.py`, `auth_routes.py`, `worker_routes.py` |
| UI | `src/web/` | HTML/JS thuần, FastAPI phục vụ ở `/ui/` |
| Lan truyền 2D | `src/services/propagation.py`, `flow.py`, `sequence.py` | Track qua mọi ảnh 12 Hz giữa hai keyframe: dự đoán box bằng optical flow (OpenCV DIS), ghép detection hai lượt kiểu ByteTrack |
| Lan truyền 3D | `src/services/propagation3d.py` | Track box 3D đã duyệt theo vận tốc mô hình + ego pose, giữ track qua 4 keyframe bị che |
| Chọn vật | `src/services/segment.py` | Bấm điểm / kéo khung thô → mask + box: SAM 2.1 ONNX (CPU được), lùi về SAM PyTorch rồi GrabCut |
| Luồng lan truyền | `src/services/sequence.py`, `dam4sam.py`, `botsort.py` | Hai lựa chọn trên UI: "Optical flow + ByteTrack" (mặc định) hoặc "DAM4SAM + BoT-SORT" |
| TrackEval | `src/services/trackeval.py`, `tools2d/dam4sam.py` | HOTA / DetA / AssA / MOTA / IDF1 / IDSW / Frag; so sánh các cấu hình tracker |
| Nhiều người dùng | `src/services/users.py`, `src/api/auth_routes.py`, `auth_middleware.py` | Tài khoản, link mời / nhận lời mời trong app, vai trò, chia việc, khoá frame (409 `FRAME_LOCKED`), cài đặt riêng từng người |
| Nhật ký bảo mật | `src/services/audit.py` | `data/audit.jsonl`: đăng nhập, tạo / xoá / khôi phục dự án, xuất, duyệt / trả lại; trang "Nhật ký" |
| BEV (3D) | `src/services/bev.py` | Ảnh mặt đường nhìn từ trên: ghép 6 camera và ±4 keyframe theo ego pose, mặt đường theo LiDAR |
| Dự án end-user | `src/services/projects.py`, `ingest/`, `jobs.py` | Tải lên, đổi định dạng sang nuScenes, các bước ingest → label2d → predict3d → fuse2d → verify3d chạy nền, thùng rác 7 ngày |
| Chạy từ xa | `src/services/remote.py`, `src/worker.py`, `src/api/worker_routes.py`, `chunked.py` | Máy chủ web không GPU xếp việc; worker GPU tải bản sao dự án, chạy, gửi kết quả theo đợt |
| Riêng tư | `src/services/privacy.py` | Làm mờ mặt / biển số trước khi ảnh rời máy chủ; không làm mờ được thì trả 503 |
| Cài đặt trên UI | `src/services/ui_settings.py`, `relabel.py`, `temporal_eval.py` | Chỉnh tham số theo dự án / theo người, áp dụng lại, chạy đánh giá trước / sau |

## Phần 3D

```mermaid
flowchart LR
    D[(nuScenes<br/>LiDAR + 6 camera)] --> M["tools3d/run3d.py<br/>MMDetection3D trên GPU<br/>BEVFusion · TransFusion-L · CenterPoint · SSN · PointPillars"]
    M --> F["tools3d/refine3d.py<br/>tinh chỉnh theo track<br/>(gộp nhiều mô hình khi chỉ định)"]
    F -->|results_nusc.json| E1[mAP / NDS<br/>eval/results/det3d_strong.md]
    F -->|preds.json / ui_preds.json| L["bước verify3d của dự án<br/>hoặc src.cli label3d → label3d.py"]
    F -->|fuse2d| L2[lidar2d.py: box 3D chiếu<br/>xuống ảnh, gộp vào nhãn 2D]
    D --> L
    Y[YOLOE 2D trên 6 camera<br/>cache detection] --> V
    L --> V["verify3d.py<br/>chiếu box → camera, che khuất, độ rõ,<br/>điểm LiDAR, khớp Hungarian"]
    V -->|verdict + level| W[(workspace/frames3d/&lt;model&gt;/*.json<br/>lidar3d/*.bin)]
    W --> A[api/routes3d.py] --> U[UI 3D<br/>app3d.js + three.js]
    U -->|Keep / Delete / đổi lớp / sửa / ＋ Box / approve| R[review3d.py<br/>corrections3d.jsonl]
    R --> X[Xuất nuScenes / KITTI / Waymo v2<br/>export_nusc.py · export_kitti.py · export_waymo.py]
    W --> E2[eval3d.py: verdict so với GT]
```

| Thành phần | File | Vai trò |
|---|---|---|
| Runner mô hình 3D | `tools3d/run3d.py` | Tạo info MMDet3D cho các scene val có trên máy, suy luận, chấm nuScenes DetectionEval trên đúng các scene đó. `predict` cho dữ liệu của dự án: BEVFusion nếu đủ 6 camera kiểu nuScenes, không thì TransFusion-L |
| Gộp và tinh chỉnh 3D | `tools3d/refine3d.py` | Chỉnh kích thước / vận tốc / hướng theo track, bù keyframe bị hụt cho dự đoán của BEVFusion (mặc định; thiếu camera thì TransFusion-L); gộp nhiều mô hình khi chỉ định (bản gộp PointPillars + SSN + CenterPoint pillar + CenterPoint voxel cũ). Camera (FCOS3D, PGD) đã thử, làm ensemble kém đi nên không dùng |
| Kiểm chứng 3D | `src/services/verify3d.py` | Kết luận từng box: DUNG / BOX LECH / SAI LOP / NGHI BAO NHAM / CAMERA KHONG XAC NHAN / CHUA DU THONG TIN |
| Tạo frame 3D | `src/services/label3d.py` | Đọc dự đoán, gộp LiDAR keyframe + sweep, chạy kiểm chứng, lưu frame + point cloud cho UI |
| Duyệt 3D | `src/services/review3d.py` | Keep / Delete / Change class / Edit box / Add box / Batch approve, metrics |
| Đánh giá 3D | `src/services/eval3d.py` | Tỉ lệ tự duyệt, precision nhóm tự duyệt, recall lỗi, flag precision |
