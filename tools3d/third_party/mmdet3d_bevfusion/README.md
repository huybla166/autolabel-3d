# projects/BEVFusion của MMDetection3D, đã vá để chạy không cần biên dịch

Nguồn: https://github.com/open-mmlab/mmdetection3d (commit `fe25f7a`, nhánh main), thư mục `projects/BEVFusion` và
`configs/_base_/default_runtime.py`. Giấy phép Apache 2.0 (file `LICENSE` cạnh đây).

Bản gốc cần biên dịch hai op CUDA (`voxel_layer`, `bev_pool_ext`) bằng CUDA Toolkit + Visual Studio, và trọng số công bố
được train với spconv 2. Môi trường `.venv-mm3d` của repo (mmcv dựng sẵn cho Windows) không có cả hai, nên:

| File | Thay đổi |
|---|---|
| `projects/BEVFusion/bevfusion/ops/__init__.py` | `Voxelization` lấy từ `mmcv.ops`; op của mmcv trả toạ độ voxel (z, y, x), bản gốc trả (x, y, z) nên đảo lại cột |
| `projects/BEVFusion/bevfusion/ops/bev_pool/bev_pool.py` | viết lại bằng `index_add_` của PyTorch (cùng cách đánh chỉ số với `bev_pool_cuda.cu`), chỉ dùng cho suy luận |
| đã xoá `ops/voxel/`, `ops/bev_pool/src/`, `setup.py`, `demo/` | mã C++ / CUDA không còn dùng |

Trọng số: `tools3d/run3d.py` (`mmcv_layout_ckpt`) đổi layout conv thưa `[out, k, k, k, in]` (spconv 2) sang
`[k, k, k, in, out]` (op của mmcv) một lần sau khi tải, lưu thành `*-mmcvlayout.pth`. Máy có spconv 2 thì bỏ qua bước này.

Các file khác giữ nguyên bản gốc. Hai mô hình dùng thư mục này: `bevfusion` (LiDAR + 6 camera) và `transfusion_l`
(config LiDAR-only của BEVFusion). Kiểm chứng: `eval/results/det3d_strong.md`.
