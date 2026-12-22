# Triển khai cho client dùng thử: web trên Railway, GPU ở máy nhà

```
 Client (trình duyệt) ──HTTPS──▶  Railway: máy chủ web (PROCESSING_MODE=remote)
                                   UI, đăng nhập, dự án + file của từng tài khoản (volume /app/data)
                                   xếp hàng việc nặng, không chạy model
                                        ▲
                                        │ HTTPS, máy GPU tự gọi ra (không mở cổng, không tunnel)
                                        │ nhận việc → tải dữ liệu → chạy → gửi kết quả
                                   Máy có GPU: python -m src.worker
```

- Client tải video / ảnh lên và xem ảnh từ Railway: tốc độ không phụ thuộc mạng nhà.
- Máy GPU chỉ kết nối ra ngoài, 5 giây hỏi việc một lần. Tắt máy thì dự án mới đứng ở "Đang chờ máy xử lý (GPU)
  nhận việc", dự án đã xong vẫn xem / sửa nhãn bình thường. Máy bật lại thì tự làm tiếp.
- Mỗi việc: worker tải bản sao thư mục dự án, chạy đúng các bước như chế độ thường (cắt frame, detect, QA Agent, VLM
  nếu bật, 3D nếu có LiDAR và có môi trường MMDetection3D), làm mờ mặt / biển số cho mọi ảnh, rồi gửi kết quả lên theo
  từng phần 64 MB.

## 1. Tạo dịch vụ trên Railway (người có tài khoản làm)

1. Đăng ký <https://railway.com>, chọn gói Hobby (có volume 5 GB, tăng được).
2. **New Project → Deploy from GitHub repo** → chọn repo `P-130`, nhánh `main`. Repo của tổ chức: Railway sẽ xin quyền
   cài GitHub App cho tổ chức, owner của tổ chức phải duyệt.
3. Railway tự nhận `Dockerfile` và `railway.json` (health check `/health`).
4. Tab **Variables** của service, thêm:

   | Biến | Giá trị |
   |---|---|
   | `PROCESSING_MODE` | `remote` |
   | `WORKER_TOKEN` | chuỗi ngẫu nhiên dài, vd kết quả của `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
   | `AUTH_REQUIRED` | `true` |
   | `AUTH_OPEN_SIGNUP` | `true` nếu cho client tự đăng ký; `false` thì chỉ vào bằng link mời |
   | `APP_ENV` | `production` |
   | `RAILWAY_RUN_UID` | `0` (volume của Railway thuộc root; thiếu biến này máy chủ không ghi được dữ liệu) |
   | `PUBLIC_URL` | `https://<tên>.up.railway.app` (gốc của link mời) |

5. Chuột phải service → **Attach volume**, mount path: `/app/data` (dự án, file tải lên, tài khoản đều nằm ở đây).
6. **Settings → Networking → Generate Domain**: được link cố định `https://<tên>.up.railway.app`. Có tên miền riêng thì
   thêm ở **Custom Domain** (trỏ CNAME theo hướng dẫn của Railway).
7. Mở link, **đăng ký tài khoản đầu tiên ngay**: tài khoản đầu tiên là admin (thấy mọi dự án). Sau đó mới gửi link cho
   client.

## 2. Chạy worker trên máy có GPU

Trong thư mục repo (bản cùng commit với máy chủ), thêm vào `.env`:

```
WORKER_SERVER=https://<tên>.up.railway.app
WORKER_TOKEN=<cùng chuỗi với Railway>
```

Rồi chạy bằng Python của môi trường có GPU (môi trường dùng để train / chạy detector, có `ultralytics`,
`open-image-models`):

```
python -m src.worker
```

Thấy dòng `Worker ... đang chờ việc từ https://...` là xong. Để cửa sổ này mở trong lúc client dùng thử. Muốn tự chạy khi
bật máy: Task Scheduler → tạo task "At log on" chạy lệnh trên với thư mục bắt đầu là thư mục repo.

Thử một việc rồi thoát: `python -m src.worker --once`. Thư mục làm việc tạm: `data/worker/` (tự dọn sau mỗi việc).

## 3. Kiểm tra

1. Đăng nhập bằng tài khoản thứ hai (client thử), tạo dự án với một video ngắn.
2. Thẻ dự án hiện "Đang chờ máy xử lý (GPU) nhận việc", rồi tiến độ từng bước khi worker nhận.
3. Xong: mở dự án, ảnh hiện (đã làm mờ mặt / biển số), có box.
4. Tài khoản khác không thấy dự án này (danh sách trống, mở link trực tiếp bị 403).

## Tính năng nào chạy ở đâu

| Tính năng | Chạy ở |
|---|---|
| Các bước xử lý dự án (cắt frame, detect, QA Agent, VLM, 3D) | worker GPU |
| Áp dụng lại cài đặt | worker GPU |
| Lan truyền "Chính xác" (DAM4SAM) hoặc Cài đặt chọn DAM4SAM | worker GPU (chạy nền, UI hiện tiến độ như cũ); chỉ chọn được khi máy GPU đang nối đã cài DAM4SAM (worker tự báo, xem `tools2d/dam4sam.py`) |
| Thêm mô hình 3D trong dự án (BEVFusion, TransFusion-L, bản gộp) | worker GPU |
| Đánh giá trước / sau (cần dữ liệu có nhãn gốc) | worker GPU |
| Lan truyền thường (optical flow), sửa / duyệt nhãn, xuất file | máy chủ web |
| "Chọn vật" | máy chủ web: SAM 2.1 tiny (ONNX, tải sẵn trong image) nếu máy chủ có từ 2 GB RAM, không thì GrabCut |

- SAM tiny chạy CPU chiếm khoảng 1 GB RAM: gói Trial (1 GB) / Free (0.5 GB) của Railway sẽ bị tắt vì hết bộ nhớ nên máy
  chủ tự dùng GrabCut. Lên gói Hobby là SAM tự bật (lần bấm đầu của mỗi ảnh ~5 s, bấm tiếp ~0.1 s). Đổi ngưỡng bằng biến
  `SAM_MIN_RAM_GB`.
- Trong lúc dự án đang chờ / đang chạy việc trên worker, sửa frame của dự án đó bị từ chối (409 PROJECT_BUSY): kết quả
  worker gửi về thay cả thư mục nhãn, phần sửa lúc đó sẽ mất. Xem nhãn vẫn được.
- Ảnh chỉ gửi cho client khi đã được worker làm mờ; ảnh nào chưa làm mờ thì máy chủ trả lỗi 503 thay vì gửi ảnh gốc.
- Mỗi worker một việc một lúc, mỗi dự án một việc một lúc. Nhiều máy GPU: chạy worker trên từng máy (`--id` khác nhau),
  việc tự chia.
