# Báo cáo kiểm thử và đánh giá — AutoLabel 3D

**Cập nhật:** 18/10/2026
**Nguồn bằng chứng:** WORKLOG.md, docs/eval-evidence.md, eval/report/REPORT.md và các kết quả trong eval/results/.
**Phạm vi cập nhật:** Tổng hợp kết quả đã ghi nhận; lượt cập nhật tài liệu này không chạy lại bộ test.

## 1. Kết quả kiểm thử tự động

| Ngày ghi nhận | Phạm vi | Kết quả được ghi trong worklog |
|---|---|---|
| 30/09 | Cấu hình optical flow và ngưỡng risk qua giao diện | 152 test pass |
| 05/10 | Kiểm tra pipeline với detector fine-tune và ngưỡng QA mới | 244 test pass |
| 10/10 | Rà soát sau khi đồng bộ cấu hình Modal GPU / Remote GPU | 275 test pass |
| 12/10 | Hồi quy sau thay đổi 3D | 299 passed, 3 skipped |
| 15/10 | Hồi quy local và remote; API /api/v1/* và /p/{id}/* | 299 passed; API thông suốt |

Coverage chưa được ghi nhận trong các nguồn trên; không suy diễn tỷ lệ coverage từ số test pass.

## 2. Kiểm thử thủ công trên sản phẩm

Tài liệu docs/eval-evidence.md mô tả 14 ca kiểm thử, gồm mục tiêu, thao tác UI hoặc API, kết quả mong đợi và output thực tế.

| Ca | Hạng mục | Kết quả đã ghi |
|---|---|---|
| TC-01–TC-07 | Xếp hàng theo risk, giải thích QA, chặn approve, sửa/undo, duyệt theo lô, metrics và xuất COCO | Đạt |
| TC-08 | So detector 2D fine-tune với zero-shot | Đạt; mAP50 tăng từ 0.312 lên 0.589 trên tập kiểm thử ghi trong tài liệu |
| TC-09 | Lan truyền nhãn 2D qua keyframe | Đạt; 77% box được ghi là bám đúng vật trong phép đo được nêu |
| TC-10 | Auto-label 3D | Đạt; mAP 0.668, NDS 0.713 |
| TC-11 | Kiểm tra temporal với vật ở gần di chuyển nhanh | Có lỗi đã biết; cần theo dõi và khắc phục |
| TC-12 | SAM 2.1: tạo mask/box bằng click hoặc khung thô | Đạt trong các thao tác và dữ liệu được ghi |
| TC-13 | Đăng nhập và khóa frame giữa nhiều người dùng | Đạt; API từ chối thao tác sửa khi frame đang bị khóa |
| TC-14 | So sánh tracker bằng TrackEval | Đạt; trên held-out, flow + ByteTrack HOTA 0.563; DAM4SAM + BoT-SORT HOTA 0.573 |

## 3. Chỉ số đánh giá sản phẩm có bằng chứng

| Hạng mục | Kết quả đã ghi | Nguồn |
|---|---|---|
| Detector 2D | mAP50 0.312 → 0.589 khi so fine-tune với zero-shot | docs/eval-evidence.md, TC-08 |
| Detector 3D | mAP 0.668; NDS 0.713 | docs/eval-evidence.md, TC-10 |
| Tracking held-out | HOTA 0.563 với flow + ByteTrack; 0.573 với DAM4SAM + BoT-SORT | docs/eval-evidence.md, TC-14 |
| VLM QA xe ngược chiều bị chói đèn | Phát hiện 7/22 → 13/22 tình huống xe trong tập thử | WORKLOG.md, 10/10 |
| Đa client qua tunnel | 3 client; latency dưới 120 ms trong lần thử được ghi | WORKLOG.md, 09/10 |

## 4. Hạn chế và phần chưa đo

- TC-11 còn ghi nhận lỗi temporal với vật gần di chuyển nhanh.
- Chưa có số liệu coverage trong bằng chứng hiện có.
- Chưa có bảng user satisfaction/điểm hài lòng trong báo cáo này.
- Kết quả 299 passed lấy từ worklog ngày 15/10; không được chạy lại trong lúc cập nhật tài liệu.
- Các chỉ số mô hình phụ thuộc tập dữ liệu, cấu hình và giao thức ghi trong từng báo cáo; không nên so sánh khác tập như cùng một phép đo.

## 5. Kết luận

Bộ kiểm thử tự động và các ca kiểm thử thủ công đã bao phủ API, giao diện duyệt, QC, xuất nhãn, phân quyền, worker và các pipeline 2D/3D. Bằng chứng hiện có ghi nhận một lỗi temporal còn mở ở TC-11; coverage và phản hồi người dùng chưa được đo hoặc chưa được đưa vào báo cáo.

## 6. Tài liệu tham chiếu

- docs/eval-evidence.md — output thực tế của 14 ca kiểm thử thủ công.
- eval/report/REPORT.md — báo cáo đánh giá mô hình và giao thức đánh giá.
- eval/results/ — kết quả thí nghiệm theo từng thành phần.
- WORKLOG.md — nhật ký các lần hồi quy, kiểm thử và triển khai.