Đọc hết khoảng 5 phút. Gặp ca khó, xem mục **4. Ca dễ nhầm**.

## 1. Nguyên tắc chính

- **Vẽ sát phần nhìn thấy.** Không đoán phần bị che.
- **Xe máy, xe đạp: một box gồm xe và người trên xe**, kể cả hàng chở theo.
- **Mỗi đối tượng một box**, kể cả khi đứng sát nhau.
- **Đối tượng quá nhỏ hoặc quá mờ, không nhận ra là gì: không vẽ.**
- **Xem các box nét chấm (gợi ý) trước khi duyệt.** Khoảng 1/3 là đối tượng thật bị sót.

## 2. Chọn lớp nào?

| Đối tượng | Lớp |
|---|---|
| Ô tô con, SUV, xe 7 chỗ, xe van, xe 16 chỗ, taxi | `car` |
| Xe tải mọi cỡ, xe bán tải, xe ba gác chở hàng | `truck` |
| Xe buýt, xe khách | `bus` |
| Rơ-moóc, container đang được kéo (cabin kéo phía trước là `truck`) | `trailer` |
| Máy xúc, xe lu, cần cẩu, xe trộn bê tông | `construction_vehicle` |
| Người đi bộ, người đứng, người đẩy xe hàng, người ngồi xe lăn | `pedestrian` |
| Xe đạp (đạp bằng chân), gồm cả người đạp | `bicycle` |
| Xe máy, xe tay ga, xe máy điện, xe đạp điện kiểu tay ga, gồm cả người lái và người ngồi sau | `motorcycle` |
| Cọc, nón giao thông | `traffic_cone` |
| Rào chắn, dải phân cách tạm (di chuyển được) | `barrier` |

**Không vẽ:** dải phân cách bê tông cố định, hình xe trên biển quảng cáo, bóng xe phản chiếu trên kính hoặc vũng nước.

## 3. Cách vẽ box

- **Sát mép.** Bốn cạnh box chạm mép ngoài phần nhìn thấy của đối tượng. Ví dụ: ô tô bị cây che nửa sau thì box chỉ bao nửa trước.
- **Xe hai bánh gồm cả người.** Box xe máy, xe đạp bao cả người lái, người ngồi sau và mũ bảo hiểm. Không vẽ thêm box `pedestrian` cho người ngồi trên xe.
- **Xe chở hàng cồng kềnh.** Xe máy chở bao tải, lồng gà, thùng xốp, ống nhựa…: box bao cả xe, người và hàng, kể cả khi hàng rộng hơn xe nhiều lần. Lớp vẫn là `motorcycle`.
- **Đối tượng bị cắt ở mép ảnh.** Vẽ tới đúng mép ảnh, chọn lớp như bình thường. Ví dụ: xe máy sát camera chỉ thấy nửa xe vẫn là `motorcycle`.
- **Xe ngược chiều bị chói đèn.** Vẫn vẽ nếu đoán được loại xe: một đèn tròn ở giữa, cao khoảng 1 m là xe máy; hai đèn cách xa nhau là ô tô hoặc xe lớn hơn. Box bao toàn bộ thân xe ước lượng quanh đèn, không chỉ đốm sáng.
- **Đối tượng quá nhỏ hoặc quá mờ.** Cao dưới khoảng 30 pixel ở mức zoom 100%, hoặc mờ đến mức không nhận ra lớp: không vẽ.
- **Nhiều xe máy chen nhau.** Vẽ từng chiếc một.
- **Xe đang đỗ.** Vẽ như xe đang chạy.

## 4. Ca dễ nhầm

| Khi phân vân giữa | Cách phân biệt |
|---|---|
| Xe máy hay xe đạp | Xe máy có đèn pha, yếm, ống xả. Xe đạp có khung tam giác, bàn đạp, bánh mỏng. |
| Xe máy chói đèn hay ô tô | Xe máy: một đèn, hẹp, có người ngồi phía trên đèn. Ô tô: hai đèn nằm ngang, rộng. |
| Người hay xe máy đang dừng | Người đứng cạnh xe máy đang dựng chân chống: hai box riêng, một `pedestrian` và một `motorcycle`. |
| Ô tô hay xe tải | Thùng hàng tách rời khỏi cabin là `truck`. Xe bán tải cũng là `truck`. |
| Xe buýt hay xe tải | Nhiều cửa sổ hành khách chạy dọc thân xe là `bus`. |

## 5. Box gợi ý (nét chấm xám)

Box nét chấm có dấu "?" là đối tượng có độ tin cậy thấp. Bật / tắt bằng ô **Gợi ý** trên thanh công cụ.

- **Đúng là đối tượng thật:** bấm vào box, sửa lớp hoặc vẽ lại nếu cần, rồi bấm **Nhận** (hoặc Enter).
- **Không phải đối tượng thật:** bấm vào box rồi bấm **Bỏ gợi ý**.
- Gợi ý không chặn việc duyệt. Gợi ý chưa nhận sẽ không có trong dữ liệu xuất.

## 6. Trước khi duyệt frame

- Đã xử lý mọi box đỏ (rủi ro cao) và cam (rủi ro trung bình): giữ, sửa hoặc xoá.
- Đã xem các box gợi ý.
- Đã kiểm tra lại mép ảnh, vùng tối và đối tượng nhỏ ở xa.

## 7. Thông tin cá nhân

Ứng dụng tự làm mờ khuôn mặt và biển số trước khi hiện ảnh. Nếu thấy khuôn mặt hoặc biển số chưa được làm mờ, báo ngay cho
trưởng nhóm và không chụp màn hình gửi ra ngoài.
