"""Tổng hợp đèn pha / loá sáng lên box xe có sẵn nhãn (augment cho ca xe ngược chiều bị ngược sáng).

Ý tưởng (theo gợi ý mentor): xe thật vẫn nằm đó, chỉ bị một (hoặc hai) đốm sáng bão hoà + quầng loá + giảm tương phản
che mất chi tiết. Ta "dán" hiệu ứng đó lên đúng vị trí đèn pha/biển số của xe đã có nhãn, giữ nguyên box, để mô hình học
nhận xe qua dáng (người lái, bánh, khung) thay vì qua chi tiết bị loá.

Vị trí đốm sáng = vùng BIỂN SỐ (theo mentor: bắt chước xe đã bị che biển số, làm vùng đó sáng loá): xe máy/xe đạp ->
1 đốm ở giữa, ~61-75% chiều cao box (đuôi xe / biển số sau, hoặc đèn+biển trước khi xe ngược chiều); ô tô/tải/bus ->
1 đốm giữa ở ~70-80% chiều cao (biển số) + xác suất 0,5 thêm 2 đèn pha ở 1/4 và 3/4 chiều rộng.
plate_region(box, cls): ước lượng ô biển số; blur_plates(img, boxes): làm mờ vùng đó cho ảnh duyệt (che biển số). Đốm sáng: lõi trắng bão hoà + bloom Gauss nhiều tầng (màu trắng-vàng ngẫu nhiên) + vệt
sao (starburst) nhẹ + veiling glare toàn ảnh giảm theo khoảng cách. Cường độ / kích thước tỉ lệ với chiều cao box.
"""

import cv2
import numpy as np


def _bloom(h, w, cx, cy, r, color, gain):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    out = np.zeros((h, w, 3), np.float32)
    for k, a in ((1.0, 1.0), (2.5, 0.45), (6.0, 0.18), (14.0, 0.06)):  # lõi -> quầng rộng
        out += (a * gain) * np.exp(-d2 / (2 * (r * k) ** 2))[..., None] * color
    return out


def _streaks(h, w, cx, cy, length, color, gain, rng):
    m = np.zeros((h, w), np.float32)
    n = int(rng.integers(4, 9))
    a0 = rng.uniform(0, np.pi)
    for i in range(n):
        a = a0 + i * np.pi / n
        dx, dy = np.cos(a) * length, np.sin(a) * length
        cv2.line(m, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), 1.0, 1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 1.2)
    return (gain * 0.35) * m[..., None] * color


def plate_region(box, c):
    """Ô biển số ước lượng trong box (x1,y1,x2,y2)."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if c in ("motorcycle", "bicycle"):
        cx, cy, w, h = x1 + bw * 0.5, y1 + bh * 0.68, bw * 0.4, bh * 0.14
    else:
        cx, cy, w, h = x1 + bw * 0.5, y1 + bh * 0.75, bw * 0.22, bh * 0.1
    return int(cx - w / 2), int(cy - h / 2), int(cx + w / 2) + 1, int(cy + h / 2) + 1


def find_plate(img, box, c):
    """Tìm biển số thật trong box: biển = vùng sáng, ít bão hoà, có NHIỀU cạnh (chữ) bên trong. Quét cửa sổ cỡ biển
    (~30% rộng x 12% cao box) ở nửa dưới xe, lấy chỗ có điểm 'sáng x cạnh' cao nhất. Trả (x1,y1,x2,y2) hoặc None."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    sx1, sy1, sx2, sy2 = int(x1), int(y1 + bh * 0.5), int(x2), int(y1 + bh * 0.95)
    if sx2 - sx1 < 12 or sy2 - sy1 < 12:
        return None
    crop = img[sy1:sy2, sx1:sx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bright = ((hsv[..., 2] >= 140) & (hsv[..., 1] <= 90)).astype(np.float32)
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    edge = (gx > 60).astype(np.float32)
    ww, wh = max(8, int(bw * 0.28)), max(5, int(bh * 0.11))
    if c not in ("motorcycle", "bicycle"):
        ww, wh = max(10, int(bw * 0.22)), max(5, int(bh * 0.08))
    score = cv2.boxFilter(bright * cv2.dilate(edge, np.ones((3, 3), np.uint8)), -1, (ww, wh), normalize=True)
    score *= cv2.boxFilter(bright, -1, (ww, wh), normalize=True)  # cửa sổ phải sáng phần lớn
    dark = cv2.boxFilter((hsv[..., 2] < 100).astype(np.float32), -1, (ww, wh), normalize=True)
    score *= ((dark >= 0.08) & (dark <= 0.5)).astype(np.float32)  # phải có chữ tối; vỏ xe trắng trơn thì không
    iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    if score[iy, ix] < 0.08:
        return None
    return sx1 + ix - ww // 2, sy1 + iy - wh // 2, sx1 + ix + ww // 2, sy1 + iy + wh // 2


def blur_plates(img, boxes):
    """Che biển số cho ảnh duyệt: tìm biển thật trong mỗi box xe (find_plate) và tô đè; không thấy thì che ô nhỏ
    ước lượng (plate_region thu gọn). Chỉ che đúng biển, không che thân xe."""
    out = img.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2, c in boxes:
        if c in ("ignore", "pedestrian") or y2 - y1 < 30:
            continue
        p = find_plate(img, (x1, y1, x2, y2), c)
        if p is None:
            if y2 - y1 > 0.45 * h:  # xe sát ống kính nhìn ngang: biển không lộ, không che bừa lên thân xe
                continue
            px1, py1, px2, py2 = plate_region((x1, y1, x2, y2), c)
            cx, cy = (px1 + px2) // 2, (py1 + py2) // 2
            pw, ph = (px2 - px1) // 3, (py2 - py1) // 3
            p = (cx - pw, cy - ph, cx + pw, cy + ph)
        px1, py1, px2, py2 = p
        mx, my = max(2, (px2 - px1) // 6), max(2, (py2 - py1) // 4)
        px1, py1, px2, py2 = max(0, px1 - mx), max(0, py1 - my), min(w, px2 + mx), min(h, py2 + my)
        if px2 > px1 and py2 > py1:
            roi = out[py1:py2, px1:px2]
            small = cv2.resize(roi, (max(2, (px2 - px1) // 6), max(2, (py2 - py1) // 4)), interpolation=cv2.INTER_AREA)
            out[py1:py2, px1:px2] = cv2.GaussianBlur(
                cv2.resize(small, (px2 - px1, py2 - py1), interpolation=cv2.INTER_LINEAR), (0, 0), 2
            )
    return out


def render_glare(img, boxes, rng, k=(1, 3), strong=False):
    """img uint8 BGR; boxes list (x1,y1,x2,y2,cls). Trả ảnh mới. Chọn ngẫu nhiên k[0]..k[1] xe (cao >= 30 px) để gắn
    đèn, cường độ vừa phải: người lái / bánh xe vẫn nhìn ra được (strong=True: mạnh hơn, dùng ~20% số ảnh)."""
    h, w = img.shape[:2]
    f = img.astype(np.float32) / 255.0
    add = np.zeros_like(f)
    veil = 0.0
    cand = [b for b in boxes if 30 <= b[3] - b[1] <= 0.45 * h and b[4] not in ("ignore", "pedestrian")]  # bỏ xe quá to
    if not cand:
        return img
    n = min(len(cand), int(rng.integers(k[0], k[1] + 1)))
    for i in rng.choice(len(cand), n, replace=False):
        x1, y1, x2, y2, c = cand[i]
        bh, bw = y2 - y1, x2 - x1
        col = np.array([rng.uniform(0.85, 1.0), rng.uniform(0.92, 1.0), 1.0], np.float32)  # BGR trắng-vàng
        gain = rng.uniform(2.0, 4.0) if strong else rng.uniform(0.7, 1.8)
        px1, py1, px2, py2 = plate_region((x1, y1, x2, y2), c)
        pts = [((px1 + px2) / 2 + bw * rng.uniform(-0.05, 0.05), (py1 + py2) / 2 + bh * rng.uniform(-0.03, 0.03))]
        r = min(28.0, max(px2 - px1, py2 - py1) * (rng.uniform(0.35, 0.6) if strong else rng.uniform(0.2, 0.4)))
        if c not in ("motorcycle", "bicycle") and rng.random() < 0.5:  # ô tô: thêm 2 đèn pha
            yy = y1 + bh * rng.uniform(0.55, 0.7)
            pts += [(x1 + bw * 0.22, yy), (x1 + bw * 0.78, yy)]
        for cx, cy in pts:
            add += _bloom(h, w, cx, cy, max(r, 1.5), col, gain)
            if rng.random() < (0.6 if strong else 0.3):
                add += _streaks(h, w, cx, cy, r * rng.uniform(4, 10), col, gain, rng)
        veil = max(veil, min(0.25 if strong else 0.08, bh / h * rng.uniform(0.1, 0.4)))
    if not add.any():
        return img
    f = f * (1 - veil) + veil * 0.55  # veiling glare: giảm tương phản, sáng mờ toàn ảnh
    f = 1 - (1 - f) * np.exp(-add)  # cộng sáng kiểu "screen", bão hoà mềm
    return np.clip(f * 255, 0, 255).astype(np.uint8)
