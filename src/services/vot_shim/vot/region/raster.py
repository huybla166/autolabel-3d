"""calculate_overlaps tối thiểu: IoU từng cặp vùng (hình chữ nhật hoặc mask đổi sang hình chữ nhật)."""


def _rect(r):
    from vot.region import RegionType

    return r if r.type == RegionType.RECTANGLE else r.convert(RegionType.RECTANGLE)


def _iou(a, b) -> float:
    a, b = _rect(a), _rect(b)
    if a.is_empty() and b.is_empty():
        return 1.0
    ix = max(0.0, min(a.x + a.width, b.x + b.width) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.height, b.y + b.height) - max(a.y, b.y))
    inter = ix * iy
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def calculate_overlaps(first, second, bounds=None):
    """IoU của first[i] với second[i] (bounds bỏ qua: hình chữ nhật không cần cắt theo khung ảnh ở đây)."""
    if len(first) != len(second):
        raise ValueError("Hai danh sách vùng phải dài bằng nhau")
    return [_iou(a, b) for a, b in zip(first, second, strict=True)]
