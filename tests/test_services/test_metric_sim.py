"""Mô phỏng người duyệt cho metric sản phẩm 2D (tools2d/metric_sim.py): đếm thao tác, tải kiểm tra, lỗi lọt."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools2d"))
from metric_sim import match_boxes, simulate  # noqa: E402


def _b(x1, y1, x2, y2, label, score, risk):
    return {"bbox": [x1, y1, x2, y2], "label": label, "score": score, "risk": risk}


def test_simulate_counts_actions_and_leaks():
    gts = [
        {"bbox": [0, 0, 100, 100], "label": "car"},  # box đúng, low -> không thao tác
        {"bbox": [200, 0, 300, 100], "label": "truck"},  # box đúng chỗ nhưng detector nói car, medium -> đổi lớp
        {"bbox": [400, 0, 500, 100], "label": "car"},  # box lệch (IoU ~0.6), high -> chỉnh box
        {"bbox": [600, 0, 700, 100], "label": "pedestrian"},  # chỉ có gợi ý -> nhận gợi ý
        {"bbox": [800, 0, 900, 100], "label": "car"},  # không ai thấy -> vẽ thêm + vật sót không nhắc
        {"bbox": [0, 200, 100, 300], "label": "car"},  # box low nhưng sai lớp -> lỗi lọt, vẫn phải vẽ thêm? (vật đã có box sai lớp lọt)
    ]
    boxes = [
        _b(0, 0, 100, 100, "car", 0.9, 0.05),
        _b(200, 0, 300, 100, "car", 0.8, 0.3),
        _b(400, 0, 500, 100 * 0.6, "car", 0.7, 0.5),  # IoU 0.6
        _b(1000, 0, 1100, 100, "car", 0.5, 0.2),  # box thừa, medium -> xoá
        _b(1200, 0, 1300, 100, "car", 0.4, 0.05),  # box thừa, low -> lọt
        _b(0, 200, 100, 300, "bus", 0.6, 0.05),  # sai lớp, low -> lọt
    ]
    sugg = [{"bbox": [600, 0, 700, 100], "label": "pedestrian", "score": 0.2}]
    r = simulate([{"gts": gts, "boxes": boxes, "suggestions": sugg}], 0.17, 0.40)
    assert r["gt"] == 6 and r["boxes"] == 6 and r["suggestions"] == 1
    assert r["level_low"] == 3 and r["level_medium"] == 2 and r["level_high"] == 1
    assert r["act_change_class"] == 1 and r["act_edit_box"] == 1 and r["act_delete"] == 1
    assert r["act_accept_suggestion"] == 1
    # vẽ thêm: vật (800,0) không ai thấy + vật (0,200) có box sai lớp lọt (không được sửa vì không xem)
    assert r["act_add_box"] == 2 and r["leak_missed_unhinted"] == 1
    assert r["leak_wrong_box"] == 2  # box thừa low + box sai lớp low
    assert r["work"] == 2 + 1 + 1 + 1
    assert abs(r["WR"] - (1 - 5 / 6)) < 1e-3
    assert r["looked"] == 3 + 1  # 2 medium + 1 high + 1 gợi ý
    assert abs(r["review_load"] - 4 / 7) < 1e-3
    assert abs(r["leak_rate"] - 3 / 6) < 1e-3
    # ngưỡng chặt hơn: mọi box đều được xem -> không lỗi lọt từ box, còn vật sót không nhắc
    r2 = simulate([{"gts": gts, "boxes": boxes, "suggestions": sugg}], 0.0, 0.40)
    assert r2["leak_wrong_box"] == 0 and r2["act_delete"] == 2 and r2["act_change_class"] == 2
    assert abs(r2["leak_rate"] - r2["leak_missed_unhinted"] / 6) < 1e-3


def test_match_boxes_greedy_by_score():
    gts = [{"bbox": [0, 0, 100, 100], "label": "car"}]
    boxes = [_b(0, 0, 100, 100, "car", 0.5, 0.1), _b(2, 0, 102, 100, "car", 0.9, 0.1)]
    m = match_boxes(boxes, gts)
    assert m[1][0] == 0 and m[0][0] is None  # box điểm cao hơn nhận vật thật, box kia là thừa


def test_per_size_and_set_config():
    from metric_sim import set_config, simulate, size_bucket

    assert size_bucket([0, 0, 10, 10]) == "0-16" and size_bucket([0, 0, 10, 40]) == "32-64" and size_bucket([0, 0, 5, 300]) == "128+"
    gts = [{"bbox": [0, 0, 10, 10], "label": "car"}, {"bbox": [100, 0, 200, 150], "label": "car"}]
    boxes = [_b(100, 0, 200, 150, "car", 0.9, 0.05)]
    r = simulate([{"gts": gts, "boxes": boxes, "suggestions": []}], 0.17, 0.40)
    assert r["per_size"]["0-16"] == {"gt": 1, "add": 1, "unhinted": 1} and r["per_size"]["128+"] == {"gt": 1}

    class _Y:
        tiles = 1
        weights = "a.pt"

    class _D:
        score_threshold = 0.1
        suggest_min_score = None
        yoloe = _Y()

    class _C:
        detection = _D()

    c = _C()
    set_config(c, ["detection.score_threshold=0.05", "detection.yoloe.tiles=2", "detection.suggest_min_score=0.05", "detection.yoloe.weights=b.pt"])
    assert c.detection.score_threshold == 0.05 and c.detection.yoloe.tiles == 2 and c.detection.suggest_min_score == 0.05
    assert c.detection.yoloe.weights == "b.pt"
    set_config(c, ["detection.suggest_min_score=none"])
    assert c.detection.suggest_min_score is None
