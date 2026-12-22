"""Chấm P / R / F1 và ngưỡng F1 tốt nhất của tools2d/zeroshot_compare.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools2d"))
from zeroshot_compare import CLS_OF, best_f1, prf  # noqa: E402


def test_prf_and_best_threshold():
    labels = {"a": [[0.0, 0.0, 0.1, 0.1, 0], [0.5, 0.5, 0.6, 0.6, 5]]}
    preds = {"a": [[0.0, 0.0, 0.1, 0.1, 0.9, 0],  # đúng
                   [0.5, 0.5, 0.6, 0.6, 0.4, 0],  # đúng chỗ, sai lớp (car thay vì pedestrian)
                   [0.8, 0.8, 0.9, 0.9, 0.2, 0]]}  # thừa, điểm thấp
    r = prf(preds, labels, 0.30)
    assert r["boxes"] == 2 and r["P"] == 0.5 and r["R"] == 0.5
    r = prf(preds, labels, 0.05)
    assert r["boxes"] == 3 and abs(r["P"] - 1 / 3) < 1e-3
    b = best_f1(preds, labels)
    assert b["score"] > 0.4 and b["P"] == 1.0 and b["R"] == 0.5
    assert CLS_OF["construction_vehicle"] == 4 and CLS_OF["traffic_cone"] == 8
