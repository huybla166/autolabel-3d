"""SAM 3.1 làm detector: chọn qua ô "Mô hình phát hiện 2D" (detection.yoloe.weights = sam3*.pt), map cụm từ -> lớp,
quy đổi điểm về thang của v2, gộp box trùng giữa các cụm từ, báo lỗi rõ khi thiếu trọng số, khoá cache riêng."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from src.models.qa_config import load_autolabel_config
from src.services.detectors.sam3 import calibrate, is_sam3_weights


class _Boxes:
    def __init__(self, rows):
        self._rows = rows  # (x1, y1, x2, y2, conf, cls)

    @property
    def xyxy(self):
        return np.array([r[:4] for r in self._rows], float) if self._rows else np.zeros((0, 4))

    @property
    def conf(self):
        return np.array([r[4] for r in self._rows], float)

    @property
    def cls(self):
        return np.array([r[5] for r in self._rows], float)

    def __len__(self):
        return len(self._rows)


class _Result:
    def __init__(self, rows):
        self.boxes = _Boxes(rows)
        self.masks = None


class FakePredictor:
    """Giả SAM3SemanticPredictor: trả một box cho "car" và một box trùng cho "van" (cùng lớp car), một người điểm thấp."""

    last: FakePredictor | None = None

    def __init__(self, overrides):
        self.overrides = overrides
        self.calls: list[list[str]] = []
        FakePredictor.last = self

    def set_image(self, path):
        self.image = path

    def __call__(self, text):
        self.calls.append(list(text))
        rows = []
        for i, t in enumerate(text):
            if t == "car":
                rows.append((10, 10, 110, 60, 0.9, i))
            elif t == "van":
                rows.append((12, 11, 108, 61, 0.8, i))
            elif t == "pedestrian":
                rows.append((200, 20, 220, 80, 0.35, i))  # dưới offset 0.39 -> bỏ
            elif t == "person":
                rows.append((300, 20, 320, 80, 0.7, i))
        return [_Result(rows)]


@pytest.fixture
def fake_sam3(monkeypatch):
    sam_mod = types.ModuleType("ultralytics.models.sam")
    sam_mod.SAM3SemanticPredictor = FakePredictor
    monkeypatch.setitem(sys.modules, "ultralytics", types.ModuleType("ultralytics"))
    monkeypatch.setitem(sys.modules, "ultralytics.models", types.ModuleType("ultralytics.models"))
    monkeypatch.setitem(sys.modules, "ultralytics.models.sam", sam_mod)
    monkeypatch.setattr("src.services.detectors.sam3.pick_device", lambda: "cpu")
    monkeypatch.setattr("src.services.detectors.missing_packages", lambda names: [])
    return sam_mod


def _config(weights: str):
    cfg = load_autolabel_config("configs/autolabel.yaml")
    cfg.detection.yoloe.weights = weights
    return cfg


def test_helpers():
    assert is_sam3_weights("weights/sam3.1_multiplex.pt") and is_sam3_weights("SAM3.pt")
    assert not is_sam3_weights("weights/yoloe-26l-multidomain-1280.pt")
    assert calibrate(0.39, 0.39) == 0.0 and calibrate(1.0, 0.39) == 1.0
    assert calibrate(0.57, 0.39) == pytest.approx(0.295, abs=1e-3)  # ngưỡng F1 tốt nhất của SAM ~ của v2
    assert calibrate(0.2, 0.0) == 0.2


def test_model_choice_builds_sam3(fake_sam3, tmp_path):
    from src.services.detectors import build_detector
    from src.services.detectors.sam3 import Sam3Detector

    w = tmp_path / "sam3.1_multiplex.pt"
    w.write_bytes(b"x")
    cfg = _config(str(w))
    det = build_detector("yoloe", cfg)
    assert isinstance(det, Sam3Detector)
    pred = FakePredictor.last
    assert pred.overrides["model"] == str(w) and pred.overrides["save"] is False
    # ngưỡng gốc tương ứng score_threshold của sản phẩm sau quy đổi
    off = cfg.detection.sam3.score_offset
    assert pred.overrides["conf"] == pytest.approx(off + cfg.detection.score_threshold * (1 - off))
    img = tmp_path / "a.jpg"
    img.write_bytes(b"")
    dets = det.detect([img])[0]
    asked = [p for c in pred.calls for p in c]
    assert asked == det.prompts  # hỏi đủ mọi cụm từ của config, theo lượt
    cars = [d for d in dets if d.label == "car"]
    assert len(cars) == 1  # "car" và "van" trùng nhau -> một box
    assert cars[0].score == pytest.approx(calibrate(0.9, off), abs=1e-3)
    peds = [d for d in dets if d.label == "pedestrian"]
    assert len(peds) == 1 and peds[0].bbox[0] == 300.0  # box điểm gốc 0.35 < offset bị bỏ


def test_missing_weights_message(fake_sam3, tmp_path):
    from src.services.detectors import build_detector

    with pytest.raises(FileNotFoundError, match="SAM 3.1"):
        build_detector("yoloe", _config(str(tmp_path / "sam3.1_multiplex.pt")))


def test_ui_choice_and_cache_key(tmp_path):
    from src.services.detectors import DetectorEnsemble
    from src.services.ui_settings import FIELDS

    assert FIELDS["detection.yoloe.weights"]["choices"]["weights/sam3.1_multiplex.pt"] == "SAM 3.1"
    v2 = DetectorEnsemble(_config("weights/yoloe-26l-multidomain-1280.pt"), tmp_path, ["yoloe"])._cache_file("yoloe", "t")
    sam_cfg = _config("weights/sam3.1_multiplex.pt")
    sam = DetectorEnsemble(sam_cfg, tmp_path, ["yoloe"])._cache_file("yoloe", "t")
    assert v2 != sam
    sam_cfg.detection.sam3.score_offset = 0.2
    assert DetectorEnsemble(sam_cfg, tmp_path, ["yoloe"])._cache_file("yoloe", "t") != sam
