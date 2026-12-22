"""YOLOE fine-tune (tập lớp đóng) + lớp người dùng thêm: tự chạy thêm YOLOE gốc open-vocab cho riêng lớp thêm, nối
kết quả; khoá cache đổi theo lớp thêm; không có lớp thêm thì không nạp mô hình thứ hai."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from src.models.qa_config import ClassSpec, load_autolabel_config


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


class FakeYOLOE:
    """Giả YOLOE của Ultralytics: trọng số fine-tune có .names 10 lớp; trọng số gốc không có tên lớp cố định."""

    created: list[str] = []

    def __init__(self, weights):
        FakeYOLOE.created.append(weights)
        self.weights = weights
        fine = "multidomain" in weights or "nuimages" in weights
        self.names = {0: "car", 1: "truck", 2: "bus", 3: "trailer", 4: "construction vehicle", 5: "pedestrian",
                      6: "bicycle", 7: "motorcycle", 8: "traffic cone", 9: "barrier"} if fine else {}  # fmt: skip
        self.classes = None

    def get_text_pe(self, prompts):
        return prompts

    def set_classes(self, prompts, pe):
        self.classes = list(prompts)

    def predict(self, sources, **kw):
        out = []
        for _ in sources:
            if self.names:  # bản fine-tune: một xe
                out.append(_Result([(10, 10, 50, 50, 0.9, 0)]))
            else:  # bản gốc: một box cho prompt đầu tiên của lớp thêm
                out.append(_Result([(100, 100, 140, 160, 0.6, 0)]))
        return out


@pytest.fixture
def fake_ultralytics(monkeypatch):
    mod = types.ModuleType("ultralytics")
    mod.YOLOE = FakeYOLOE
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    monkeypatch.setattr("src.services.detectors.yoloe.pick_device", lambda: "cpu")
    FakeYOLOE.created = []
    return mod


def _config(extra: bool):
    cfg = load_autolabel_config("configs/autolabel.yaml")
    cfg.detection.yoloe.weights = "weights/yoloe-26l-multidomain-1280.pt"
    if extra:
        cfg.classes["xe_ba_gac"] = ClassSpec(prompts=["three-wheeled cargo motorbike", "xe ba gác"],
                                             height_m=(0.05, 30.0), aspect_wh=(0.05, 20.0))  # fmt: skip
    return cfg


def test_extra_classes_get_open_vocab_boxes(fake_ultralytics, tmp_path):
    from src.services.detectors.yoloe import YoloeDetector

    det = YoloeDetector(_config(extra=True))
    assert det.fixed_labels is not None and det.extra_classes(det.config) == ["xe_ba_gac"]
    assert det.extra_prompts == ["three-wheeled cargo motorbike", "xe ba gác"]
    assert FakeYOLOE.created == ["weights/yoloe-26l-multidomain-1280.pt", "yoloe-26l-seg.pt"]
    assert det.extra_model.classes == det.extra_prompts
    img = tmp_path / "a.jpg"
    img.write_bytes(b"")
    dets = det.detect([img])[0]
    labels = sorted(d.label for d in dets)
    assert labels == ["car", "xe_ba_gac"]
    assert next(d for d in dets if d.label == "xe_ba_gac").bbox == [100.0, 100.0, 140.0, 160.0]
    assert "-ov" in det.version


def test_no_extra_classes_loads_one_model(fake_ultralytics, tmp_path):
    from src.services.detectors.yoloe import YoloeDetector

    det = YoloeDetector(_config(extra=False))
    assert det.extra_model is None and det.extra_prompts == []
    assert FakeYOLOE.created == ["weights/yoloe-26l-multidomain-1280.pt"]
    img = tmp_path / "a.jpg"
    img.write_bytes(b"")
    assert [d.label for d in det.detect([img])[0]] == ["car"]
    assert "-ov" not in det.version


def test_extra_open_vocab_can_be_turned_off(fake_ultralytics):
    from src.services.detectors.yoloe import YoloeDetector

    cfg = _config(extra=True)
    cfg.detection.yoloe.extra_open_vocab = False
    det = YoloeDetector(cfg)
    assert det.extra_model is None and det.extra_classes(cfg) == ["xe_ba_gac"]
    assert FakeYOLOE.created == ["weights/yoloe-26l-multidomain-1280.pt"]


def test_cache_key_unchanged_at_default_settings(tmp_path):
    """Thêm hai trường config mới không được làm vô hiệu cache detection đã có của mọi dự án."""
    from src.services.detectors import DetectorEnsemble

    cfg = load_autolabel_config("configs/autolabel.yaml")
    ens = DetectorEnsemble(cfg, tmp_path)
    dump = cfg.detection.yoloe.model_dump()
    dump.pop("tta_flip", None)
    dump.pop("masks", None)
    dump.pop("extra_open_vocab", None)
    dump.pop("open_vocab_weights", None)
    import hashlib
    import json

    raw = json.dumps([dump, cfg.prompt_to_class(), cfg.detection.score_threshold])
    expect = f"yoloe-{hashlib.sha1(raw.encode()).hexdigest()[:10]}"
    assert ens._cache_file("yoloe", "t").parent.name == expect
    cfg2 = cfg.model_copy(deep=True)
    cfg2.detection.yoloe.extra_open_vocab = False
    assert DetectorEnsemble(cfg2, tmp_path)._cache_file("yoloe", "t").parent.name != expect
