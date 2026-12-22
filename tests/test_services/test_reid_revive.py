"""Nhận lại vật đã mất dấu bằng ngoại hình (propagation.reid_revive): track dừng vì mất dấu sống lại với cùng
track_id khi một detection cùng lớp, ngoại hình gần, ở gần chỗ thấy cuối xuất hiện; quá hạn chờ thì không."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.qa_config import load_autolabel_config
from src.models.schemas import Detection
from src.services import propagation
from src.services.propagation import Track, Tracker
from src.services.sequence import TimelineImage


class _App:
    """Ngoại hình giả: 'đỏ' khi x1 < 500, 'xanh' khi x1 >= 500."""

    embedder = object()

    def features(self, path, boxes):
        return [np.array([1.0, 0.0]) if b[0] < 500 else np.array([0.0, 1.0]) for b in boxes]


@pytest.fixture
def config():
    return load_autolabel_config("configs/autolabel.yaml")


def _cfg(config, revive=True):
    c = config.propagation.model_copy(deep=True)
    c.association, c.flow, c.botsort_gmc = "botsort", "off", False
    c.max_coast_images, c.reid_revive, c.reid_revive_max_lost = 2, revive, 10
    c.reid_revive_thresh, c.reid_revive_radius = 0.3, 2.0
    return c


def _track():
    return Track(track_id="k:1", label="car", box=np.array([100.0, 100.0, 200.0, 160.0]), kind="keep",
                 keyframe_id="k", keyframe_object_id="1", last_t=0)  # fmt: skip


def _lose(tr, n, t0=100_000):
    """n ảnh có detection nhưng không có box nào gần track -> track dừng vì mất dấu."""
    far = [Detection(bbox=[1200.0, 700.0, 1300.0, 760.0], label="truck", score=0.9)]
    for i in range(n):
        tr.step(TimelineImage(sd_token=f"l{i}", timestamp=t0 + i * 80_000, path=f"l{i}.jpg"), far)


def test_revive_same_appearance_nearby(config):
    propagation.REVIVE_STATS.update(queued=0, revived=0)
    t = _track()
    tr = Tracker([t], _cfg(config), 1600, 900, None, "key.jpg", appearance=_App())
    tr.step(TimelineImage(sd_token="a", timestamp=50_000, path="a.jpg"),
            [Detection(bbox=[102.0, 100.0, 202.0, 160.0], label="car", score=0.9)])  # khớp một lần để có quan sát
    _lose(tr, 3)
    assert not t.alive and t.stop_reason.startswith("Mất dấu") and propagation.REVIVE_STATS["queued"] == 1
    # Vật hiện lại: cùng lớp, 'đỏ', cách chỗ cũ 120 px (< 2 x cạnh dài 100 px)
    back = Detection(bbox=[220.0, 100.0, 320.0, 160.0], label="car", score=0.9)
    tr.step(TimelineImage(sd_token="b", timestamp=500_000, path="b.jpg"), [back])
    assert t.alive and t.revived == 1 and t.last_match is back and t.track_id == "k:1"
    assert propagation.REVIVE_STATS["revived"] == 1 and tr.revived == 1
    assert tr.alive == [t]


def test_no_revive_when_appearance_differs_or_too_far(config):
    t = _track()
    tr = Tracker([t], _cfg(config), 1600, 900, None, "key.jpg", appearance=_App())
    _lose(tr, 3)
    assert not t.alive
    # 'xanh' (x1 >= 500) ở gần: ngoại hình khác -> không nhận
    tr.step(TimelineImage(sd_token="b", timestamp=500_000, path="b.jpg"),
            [Detection(bbox=[520.0, 100.0, 620.0, 160.0], label="car", score=0.9)])
    assert not t.alive
    # 'đỏ' nhưng cách 400 px (> 2 x 100) -> không nhận
    tr.step(TimelineImage(sd_token="c", timestamp=580_000, path="c.jpg"),
            [Detection(bbox=[100.0, 600.0, 200.0, 660.0], label="car", score=0.9)])
    assert not t.alive


def test_no_revive_after_window_or_when_off(config):
    t = _track()
    cfg = _cfg(config)
    cfg.reid_revive_max_lost = 2
    tr = Tracker([t], cfg, 1600, 900, None, "key.jpg", appearance=_App())
    _lose(tr, 3)
    _lose(tr, 3, t0=400_000)  # thêm 3 ảnh chờ > 2 -> ra khỏi hàng chờ
    tr.step(TimelineImage(sd_token="b", timestamp=900_000, path="b.jpg"),
            [Detection(bbox=[120.0, 100.0, 220.0, 160.0], label="car", score=0.9)])
    assert not t.alive
    t2 = _track()
    tr2 = Tracker([t2], _cfg(config, revive=False), 1600, 900, None, "key.jpg", appearance=_App())
    _lose(tr2, 3)
    tr2.step(TimelineImage(sd_token="b", timestamp=500_000, path="b.jpg"),
             [Detection(bbox=[120.0, 100.0, 220.0, 160.0], label="car", score=0.9)])
    assert not t2.alive and not tr2.revive_on


def test_revive_disabled_with_dam4sam_predictor(config):
    class P:
        def start(self, tid, path, box):
            pass

        def predict(self, tid, path):
            return None

        def stop(self, tid):
            pass

    cfg = _cfg(config)
    cfg.flow = "dam4sam"
    tr = Tracker([_track()], cfg, 1600, 900, None, "key.jpg", appearance=_App(), predictor=P())
    assert not tr.revive_on
