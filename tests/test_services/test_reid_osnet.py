"""OSNet làm đặc trưng ngoại hình cho BoT-SORT: dựng mạng, nạp checkpoint kiểu torchreid, nhúng crop, và
Appearance / make_appearance chọn đúng nhánh."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.services import botsort  # noqa: E402
from src.services.reid_osnet import OsnetEmbedder, build_osnet, load_osnet, variant_from_name  # noqa: E402


def _save_ckpt(path, variant="osnet_x0_25", wrapped=True):
    model = build_osnet(variant, num_classes=7)
    state = model.state_dict()
    torch.save({"state_dict": state, "epoch": 1} if wrapped else state, path)
    return model


def test_variant_from_name():
    assert variant_from_name("weights/osnet_x1_0_msmt17.pt") == "osnet_x1_0"
    assert variant_from_name("osnet_x0_25_msmt17.pt") == "osnet_x0_25"
    with pytest.raises(ValueError):
        variant_from_name("resnet50_msmt17.pt")


def test_load_checkpoint_wrapped_and_bare(tmp_path):
    p1, p2 = tmp_path / "osnet_x0_25_a.pt", tmp_path / "osnet_x0_25_b.pt"
    m1 = _save_ckpt(p1, wrapped=True)
    _save_ckpt(p2, wrapped=False)
    loaded = load_osnet(p1)
    assert not loaded.training
    a = m1.state_dict()["conv1.conv.weight"]
    assert torch.equal(loaded.state_dict()["conv1.conv.weight"], a)
    load_osnet(p2)


def test_embed_shapes_and_none(tmp_path):
    p = tmp_path / "osnet_x0_25_t.pt"
    _save_ckpt(p)
    emb = OsnetEmbedder(p, device="cpu", batch=2)
    crops = [np.random.randint(0, 255, (40, 20, 3), np.uint8), None, np.zeros((1, 5, 3), np.uint8),
             np.random.randint(0, 255, (90, 60, 3), np.uint8), np.random.randint(0, 255, (30, 30, 3), np.uint8)]
    out = emb.embed(crops)
    assert len(out) == 5 and out[1] is None and out[2] is None
    for f in (out[0], out[3], out[4]):
        assert f.shape == (512,) and abs(np.linalg.norm(f) - 1) < 1e-4
    # Cùng crop -> cùng đặc trưng; khoảng cách cosine dùng được với botsort.cosine_distance
    again = emb.embed([crops[0]])[0]
    assert np.allclose(again, out[0], atol=1e-5)
    d = botsort.cosine_distance([out[0]], [again, out[3]])
    assert d[0, 0] < 1e-4 and 0 <= d[0, 1] <= 2


def test_make_appearance_falls_back_without_weights(tmp_path):
    class Cfg:
        botsort_reid = "osnet"
        botsort_reid_weights = "weights/khong_co.pt"
        flow_scale = 0.5
        botsort_appearance = 0.3
        botsort_osnet_appearance = 0.4

    app = botsort.make_appearance(lambda p: tmp_path / p, Cfg(), tmp_path)
    assert app.embedder is None and app.scale == 0.5
    assert botsort.appearance_thresh(Cfg(), app) == 0.3


def test_make_appearance_uses_osnet(tmp_path):
    p = tmp_path / "weights" / "osnet_x0_25_msmt17.pt"
    p.parent.mkdir()
    _save_ckpt(p)
    import cv2

    img = np.random.randint(0, 255, (120, 160, 3), np.uint8)
    cv2.imwrite(str(tmp_path / "a.jpg"), img)

    class Cfg:
        botsort_reid = "osnet"
        botsort_reid_weights = "weights/osnet_x0_25_msmt17.pt"
        flow_scale = 0.5
        botsort_appearance = 0.3
        botsort_osnet_appearance = 0.4

    app = botsort.make_appearance(lambda q: tmp_path / q, Cfg(), tmp_path)
    assert app.embedder is not None and app.scale == 1.0
    feats = app.features("a.jpg", [[10, 10, 60, 100], [0, 0, 1, 1]])
    assert feats[0].shape == (512,) and feats[1] is None
    assert botsort.appearance_thresh(Cfg(), app) == 0.4
