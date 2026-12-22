"""QA cuối bằng VLM (src/services/vlm_qa.py) với VLM giả: cờ đèn chói, đọc câu trả lời, đề xuất box, kiểm lớp."""

import cv2
import numpy as np
import pytest

from src.models.schemas import Detection, ImageInfo
from src.services import review, vlm_qa
from src.services.pipeline import label_keyframe
from tests.conftest import make_frame, make_object

W, H = 1280, 720
LAMP = (900, 400)  # đèn pha không có box (56% chiều cao ảnh)
CAR_LAMP = (200, 380)  # đèn nằm trong box xe đã có


class FakeVLM:
    name = "fake-vl"

    def __init__(self, find='[{"bbox_2d": [400, 380, 600, 900], "label": "motorbike"}]', cls="motorcycle"):
        self.find, self.cls, self.calls = find, cls, []

    def ask(self, image, prompt, max_new_tokens):
        self.calls.append((image.shape, prompt == vlm_qa.FIND_PROMPT))
        return self.find if prompt == vlm_qa.FIND_PROMPT else self.cls


def night_image() -> np.ndarray:
    img = np.full((H, W, 3), 20, np.uint8)
    for c in (LAMP, CAR_LAMP):
        cv2.circle(img, c, 9, (255, 255, 255), -1)
    return img


def test_glare_flags_skip_covered_lamps_and_merge_pairs(config):
    cfg = config.qa.vlm
    img = night_image()
    cv2.circle(img, (LAMP[0] + 30, LAMP[1]), 9, (255, 255, 255), -1)  # đèn thứ hai cùng xe
    cv2.circle(img, (640, 100), 9, (255, 255, 255), -1)  # đèn đường: ngoài dải chiều cao
    blobs = vlm_qa.bright_blobs(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cfg)
    assert len(blobs) == 3
    flags = vlm_qa.glare_flags(blobs, [[150, 330, 260, 450]], cfg)
    assert len(flags) == 1 and flags[0][0] <= LAMP[0] <= flags[0][2] + 40


def test_parse_boxes_maps_relative_coords_and_labels():
    classes = {"car", "motorcycle", "bus", "pedestrian"}
    region = [100, 200, 300, 400]  # vùng cắt 200 x 200
    text = 'Here: [{"bbox_2d": [0, 0, 500, 1000], "label": "scooter"}, {"bbox_2d": [10, 10, 5, 20], "label": "car"},' \
           ' {"bbox_2d": [0, 0, 100, 100], "label": "street lamp"}]'  # fmt: skip
    assert vlm_qa.parse_boxes(text, region, classes) == [([100.0, 200.0, 200.0, 400.0], "motorcycle")]
    assert vlm_qa.parse_boxes("[]", region, classes) == []
    assert vlm_qa.parse_boxes("no vehicle", region, classes) == []
    # JSON hỏng giữa chừng (hết token): vẫn lấy được các box đầy đủ
    broken = '[{"bbox_2d": [0, 0, 500, 500], "label": "bus"}, {"bbox_2d": [1, 2'
    assert vlm_qa.parse_boxes(broken + "]", region, classes) == [([100.0, 200.0, 200.0, 300.0], "bus")]
    assert vlm_qa.to_class("Motorcycle.", classes) == "motorcycle"
    assert vlm_qa.to_class("none", classes) is None and vlm_qa.to_class("bicycle", classes) is None


def test_drop_repeats_removes_generation_loops():
    row = [([x, 300, x + 40, 360], "bus") for x in range(0, 400, 50)]
    keep = ([500, 300, 560, 420], "motorcycle")
    assert vlm_qa.drop_repeats([*row, keep, ([502, 301, 560, 420], "motorcycle"), ([0, 0, 20, 10], "car")], 30) == [keep]


def test_review_frame_proposes_box_and_checks_class(config):
    config.qa.vlm.classify = True
    objects = [
        make_object("1", [150, 330, 260, 450], label="car", score=0.9),  # chứa đèn -> kiểm lớp
        make_object("2", [600, 300, 700, 380], label="car", score=0.35),  # score thấp -> kiểm lớp
        make_object("3", [20, 300, 120, 380], label="car", score=0.95),  # rõ, không đèn -> không hỏi
    ]
    fake = FakeVLM()
    out = vlm_qa.review_frame(night_image(), objects, config, fake)

    assert sum(p for _, p in fake.calls) == 1 and len(fake.calls) == 3  # 1 cờ + 2 box đáng ngờ
    prop = next(o for o in out if o.source == "vlm")
    assert prop.object_id == "v1" and prop.label == "motorcycle" and prop.qa.level == "high"
    assert [i.code for i in prop.qa.issues] == [vlm_qa.PROPOSED] and prop.qa.issues[0].group == "vlm"
    x1, y1, x2, y2 = prop.bbox
    assert x1 < LAMP[0] < x2 and y1 < LAMP[1] < y2 and prop.vlm.kind == "proposed" and prop.vlm.glare
    by_id = {o.object_id: o for o in out}
    for oid in ("1", "2"):
        o = by_id[oid]
        assert o.label == "car" and o.review.status == "pending"  # không tự đổi nhãn
        assert o.vlm.label == "motorcycle" and o.qa.level == "high"
        assert any(i.code == vlm_qa.MISMATCH and "motorcycle" in i.message for i in o.qa.issues)
    assert by_id["3"].vlm is None and by_id["3"].qa.level == "low"
    assert objects[0].vlm is None  # object đầu vào không bị sửa tại chỗ


def test_review_frame_same_class_no_issue_and_budget(config):
    config.qa.vlm.classify = True
    objects = [make_object("1", [600, 300, 700, 380], label="car", score=0.35)]
    out = vlm_qa.review_frame(night_image(), objects, config, FakeVLM(find="[]", cls="car"))
    assert out[0].vlm.label == "car" and out[0].qa.level == "low" and len(out) == 1

    config.qa.vlm.max_calls_per_frame = 0
    fake = FakeVLM()
    assert len(vlm_qa.review_frame(night_image(), objects, config, fake)) == 1 and fake.calls == []


def test_class_check_off_by_default(config):
    objects = [make_object("1", [600, 300, 700, 380], label="car", score=0.35)]
    fake = FakeVLM(find="[]")
    out = vlm_qa.review_frame(night_image(), objects, config, fake)
    assert all(is_find for _, is_find in fake.calls) and out[0].vlm is None and out[0].qa.level == "low"


def test_proposal_overlapping_existing_box_is_dropped(config):
    # VLM trả về box trùng xe đã có (box có score < glare_cover_score nên đèn vẫn tạo cờ)
    objects = [make_object("1", [875, 370, 925, 485], label="motorcycle", score=0.2)]
    out = vlm_qa.review_frame(night_image(), objects, config, FakeVLM(cls="motorcycle"))
    props = [o for o in out if o.source == "vlm"]
    assert len(props) == 1 and props[0].bbox[2] < 400  # chỉ còn đề xuất ở đèn kia (CAR_LAMP), không trùng box "1"


def test_reapply_keeps_mismatch_after_requalify(config):
    o = make_object("1", [0, 0, 50, 50], label="car", score=0.4)
    o.vlm = vlm_qa.VLMCheck(model="m", kind="classified", label="bus")
    vlm_qa.reapply(o, config)
    vlm_qa.reapply(o, config)  # gọi lại không nhân đôi issue
    assert [i.code for i in o.qa.issues] == [vlm_qa.MISMATCH] and o.qa.level == "high"


def test_run_on_keyframe_never_breaks_labeling(config, tmp_path):
    objects = [make_object("1", [0, 0, 50, 50])]
    assert vlm_qa.run_on_keyframe(objects, tmp_path / "missing.jpg", config) is objects
    cv2.imwrite(str(tmp_path / "k.jpg"), night_image())

    def broken(cfg):
        raise RuntimeError("CUDA out of memory")

    assert vlm_qa.run_on_keyframe(objects, tmp_path / "k.jpg", config, broken) is objects


class FakeEnsemble:
    names = ["fake"]

    def detect_batch(self, images):
        return [[Detection(bbox=[150, 330, 260, 450], label="car", score=0.9)]]


@pytest.mark.parametrize("enabled", [False, True])
def test_label_keyframe_runs_vlm_only_when_enabled(config, tmp_path, monkeypatch, enabled):
    cv2.imwrite(str(tmp_path / "k.jpg"), night_image())
    fake = FakeVLM(cls="car")
    monkeypatch.setattr(vlm_qa, "get_asker", lambda cfg: fake)
    config.qa.vlm.enabled = enabled
    rec = label_keyframe(FakeEnsemble(), config, frame_id="v_000", sample_token="t", scene="v", index=0,
                         camera="CAM_FRONT", image=ImageInfo(sd_token="s", path="k.jpg", timestamp=0, width=W, height=H),
                         sweeps={}, image_file=lambda p: tmp_path / p, intrinsic=[[1000, 0, 640], [0, 1000, 360],
                                                                                   [0, 0, 1]])  # fmt: skip
    sources = [o.source for o in rec.objects]
    if not enabled:
        assert sources == ["model"] and fake.calls == [] and "vlm" not in rec.autolabel_timing
    else:
        assert sources[0] == "vlm" and "model" in sources and rec.frame_risk >= config.qa.risk.levels.high
        assert "vlm" in rec.autolabel_timing


def test_metrics_count_vlm_proposals_separately():
    a = make_object("v1", [0, 0, 10, 10], source="vlm", level="high", risk=0.6)
    a.review.status = "approved"
    b = make_object("v2", [0, 0, 10, 10], source="vlm", level="high", risk=0.6)
    b.review.status = "deleted"
    m = review.compute_metrics([make_frame(objects=[a, b])])
    assert m["vlm_proposals"] == {"proposed": 2, "accepted": 1, "rejected": 1} and m["model_objects_reviewed"] == 0


def test_vlm_setting_is_off_by_default_and_toggleable(config):
    from src.services import ui_settings

    f = {x["path"]: x for x in ui_settings.describe(config, {})}["qa.vlm.enabled"]
    assert f["value"] is False and f["applies"] == "relabel"
    assert ui_settings.apply(config, ui_settings.validate({"qa.vlm.enabled": True})).qa.vlm.enabled
    with pytest.raises(ValueError):
        ui_settings.validate({"qa.vlm.enabled": "yes"})
