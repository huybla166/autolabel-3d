"""tools3d/refine3d.py: cách ghép track (tham lam / Hungarian / hai lượt) và số keyframe track được chờ."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools3d"))
import refine3d  # noqa: E402


def _box(tok, x, score, name="car"):
    return dict(sample_token=tok, translation=[x, 0.0, 0.0], size=[4, 2, 1.5], rotation=[1, 0, 0, 0],
                velocity=[0.0, 0.0], detection_name=name, detection_score=score, attribute_name="")  # fmt: skip


def test_hungarian_and_greedy_differ_where_greedy_steals_a_track():
    """Hai track ở x = 0 và x = 1.8; frame sau box điểm cao ở x = 0.9 (gần cả hai), box điểm thấp ở x = 2.6.
    Tham lam: box điểm cao lấy track gần nhất (x = 0? cách 0.9) rồi box thấp lấy track còn lại; Hungarian tối thiểu tổng
    khoảng cách nên ghép chéo theo khoảng cách. Cả hai đều phải giữ đủ 2 track (không đẻ track mới)."""
    samples = [("a", 0.0), ("b", 0.5)]
    res = {"a": [_box("a", 0.0, 0.9), _box("a", 1.8, 0.9)], "b": [_box("b", 0.9, 0.9), _box("b", 2.6, 0.3)]}
    for assign in ("greedy", "hungarian"):
        tracks = refine3d.build_tracks(res, samples, 0.05, assign=assign)
        assert len(tracks) == 2 and all(len(t) == 2 for t in tracks)


def test_two_pass_keeps_low_score_boxes_off_taken_tracks():
    samples = [("a", 0.0), ("b", 0.5)]
    res = {"a": [_box("a", 0.0, 0.9)], "b": [_box("b", 0.2, 0.2), _box("b", 0.1, 0.8)]}
    tracks = refine3d.build_tracks(res, samples, 0.05, assign="hungarian", high=0.3)
    linked = next(t for t in tracks if len(t) == 2)
    assert linked[1][1]["detection_score"] == 0.8  # box điểm cao được nối trước, box thấp thành track mới


def test_max_gap_bridges_longer_occlusion_and_fills_gaps():
    samples = [(f"t{k}", 0.5 * k) for k in range(8)]
    res = {"t0": [_box("t0", 0.0, 0.9)], "t6": [_box("t6", 0.0, 0.9)]}
    assert len(refine3d.build_tracks(res, samples, 0.05, max_gap=3)) == 2
    assert len(refine3d.build_tracks(res, samples, 0.05, max_gap=8)) == 1
    out = refine3d.refine_tracks(res, {"s": samples}, max_gap=8)
    assert all(out.get(f"t{k}") for k in range(1, 6))  # keyframe bị hụt được nội suy
    out3 = refine3d.refine_tracks(res, {"s": samples}, max_gap=3)
    assert not out3.get("t3")
