"""Gom nhãn đã duyệt thành dataset YOLO cho vòng train lại: chỉ frame / object approved, box và lớp cuối của người,
bỏ lớp ngoài tập, chia giữ lại theo scene."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from src.models.schemas import FrameRecord, ImageInfo, LabelObject, ReviewState
from src.services.store import WorkspaceStore

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools2d"))
from retrain_from_review import collect, split_by_scene, write_split  # noqa: E402


def _frame(fid, scene, status, objects, path):
    return FrameRecord(frame_id=fid, sample_token=fid, scene=scene, index=0, camera="CAM", status=status,
                       image=ImageInfo(sd_token=fid, path=path, timestamp=0, width=100, height=50),
                       intrinsic=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], objects=objects)  # fmt: skip


def _obj(oid, bbox, label, status="approved", final_bbox=None, final_label=None):
    return LabelObject(object_id=oid, bbox=bbox, label=label, score=0.9,
                       review=ReviewState(status=status, final_bbox=final_bbox or bbox, final_label=final_label or label))  # fmt: skip


def test_collect_and_split(tmp_path):
    import cv2

    pd = tmp_path / "proj"
    ws = pd / "workspace"
    (ws / "frames").mkdir(parents=True)
    (ws / "img").mkdir()
    for n in ("a", "b", "c"):
        cv2.imwrite(str(ws / "img" / f"{n}.jpg"), np.zeros((50, 100, 3), np.uint8))
    store = WorkspaceStore(ws)
    store.save_frame(_frame("f1", "s1", "approved", [
        _obj("1", [10, 10, 30, 30], "car"),
        _obj("2", [40, 10, 60, 30], "truck", final_label="bus"),  # người đổi lớp
        _obj("3", [0, 0, 20, 20], "car", status="deleted"),  # người xoá
        _obj("4", [5, 5, 25, 25], "xe_ba_gac"),  # lớp thêm, bỏ qua
        _obj("5", [10, 10, 11, 11], "car"),  # quá nhỏ
    ], "@workspace/img/a.jpg"))
    store.save_frame(_frame("f2", "s2", "approved", [_obj("6", [10, 10, 30, 30], "pedestrian", final_bbox=[12, 10, 32, 30])], "@workspace/img/b.jpg"))
    store.save_frame(_frame("f3", "s2", "auto", [_obj("7", [10, 10, 30, 30], "car")], "@workspace/img/c.jpg"))
    rows, skipped = collect([pd])
    assert len(rows) == 2 and skipped["lớp ngoài tập: xe_ba_gac"] == 1 and skipped["box quá nhỏ"] == 1
    r1 = next(r for r in rows if r["scene"].endswith("s1"))
    assert sorted(b[0] for b in r1["boxes"]) == [0, 2]  # car, bus (đổi lớp)
    r2 = next(r for r in rows if r["scene"].endswith("s2"))
    assert r2["boxes"] == [[5, 12, 10, 32, 30]]  # box cuối của người
    train, hold = split_by_scene(rows, 0.5)
    assert len(train) == 1 and len(hold) == 1 and train[0]["scene"] != hold[0]["scene"]
    run = tmp_path / "run"
    write_split(run, "train", train)
    labs = list((run / "labels" / "train").glob("*.txt"))
    imgs = list((run / "images" / "train").glob("*.jpg"))
    assert len(labs) == 1 and len(imgs) == 1
    line = labs[0].read_text().strip().split("\n")[0].split()
    assert len(line) == 5 and 0 <= float(line[1]) <= 1
