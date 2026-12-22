"""Xuất nhãn 3D đã duyệt theo định dạng Waymo Open Dataset v2 (bảng `lidar_box`, parquet), đọc được bằng pandas /
dask và thư viện v2 của Waymo (`waymo_open_dataset.v2`):

    training/lidar_box/<scene>.parquet   mỗi dòng một box, cột theo LiDARBoxComponent của Waymo:
        key.segment_context_name, key.frame_timestamp_micros, key.laser_object_id,
        [LiDARBoxComponent].box.center.{x,y,z}, .box.size.{x,y,z} (dài, rộng, cao), .box.heading,
        [LiDARBoxComponent].type (0 khác, 1 xe, 2 người đi bộ, 3 biển báo, 4 xe 2 bánh),
        .num_lidar_points_in_box, .num_top_lidar_points_in_box, .speed.{x,y,z}, .acceleration.{x,y,z},
        .difficulty_level.{detection,tracking}
        autolabel.label  tên lớp của AutoLabel (cột thêm, vì Waymo không có lớp cọc tiêu / rào chắn...)

Hệ toạ độ như hệ xe của Waymo: x trước, y trái, z lên, tâm box là tâm hình học, heading quay quanh z tính từ +x. Gốc toạ
độ đặt ở LiDAR (dữ liệu không có vị trí LiDAR trên xe, nên không dời được về tâm xe như Waymo).

Đã đối chiếu với file thật `validation/lidar_box/10203656353524179475_7625_000_7645_000.parquet` (Waymo v2.0.1, 15/10):
tên cột và kiểu dữ liệu khớp; file thật có thêm cột `index` = "<segment>;<timestamp>" (pandas ghi ra), difficulty_level
chỉ có giá trị 2 hoặc null (không có 1), type 3 (biển báo) ta không sinh. Hai điểm đầu đã làm theo; khác biệt còn lại là
gốc toạ độ (Waymo: tâm xe, ở đây: LiDAR).
"""

from __future__ import annotations

import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.models.schemas3d import Frame3DRecord, Object3D
from src.services.export_kitti import R_VELO_FROM_NUSC, _wrap
from src.services.store import WorkspaceStore

C = "[LiDARBoxComponent]"
WAYMO_TYPE = {"car": 1, "truck": 1, "bus": 1, "trailer": 1, "construction_vehicle": 1, "pedestrian": 2,
              "bicycle": 4, "motorcycle": 4}  # fmt: skip
LEVEL_2_MAX_POINTS = 5  # Waymo: box có <= 5 điểm LiDAR là khó mức 2


def _row(scene: str, ts: int, oid: str, o: Object3D, label: str) -> dict:
    center = R_VELO_FROM_NUSC @ np.asarray(o.box.center, float)
    w, length, h = o.box.size
    v = R_VELO_FROM_NUSC @ np.array([*o.box.velocity[:2], 0.0]) if o.box.velocity else np.zeros(3)
    pts = int(o.verify.lidar_points) if o.verify and o.verify.lidar_points is not None else 0
    level = 2 if pts <= LEVEL_2_MAX_POINTS else None  # như file thật: chỉ ghi mức 2, còn lại để trống
    return {
        "index": f"{scene};{int(ts)}",
        "key.segment_context_name": scene,
        "key.frame_timestamp_micros": int(ts),
        "key.laser_object_id": oid,
        f"{C}.box.center.x": float(center[0]),
        f"{C}.box.center.y": float(center[1]),
        f"{C}.box.center.z": float(center[2]),
        f"{C}.box.size.x": float(length),
        f"{C}.box.size.y": float(w),
        f"{C}.box.size.z": float(h),
        f"{C}.box.heading": float(_wrap(o.box.yaw - math.pi / 2)),  # hệ LiDAR nuScenes (x phải) -> x trước
        f"{C}.type": WAYMO_TYPE.get(label, 0),
        f"{C}.num_lidar_points_in_box": pts,
        f"{C}.num_top_lidar_points_in_box": pts,
        f"{C}.speed.x": float(v[0]),
        f"{C}.speed.y": float(v[1]),
        f"{C}.speed.z": 0.0,
        f"{C}.acceleration.x": 0.0,
        f"{C}.acceleration.y": 0.0,
        f"{C}.acceleration.z": 0.0,
        f"{C}.difficulty_level.detection": level,
        f"{C}.difficulty_level.tracking": level,
        "autolabel.label": label,
    }


def _schema():
    import pyarrow as pa

    f64, i8, i64 = pa.float64(), pa.int8(), pa.int64()
    fields = [("index", pa.string()), ("key.segment_context_name", pa.string()), ("key.frame_timestamp_micros", i64),
              ("key.laser_object_id", pa.string())]  # fmt: skip
    fields += [(f"{C}.box.{p}.{a}", f64) for p in ("center", "size") for a in "xyz"] + [(f"{C}.box.heading", f64)]
    fields += [(f"{C}.type", i8), (f"{C}.num_lidar_points_in_box", i64), (f"{C}.num_top_lidar_points_in_box", i64)]
    fields += [(f"{C}.{p}.{a}", f64) for p in ("speed", "acceleration") for a in "xyz"]
    fields += [(f"{C}.difficulty_level.detection", i8), (f"{C}.difficulty_level.tracking", i8), ("autolabel.label", pa.string())]
    return pa.schema(fields)


def export_waymo(store: WorkspaceStore, dataroot: Path, version: str, model: str, out_zip: Path,
                 include_pending: bool = False) -> dict:  # fmt: skip
    import pyarrow as pa
    import pyarrow.parquet as pq

    frames: list[Frame3DRecord] = [
        f for f in store.list_frames3d(model) if f.status == "approved" or (include_pending and f.status != "rejected")
    ]
    if not frames:
        raise ValueError("Chưa có keyframe 3D nào được duyệt" if not include_pending else "Chưa có frame 3D nào")
    sample_ts = {}
    sample_file = Path(dataroot) / version / "sample.json"
    if sample_file.exists():
        sample_ts = {s["token"]: s["timestamp"] for s in json.loads(sample_file.read_text(encoding="utf-8"))}
    by_scene: dict[str, list[dict]] = defaultdict(list)
    for f in frames:
        ts = sample_ts.get(f.sample_token, f.index * 500_000)  # không có bảng sample: 2 Hz theo thứ tự keyframe
        for o in f.objects:
            keep = o.review.status == "approved" or (include_pending and o.review.status == "pending")
            if not keep:
                continue
            # cùng track = cùng id qua các frame (như laser_object_id của Waymo); box người vẽ: id riêng
            oid = f"{f.scene}-t{o.track_id}" if o.track_id and o.source == "model" else f"{f.frame_id}-o{o.object_id}"
            by_scene[f.scene].append(_row(f.scene, ts, oid, o, o.review.final_label or o.label))
    schema = _schema()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_name(out_zip.name + ".part")
    n = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for scene, rows in sorted(by_scene.items()):
            rows.sort(key=lambda r: (r["key.frame_timestamp_micros"], r["key.laser_object_id"]))
            table = pa.Table.from_pylist(rows, schema=schema)
            sink = pa.BufferOutputStream()
            pq.write_table(table, sink)
            z.writestr(f"training/lidar_box/{scene}.parquet", sink.getvalue().to_pybytes())
            n += len(rows)
        z.writestr("README.txt", (
            "Waymo Open Dataset v2 (bảng lidar_box), xuất từ AutoLabel 3D.\n\n"
            "training/lidar_box/<scene>.parquet: mỗi dòng một box. Đọc: pandas.read_parquet(...).\n"
            "Hệ toạ độ như hệ xe Waymo: x trước, y trái, z lên; tâm box là tâm hình học; heading tính từ +x, ngược chiều\n"
            "kim đồng hồ. Gốc toạ độ ở LiDAR (không dời về tâm xe). size.x = dài, size.y = rộng, size.z = cao.\n"
            "type: 1 xe, 2 người đi bộ, 4 xe 2 bánh, 0 lớp khác (tên lớp ở cột autolabel.label).\n"
            "key.laser_object_id giữ nguyên qua các frame cho cùng một vật (track). difficulty_level: 2 khi box có\n"
            "<= 5 điểm LiDAR, còn lại để trống (như file gốc của Waymo). Cột index = <scene>;<timestamp> như pandas ghi.\n"
        ))
    tmp.replace(out_zip)
    return dict(file=out_zip.name, frames=len(frames), boxes=n, scenes=len(by_scene))
