"""Xuất nhãn 3D của dự án thành dataset nuScenes: bảng sample_annotation + instance đúng chuẩn nuScenes (hệ toàn cục),
kèm các bảng còn lại của dữ liệu. Đóng thành một file zip; chép thư mục bảng đè lên bảng của dữ liệu gốc (cùng samples/,
sweeps/) là đọc được bằng nuscenes-devkit / MMDetection3D.

- Chỉ lấy keyframe đã approve (mặc định) hoặc cả nhãn chưa duyệt (include_pending=True), bỏ box đã xoá.
- Box cùng track (tinh chỉnh theo track khi dự đoán) thành cùng một instance; box người vẽ thêm là instance riêng.
- visibility_token theo độ bị che đo được khi kiểm chứng bằng camera; attribute theo vận tốc (đứng yên / di chuyển).
- Lớp người dùng thêm (không có trong taxonomy nuScenes) thành category "custom.<tên>" thêm vào category.json.
"""

from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.models.schemas3d import Frame3DRecord, Object3D
from src.services.ingest.nusc_writer import quat_from_matrix
from src.services.store import WorkspaceStore

# lớp nội bộ -> category nuScenes (chọn category phổ biến nhất của lớp)
CLASS_TO_CATEGORY = {
    "car": "vehicle.car", "truck": "vehicle.truck", "bus": "vehicle.bus.rigid", "trailer": "vehicle.trailer",
    "construction_vehicle": "vehicle.construction", "pedestrian": "human.pedestrian.adult",
    "motorcycle": "vehicle.motorcycle", "bicycle": "vehicle.bicycle", "traffic_cone": "movable_object.trafficcone",
    "barrier": "movable_object.barrier",
}  # fmt: skip


def _global_box(f: Frame3DRecord, o: Object3D) -> tuple[list, list, list, list]:
    g = np.asarray(f.global_from_lidar)
    c = g[:3, :3] @ np.asarray(o.box.center) + g[:3, 3]
    yaw = o.box.yaw
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    v = g[:3, :3] @ np.array([*o.box.velocity, 0.0])
    return (
        c.round(3).tolist(),
        [round(float(s), 3) for s in o.box.size],
        quat_from_matrix(g[:3, :3] @ rz),
        v[:2].round(3).tolist(),
    )


VEHICLES = {"car", "truck", "bus", "trailer", "construction_vehicle"}
MOVING_MPS = 0.5  # nhanh hơn: "đang di chuyển"


def _attribute(label: str, vel: list) -> str | None:
    """Thuộc tính nuScenes suy từ vận tốc (nuScenes đòi attribute cho xe, người, xe 2 bánh)."""
    moving = float(np.hypot(*vel[:2])) > MOVING_MPS if vel else False
    if label in VEHICLES:
        return "vehicle.moving" if moving else "vehicle.parked"
    if label == "pedestrian":
        return "pedestrian.moving" if moving else "pedestrian.standing"
    if label in ("bicycle", "motorcycle"):
        return "cycle.with_rider" if moving else "cycle.without_rider"
    return None


def _visibility(o: Object3D) -> str:
    """Token bảng visibility (1: 0-40 %, 2: 40-60 %, 3: 60-80 %, 4: 80-100 %) từ độ bị che camera đo khi kiểm chứng."""
    occ = o.verify.occlusion if o.verify else None
    if occ is None:
        return "4"
    vis = 1.0 - float(occ)
    return "1" if vis < 0.4 else "2" if vis < 0.6 else "3" if vis < 0.8 else "4"


def export_nuscenes(store: WorkspaceStore, dataroot: Path, version: str, model: str, out_zip: Path,
                    include_pending: bool = False) -> dict:  # fmt: skip
    table_dir = Path(dataroot) / version
    category_rows = json.loads((table_dir / "category.json").read_text(encoding="utf-8"))
    categories = {c["name"]: c["token"] for c in category_rows}
    attr_path = table_dir / "attribute.json"
    attributes = {a["name"]: a["token"] for a in json.loads(attr_path.read_text(encoding="utf-8"))} if attr_path.exists() else {}
    sample_ts = {
        s["token"]: s["timestamp"] for s in json.loads((table_dir / "sample.json").read_text(encoding="utf-8"))
    }
    # frame reviewer đã trả lại (rejected) không bao giờ được xuất, kể cả khi lấy cả nhãn chưa duyệt
    frames = [
        f for f in store.list_frames3d(model) if f.status == "approved" or (include_pending and f.status != "rejected")
    ]
    if not frames:
        raise ValueError("Chưa có keyframe 3D nào được duyệt" if not include_pending else "Chưa có frame 3D nào")

    anns: list[dict] = []
    by_instance: dict[str, list[dict]] = defaultdict(list)
    for f in sorted(frames, key=lambda f: sample_ts.get(f.sample_token, 0)):
        for o in f.objects:
            keep = o.review.status == "approved" or (include_pending and o.review.status == "pending")
            if not keep:
                continue
            label = o.review.final_label or o.label
            cat_name = CLASS_TO_CATEGORY.get(label, f"custom.{label}")
            if cat_name not in categories:  # lớp người dùng thêm: thêm category mới
                categories[cat_name] = uuid.uuid4().hex
                category_rows.append(dict(token=categories[cat_name], name=cat_name, description="Lớp thêm trong AutoLabel."))
            cat = categories[cat_name]
            tr, size, rot, vel = _global_box(f, o)
            attr = _attribute(label, vel)
            inst_key = (
                f"{f.scene}/t{o.track_id}" if o.track_id and o.source == "model" else f"{f.frame_id}/o{o.object_id}"
            )
            ann = dict(
                token=uuid.uuid4().hex, sample_token=f.sample_token, instance_token="", visibility_token=_visibility(o),
                attribute_tokens=[attributes[attr]] if attr in attributes else [], translation=tr, size=size, rotation=rot,
                prev="", next="",
                num_lidar_pts=int(o.verify.lidar_points) if o.verify else 0, num_radar_pts=0,
            )  # fmt: skip
            anns.append(ann)
            by_instance[inst_key].append((ann, cat))
    instances = []
    for items in by_instance.values():
        tok = uuid.uuid4().hex
        for i, (ann, _) in enumerate(items):
            ann["instance_token"] = tok
            ann["prev"] = items[i - 1][0]["token"] if i else ""
            ann["next"] = items[i + 1][0]["token"] if i + 1 < len(items) else ""
        instances.append(dict(token=tok, category_token=items[0][1], nbr_annotations=len(items),
                              first_annotation_token=items[0][0]["token"], last_annotation_token=items[-1][0]["token"]))  # fmt: skip

    stage = out_zip.with_suffix("")
    if stage.exists():
        shutil.rmtree(stage)
    tdir = stage / version
    tdir.mkdir(parents=True)
    for t in table_dir.glob("*.json"):  # chỉ các bảng chuẩn (không chép file phụ như *.original.json)
        if "." not in t.stem:
            shutil.copy2(t, tdir / t.name)
    (tdir / "sample_annotation.json").write_text(json.dumps(anns), encoding="utf-8")
    (tdir / "instance.json").write_text(json.dumps(instances), encoding="utf-8")
    (tdir / "category.json").write_text(json.dumps(category_rows, ensure_ascii=False), encoding="utf-8")
    (stage / "README.txt").write_text(
        f"nuScenes ({version}), xuất từ AutoLabel 3D.\n\n"
        f"{version}/ là bộ bảng nuScenes đầy đủ; sample_annotation.json + instance.json là nhãn 3D đã duyệt.\n"
        f"Chép thư mục {version}/ vào thư mục dữ liệu gốc (cạnh samples/ và sweeps/), rồi:\n"
        f"    NuScenes(version='{version}', dataroot=<thư mục dữ liệu>)\n\n"
        "visibility_token: theo độ bị che đo bằng camera (không đo được: 4 = 80-100 %).\n"
        "attribute: suy từ vận tốc (> 0.5 m/s là đang di chuyển).\n"
        "Lớp thêm trong AutoLabel có category custom.<tên>.\n",
        encoding="utf-8",
    )
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in stage.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(stage))
    shutil.rmtree(stage)
    return dict(file=out_zip.name, frames=len(frames), annotations=len(anns), instances=len(instances))
