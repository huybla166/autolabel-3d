"""tools3d/run3d.py: chọn mô hình cho bước Dự đoán 3D và đổi layout trọng số BEVFusion (không cần mmdet3d / GPU)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def run3d():
    spec = importlib.util.spec_from_file_location("run3d", ROOT / "tools3d" / "run3d.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_predict_uses_bevfusion_only_with_full_camera_rig(run3d):
    old4 = ["centerpoint_voxel", "centerpoint_pillar", "ssn", "pointpillars"]
    # Tự chọn: BEVFusion khi đủ camera, dự phòng lần lượt TransFusion-L rồi 4 mô hình cũ
    assert run3d.predict_plan(None, cameras_ok=True) == [["bevfusion"], ["transfusion_l"], old4]
    assert run3d.predict_plan(None, cameras_ok=False) == [["transfusion_l"], old4]
    assert run3d.predict_plan(None, cameras_ok=True, lidar_only=True) == [["transfusion_l"], old4]
    # Chỉ định -m: giữ đúng danh sách, bỏ mô hình chỉ camera, không có phương án dự phòng
    assert run3d.predict_plan(["centerpoint_voxel", "fcos3d"], cameras_ok=True) == [["centerpoint_voxel"]]
    assert run3d.predict_plan(["bevfusion", "transfusion_l"], cameras_ok=False) == [["transfusion_l"]]
    assert run3d.predict_plan(["pgd"], cameras_ok=False) == [["transfusion_l"]]


def test_new_models_are_registered_and_vendored(run3d):
    for name in ("bevfusion", "transfusion_l"):
        m = run3d.MODELS[name]
        assert m["repo"] and (run3d.BEVFUSION_REPO / m["config"]).is_file()
        assert not run3d.supports_tta(name)  # pipeline của BEVFusion không có lượt lật
    assert run3d.supports_tta("centerpoint_voxel") and not run3d.supports_tta("fcos3d")
    assert "ssn_regnet" not in run3d.DEFAULT_MODELS and "bevfusion" in run3d.DEFAULT_MODELS
    ops = run3d.BEVFUSION_REPO / "projects" / "BEVFusion" / "bevfusion" / "ops"
    assert not list(ops.rglob("*.cpp")) and not list(ops.rglob("*.cu"))  # bản vá: không còn gì phải biên dịch


def test_cameras_complete_needs_six_nuscenes_cameras(run3d, tmp_path):
    def nusc(cams, size=(1600, 900)):
        data = {c: f"sd-{c}" for c in cams}
        sds = {f"sd-{c}": {"filename": f"samples/{c}/a.jpg", "width": size[0], "height": size[1]} for c in cams}
        return SimpleNamespace(sample=[{"scene_token": "s", "data": data}, {"scene_token": "other", "data": {}}],
                               get=lambda table, tok: sds[tok])  # fmt: skip

    for c in run3d.CAMERAS:
        (tmp_path / "samples" / c).mkdir(parents=True)
        (tmp_path / "samples" / c / "a.jpg").write_bytes(b"x")
    assert run3d.cameras_complete(nusc(run3d.CAMERAS), tmp_path, {"s"})
    assert not run3d.cameras_complete(nusc(["CAM_FRONT"]), tmp_path, {"s"})  # KITTI / video: một camera
    assert not run3d.cameras_complete(nusc(run3d.CAMERAS, (1920, 1080)), tmp_path, {"s"})  # cỡ ảnh khác nuScenes
    (tmp_path / "samples" / "CAM_BACK" / "a.jpg").unlink()
    assert not run3d.cameras_complete(nusc(run3d.CAMERAS), tmp_path, {"s"})  # thiếu file ảnh


def test_convert_sparse_layout_only_touches_sparse_encoder(run3d):
    torch = pytest.importorskip("torch")
    w = torch.arange(16 * 3 * 3 * 3 * 5, dtype=torch.float32).reshape(16, 3, 3, 3, 5)  # spconv 2: [out, k, k, k, in]
    sd = {"pts_middle_encoder.conv_input.0.weight": w.clone(), "pts_middle_encoder.conv_input.1.weight": torch.ones(16),
          "img_backbone.patch_embed.weight": torch.zeros(4, 3, 2, 2, 2)}  # fmt: skip
    assert run3d.convert_sparse_layout(sd) == 1
    out = sd["pts_middle_encoder.conv_input.0.weight"]
    assert out.shape == (3, 3, 3, 5, 16) and out[1, 2, 0, 4, 7] == w[7, 1, 2, 0, 4]
    assert sd["img_backbone.patch_embed.weight"].shape == (4, 3, 2, 2, 2)
