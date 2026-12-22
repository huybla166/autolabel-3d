"""Tab ⚙ Cài đặt: chỉnh cài đặt trên UI (settings.json theo workspace), áp dụng lại, đánh giá trước / sau."""

import pytest

from src.api import routes
from src.services import jobs, ui_settings

S = "/api/v1/settings"


@pytest.mark.asyncio
async def test_settings_roundtrip_and_validation(client, store, config):
    f = {x["path"]: x for x in (await client.get(S)).json()["fields"]}
    assert f["propagation.flow"]["value"] == "always" and not f["propagation.flow"]["changed"]
    assert f["qa.temporal.rescore"]["default"] == "off" and "mean" in f["qa.temporal.rescore"]["choices"]

    bad = [{"qa.temporal.rescore": "max"}, {"propagation.max_keyframes": 500}, {"qa.temporal.flow": "yes"}, {"classes": 1}]
    for values in bad:
        assert (await client.put(S, json={"values": values})).status_code == 422

    r = await client.put(S, json={"values": {"qa.temporal.flow": True, "qa.temporal.rescore": "mean",
                                             "propagation.max_keyframes": "30", "propagation.flow": "always"}})  # fmt: skip
    f = {x["path"]: x for x in r.json()["fields"]}
    assert f["qa.temporal.rescore"]["value"] == "mean" and f["qa.temporal.rescore"]["changed"]
    assert f["propagation.max_keyframes"]["value"] == 30
    assert not f["propagation.flow"]["changed"]  # bằng mặc định thì không ghi vào file
    assert ui_settings.load(store.root) == {"qa.temporal.flow": True, "qa.temporal.rescore": "mean",
                                            "propagation.max_keyframes": 30}  # fmt: skip

    # Config của workspace = mặc định + cài đặt; config gốc không bị sửa
    cfg = ui_settings.apply(config, ui_settings.load(store.root))
    assert cfg.qa.temporal.rescore == "mean" and cfg.propagation.max_keyframes == 30 and config.qa.temporal.rescore == "off"

    r = await client.delete(S)
    assert not any(x["changed"] for x in r.json()["fields"]) and ui_settings.load(store.root) == {}


@pytest.mark.asyncio
async def test_detector_weights_choice(client, store, config, tmp_path, monkeypatch):
    key = "detection.yoloe.weights"
    full, lp = "weights/yoloe-26l-nuimages-full-1280.pt", "weights/yoloe-26l-v3-alnight-1280.pt"  # lp: bản cần file có sẵn
    base, md = "yoloe-26l-seg.pt", "weights/yoloe-26l-multidomain-1280.pt"
    f = {x["path"]: x for x in (await client.get(S)).json()["fields"]}[key]
    sam = "weights/sam3.1_multiplex.pt"
    v3, v4 = "weights/yoloe-26l-v3-alnight-1280.pt", "weights/yoloe-26l-v4-alpseudo-1280.pt"
    assert f["default"] == md and set(f["choices"]) == {md, full, base, sam, v3, v4} and f["applies"] == "relabel"
    assert "weights/yoloe-26l-nuimages-lp-1280.pt" not in f["choices"]  # v1 mini đã bỏ
    assert f["choices"][v3] == "v3" and f["choices"][v4] == "v4"

    monkeypatch.setattr(ui_settings, "REPO_ROOT", tmp_path)  # máy chưa pull trọng số
    assert (await client.put(S, json={"values": {key: "weights/khac.pt"}})).status_code == 422  # ngoài danh sách
    r = await client.put(S, json={"values": {key: lp}})
    assert r.status_code == 422 and lp in r.json()["detail"]["message"]
    assert ui_settings.load(store.root) == {}

    (tmp_path / "weights").mkdir()
    (tmp_path / lp).write_bytes(b"")
    assert (await client.put(S, json={"values": {key: lp}})).status_code == 200
    assert ui_settings.apply(config, ui_settings.load(store.root)).detection.yoloe.weights == lp
    assert config.detection.yoloe.weights == md
    # Bản gốc không cần file sẵn (Ultralytics tự tải); đổi cài đặt khác không bị chặn vì trọng số đã lưu
    assert (await client.put(S, json={"values": {key: base}})).status_code == 200
    assert (await client.put(S, json={"values": {"propagation.max_keyframes": 30}})).status_code == 200
    assert ui_settings.load(store.root) == {key: base, "propagation.max_keyframes": 30}
    # Mô hình chọn trên UI phải tới được ensemble (cache detection + model nạp): trước 07/10 ensemble lấy config gốc
    monkeypatch.setattr(routes, "get_store", lambda request=None: store)
    monkeypatch.setattr(routes, "get_base_config", lambda: config)
    ens = routes.get_ensemble(None)
    assert ens.config.detection.yoloe.weights == base and ens.config.propagation.max_keyframes == 30
    assert ens.cache_dir == store.root / "cache" / "detections"
    assert ens._cache_file("yoloe", "x") != routes.DetectorEnsemble(config, ens.cache_dir)._cache_file("yoloe", "x")


def test_broken_settings_file_falls_back_to_defaults(tmp_path):
    (tmp_path / "settings.json").write_text("{not json")
    assert ui_settings.load(tmp_path) == {}
    (tmp_path / "settings.json").write_text('{"propagation.max_keyframes": 500}')
    assert ui_settings.load(tmp_path) == {}


@pytest.mark.asyncio
async def test_relabel_skips_frames_people_touched(client, store):
    frame = store.load_frame("scene-0001_000")
    frame.status = "editing"
    store.save_frame(frame)
    r = await client.post("/api/v1/relabel", json={})
    assert r.status_code == 200
    done = jobs.wait(routes._job_key(store, "relabel"))
    assert done["state"] == "done", done
    assert done["result"] == {"relabeled": 0, "total": 1, "skipped": {"opened": 1, "propagated": 0, "sweep_edited": 0,
                                                                       "other_user": 0}}  # fmt: skip
    assert (await client.get("/api/v1/relabel")).json()["state"] == "done"


@pytest.mark.asyncio
async def test_eval_temporal_needs_ground_truth(client):
    r = await client.get("/api/v1/eval-temporal")
    assert r.json()["gt_frames"] == 0 and r.json()["last"] is None
    assert (await client.post("/api/v1/eval-temporal", json={})).status_code == 409


def test_user_settings_layer_on_project_settings(tmp_path):
    ui_settings.save(tmp_path, {"propagation.max_keyframes": 30})
    ui_settings.save_user(tmp_path, "u1", {"qa.temporal.rescore": "mean"})
    assert ui_settings.effective(tmp_path) == {"propagation.max_keyframes": 30}
    assert ui_settings.effective(tmp_path, "u1") == {"propagation.max_keyframes": 30, "qa.temporal.rescore": "mean"}
    assert ui_settings.effective(tmp_path, "u2") == {"propagation.max_keyframes": 30}
    ui_settings.save_user(tmp_path, "u1", {})
    assert ui_settings.load_user(tmp_path, "u1") == {} and ui_settings.load(tmp_path) == {"propagation.max_keyframes": 30}
    (tmp_path / ui_settings.USERS_FILE).write_text('{"u1": {"detection.min_score": 9}}')
    assert ui_settings.load_user(tmp_path, "u1") == {}  # giá trị hỏng: bỏ qua


@pytest.mark.asyncio
async def test_add_class_shows_in_config_and_accepts_boxes(client, store, config):
    from src.main import app

    # client của test cố định get_config: dùng đúng phần gộp lớp thêm như routes.get_config
    app.dependency_overrides[routes.get_config] = lambda: ui_settings.with_classes(config, store.root)
    r = await client.post("/api/v1/classes", json={"name": "  Xe Ba Gac "})
    assert r.status_code == 200, r.text
    assert r.json()["name"] == "xe_ba_gac"
    cfg = (await client.get("/api/v1/config")).json()
    assert cfg["classes"]["xe_ba_gac"] == r.json()["color"]
    assert (await client.post("/api/v1/classes", json={"name": "xe ba gac"})).status_code == 422  # đã có
    assert (await client.post("/api/v1/classes", json={"name": "car"})).status_code == 422  # trùng lớp sẵn có
    assert (await client.post("/api/v1/classes", json={"name": "<b>"})).status_code == 422
    # Lớp mới dùng được khi vẽ box
    fid = store.frame_ids()[0]
    r = await client.post(f"/api/v1/frames/{fid}/actions",
                          json={"action": "ADD_BOX", "bbox": [10, 10, 60, 60], "label": "xe_ba_gac"})  # fmt: skip
    assert r.status_code == 200, r.text


def test_removed_model_choice_falls_back_to_default(tmp_path):
    """Dự án đã lưu v1 mini (bỏ 18/10): bỏ riêng giá trị đó, giữ các cài đặt khác."""
    import json

    (tmp_path / "settings.json").write_text(json.dumps({"detection.yoloe.weights": "weights/yoloe-26l-nuimages-lp-1280.pt",
                                                        "propagation.max_keyframes": 30}))  # fmt: skip
    assert ui_settings.load(tmp_path) == {"propagation.max_keyframes": 30}
