"""Thanh độ tin cậy trên màn hình gán nhãn: box máy còn chờ duyệt dưới ngưỡng người duyệt chọn bị bỏ khi duyệt frame
(BELOW_THRESHOLD), không tính vào M4; box người vẽ / đã duyệt giữ nguyên."""

import pytest
from httpx import ASGITransport, AsyncClient

from src.main import app
from src.models.schemas import ReviewActionRequest
from src.services import review
from src.services.store import WorkspaceStore
from tests.conftest import make_frame, make_object


def _frame():
    return make_frame(objects=[
        make_object("hi", [10, 10, 100, 100], score=0.8),
        make_object("lo", [200, 10, 300, 100], score=0.15),
        make_object("lo_kept", [400, 10, 500, 100], score=0.12),
        make_object("me", [600, 10, 700, 100], score=1.0, source="human"),
    ])  # fmt: skip


def test_drop_below_only_pending_machine_boxes(config):
    f = _frame()
    review.apply_action(f, ReviewActionRequest(action="KEEP", object_id="lo_kept"), "an", config)
    entries = review.drop_below(f, 0.3, "an")
    assert [e["object_id"] for e in entries] == ["lo"] and entries[0]["human_action"] == "BELOW_THRESHOLD"
    st = {o.object_id: (o.review.status, o.review.action) for o in f.objects}
    assert st["lo"] == ("deleted", "BELOW_THRESHOLD") and st["lo_kept"] == ("approved", "KEEP")
    assert st["hi"] == ("pending", None) and st["me"][0] == "pending"
    assert review.drop_below(_frame(), None, "an") == [] and review.drop_below(_frame(), 0, "an") == []


def test_low_risk_batch_skips_hidden_and_metrics_ignore_dropped():
    f = _frame()
    review.approve_low_risk(f, "an", 0.3)
    st = {o.object_id: o.review.status for o in f.objects}
    assert st["hi"] == "approved" and st["lo"] == "pending"
    review.drop_below(f, 0.3, "an")
    m = review.compute_metrics([f])
    assert m["below_threshold"] == 2 and m["model_objects_reviewed"] == 1 and m["m4_correction_rate"] == 0.0


@pytest.mark.asyncio
async def test_approve_route_drops_below_slider(tmp_path, config, monkeypatch):
    from src.api import routes as deps

    store = WorkspaceStore(tmp_path / "ws")
    f = _frame()
    f.objects = [o for o in f.objects if o.source != "human"]
    store.save_frame(f)
    app.dependency_overrides[deps.get_store] = lambda: store
    app.dependency_overrides[deps.get_config] = lambda: config
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            url = f"/api/v1/frames/{f.frame_id}"
            r = await c.post(f"{url}/approve-low-risk", json={"reviewer": "an", "min_score": 0.3})
            assert r.status_code == 200
            assert (await c.post(f"{url}/approve", json={"reviewer": "an"})).status_code == 409  # không có ngưỡng: còn box chờ
            r = await c.post(f"{url}/approve", json={"reviewer": "an", "min_score": 0.3})
            assert r.status_code == 200, r.text
            objs = {o["object_id"]: o["review"] for o in r.json()["objects"]}
            assert r.json()["status"] == "approved"
            assert objs["lo"]["action"] == "BELOW_THRESHOLD" and objs["lo_kept"]["status"] == "deleted"
            assert objs["hi"]["status"] == "approved"
            assert (await c.post(f"{url}/approve", json={"min_score": 2})).status_code == 422
    finally:
        app.dependency_overrides.clear()
    log = [ln for ln in (store.root / "corrections.jsonl").read_text(encoding="utf-8").splitlines() if "BELOW_THRESHOLD" in ln]
    assert len(log) == 2
