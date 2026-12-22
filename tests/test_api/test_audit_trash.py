"""Nhật ký bảo mật (data/audit.jsonl) và thùng rác dự án (xoá -> khôi phục được 7 ngày)."""

from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient

from src.config import get_settings
from src.main import app
from src.services import audit
from tests.test_api.test_remote import _images, cfg, server  # noqa: F401 - fixture máy chủ remote dùng lại


def _client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
async def test_delete_goes_to_trash_and_everything_is_audited(server, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(get_settings(), "auth_required", True)
    monkeypatch.setattr(get_settings(), "auth_open_signup", True)
    admin, a, b = _client(), _client(), _client()
    async with admin, a, b:
        for c, email in ((admin, "admin@x.vn"), (a, "a@x.vn"), (b, "b@x.vn")):
            assert (await c.post("/api/v1/auth/register", json={"email": email, "password": "secret1"})).status_code == 200
        assert (await b.post("/api/v1/auth/login", json={"email": "b@x.vn", "password": "sai-mat-khau"})).status_code == 401
        img = _images(tmp_path, 1)[0]
        r = await a.post("/api/v1/projects", data={"name": "Của A"}, files=[("files", ("a.jpg", img, "image/jpeg"))])
        pid = r.json()["id"]
        b_id = (await b.get("/api/v1/auth/me")).json()["user"]["id"]
        assert (await a.post(f"/api/v1/projects/{pid}/members", json={"user_id": b_id, "role": "annotator"})).status_code == 200

        # chỉ owner / admin xoá được, và phải gõ đúng tên dự án
        assert (await b.delete(f"/api/v1/projects/{pid}", params={"confirm": "Của A"})).status_code == 403
        r = await a.delete(f"/api/v1/projects/{pid}", params={"confirm": "sai tên"})
        assert r.status_code == 422 and r.json()["detail"]["code"] == "CONFIRM_NAME"
        r = await a.delete(f"/api/v1/projects/{pid}", params={"confirm": "Của A"})
        assert r.status_code == 200 and r.json()["trash"]["expires_at"]
        assert (await a.get(f"/api/v1/projects/{pid}")).status_code == 404
        assert (server.root / ".trash" / pid / "project.json").exists()  # chưa mất dữ liệu

        # thùng rác: owner + admin thấy, annotator không thấy; annotator không khôi phục được
        assert [t["id"] for t in (await a.get("/api/v1/projects/trash")).json()] == [pid]
        assert [t["id"] for t in (await admin.get("/api/v1/projects/trash")).json()] == [pid]
        assert (await b.get("/api/v1/projects/trash")).json() == []
        assert (await b.post(f"/api/v1/projects/trash/{pid}/restore")).status_code == 403
        r = await a.post(f"/api/v1/projects/trash/{pid}/restore")
        assert r.status_code == 200 and r.json()["name"] == "Của A"
        assert (await a.get(f"/api/v1/projects/{pid}")).status_code == 200

        # nhật ký: owner xem được dòng của dự án mình, annotator thì không; admin xem hết
        log = (await a.get("/api/v1/audit", params={"project": pid})).json()["entries"]
        acts = [e["action"] for e in log]
        assert {"project.create", "member.role", "project.delete", "project.restore"} <= set(acts)
        create = next(e for e in log if e["action"] == "project.create")
        assert create["email"] == "a@x.vn" and create["detail"]["files"][0]["name"] == "a.jpg"
        assert create["detail"]["files"][0]["bytes"] == len(img) and create["project"] == "Của A"
        assert (await b.get("/api/v1/audit")).status_code == 403
        every = (await admin.get("/api/v1/audit")).json()["entries"]
        assert any(e["action"] == "auth.login_failed" and e["detail"]["email"] == "b@x.vn" for e in every)
        assert all("password" not in str(e) and "secret1" not in str(e) for e in every)

        # nhật ký không mất khi dự án bị xoá hẳn
        await a.delete(f"/api/v1/projects/{pid}", params={"confirm": "Của A"})
        assert (await a.delete(f"/api/v1/projects/trash/{pid}")).status_code == 200
        assert not (server.root / ".trash" / pid).exists()
        assert any(e["action"] == "project.purge" for e in (await admin.get("/api/v1/audit")).json()["entries"])


def test_trash_expires_after_7_days(server, tmp_path):  # noqa: F811
    from tests.test_services.test_projects import demo_image

    f = tmp_path / "x.jpg"
    demo_image(f)
    p = server.create("Cũ", [f])
    server.delete(p.id)
    assert server.purge_trash(now=datetime.now(UTC) + timedelta(days=6)) == []
    assert server.purge_trash(now=datetime.now(UTC) + timedelta(days=8)) == [p.id]
    assert server.list_trash() == []


@pytest.mark.asyncio
async def test_frame_approve_and_reject_are_audited(client, store):
    fid = store.list_frames()[0].frame_id
    assert (await client.post(f"/api/v1/frames/{fid}/reject", json={"reason": "thiếu box"})).status_code == 200
    rows = audit.read()
    assert rows[0]["action"] == "frame.reject" and rows[0]["detail"]["frame"] == fid
