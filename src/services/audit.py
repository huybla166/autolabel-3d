"""Nhật ký bảo mật: ai làm gì, lúc nào, từ đâu (data/audit.jsonl, chỉ ghi thêm).

Mỗi dòng một sự kiện:
    {"at": "2026-10-13T12:00:00+00:00", "user_id": "u-…", "user": "Kiên", "email": "…", "role": "owner",
     "ip": "1.2.3.4", "action": "project.delete", "project_id": "p-…", "project": "Tên dự án", "detail": {...}}

File nằm cạnh data/users.json, không nằm trong thư mục dự án, nên xoá dự án không làm mất nhật ký. Không bao giờ ghi
mật khẩu, token hay nội dung ảnh. Đọc: chỉ admin (mọi dòng) và owner (dòng của dự án mình làm owner) — xem
src/api/audit_routes.py.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger(__name__)
_LOCK = threading.Lock()
_PATH: Path | None = None  # test đặt đường dẫn riêng

# hành động -> chữ hiện trên trang Nhật ký
ACTIONS = {
    "auth.register": "Đăng ký",
    "auth.login": "Đăng nhập",
    "auth.login_failed": "Đăng nhập sai",
    "auth.logout": "Đăng xuất",
    "project.create": "Tạo dự án + tải file",
    "project.delete": "Xoá dự án (vào thùng rác)",
    "project.restore": "Khôi phục dự án",
    "project.purge": "Xoá hẳn dự án",
    "project.rename": "Đổi tên dự án",
    "project.run": "Chạy lại",
    "project.relabel": "Áp dụng lại",
    "project.export": "Xuất dữ liệu",
    "member.invite": "Mời thành viên",
    "member.join": "Nhận lời mời",
    "member.role": "Đổi vai trò",
    "member.remove": "Gỡ thành viên",
    "frame.approve": "Duyệt frame",
    "frame.reject": "Trả lại frame",
}


def path() -> Path:
    if _PATH is not None:
        return _PATH
    from src.config import get_settings

    s = get_settings()
    return Path(s.audit_file) if s.audit_file else Path(s.users_file).with_name("audit.jsonl")


def client_ip(request) -> str:
    """IP người gửi: X-Forwarded-For đầu tiên (Railway / proxy), không có thì địa chỉ kết nối."""
    if request is None:
        return ""
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else ""


def record(action: str, request=None, user=None, project=None, role: str | None = None, **detail) -> dict:
    """Ghi một sự kiện. user / project: đối tượng User / Project (hoặc None); detail: thông tin thêm (tên file…).
    Lỗi ghi file không làm hỏng thao tác chính (chỉ ghi log)."""
    if user is None and request is not None:
        try:
            from src.api.auth_routes import current_user

            user = current_user(request)
        except Exception:  # noqa: BLE001 - nhật ký không được làm hỏng request
            user = None
    if role is None and user is not None:
        role = "admin" if getattr(user, "admin", False) else None
        if project is not None and role is None:
            role = next((m.get("role") for m in getattr(project, "members", []) if m.get("user_id") == user.id), None)
    entry = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "user_id": getattr(user, "id", None),
        "user": getattr(user, "name", None),
        "email": getattr(user, "email", None),
        "role": role,
        "ip": client_ip(request),
        "action": action,
        "project_id": getattr(project, "id", None) if not isinstance(project, str) else project,
        "project": getattr(project, "name", None),
        "detail": {k: v for k, v in detail.items() if v is not None},
    }
    try:
        p = path()
        p.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False)
        with _LOCK, p.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        log.error("Không ghi được nhật ký bảo mật: %s", e)
    return entry


def read(limit: int = 500, project_ids: set[str] | None = None, project: str | None = None, user: str | None = None,
         action: str | None = None) -> list[dict]:  # fmt: skip
    """Các dòng mới nhất trước. project_ids: chỉ những dự án này (owner); None = mọi dòng (admin)."""
    p = path()
    if not p.exists():
        return []
    out = []
    with _LOCK:
        lines = p.read_text(encoding="utf-8").splitlines()
    for line in reversed(lines):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if project_ids is not None and e.get("project_id") not in project_ids:
            continue
        if project and e.get("project_id") != project:
            continue
        if user and user.lower() not in f"{e.get('user') or ''} {e.get('email') or ''} {e.get('user_id') or ''}".lower():
            continue
        if action and not str(e.get("action", "")).startswith(action):
            continue
        out.append(e)
        if len(out) >= limit:
            break
    return out
