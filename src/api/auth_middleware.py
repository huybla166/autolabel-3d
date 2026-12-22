"""Middleware: bắt đăng nhập (AUTH_REQUIRED=1) và chặn ghi đè frame người khác đang mở (khoá frame, collab.json)."""

from __future__ import annotations

import re

from fastapi import Request
from fastapi.responses import JSONResponse

from src.config import get_settings

PUBLIC_PREFIXES = ("/api/v1/auth/", "/api/v1/invites/", "/health", "/api/v1/projects/env",
                   "/api/v1/worker/")  # worker: route tự kiểm tra WORKER_TOKEN
# Đường dẫn /api/v1/... người dùng thường được gọi khi workspace chung chỉ dành cho admin (mọi thứ khác là workspace chung)
USER_PREFIXES = ("/api/v1/projects", "/api/v1/uploads", "/api/v1/audit")  # audit: route tự kiểm tra quyền
WRITE_OPS = {"actions", "approve", "approve-low-risk", "reject", "undo", "redo", "reopen", "propagate", "sweeps", "qc"}


def frame_of_write(path: str) -> tuple[str | None, str | None] | None:
    """(project_id, frame_id) nếu là POST sửa frame: /api/v1/frames/{fid}/... (2D), /frames/{model}/{fid}/... (3D),
    có thể nằm sau /p/{pid}. None nếu không phải."""
    pid = None
    if path.startswith("/p/"):
        parts = path.split("/", 3)
        if len(parts) < 4:
            return None
        pid, path = parts[2], "/" + parts[3]
    if not path.startswith("/api/v1/frames/"):
        return None
    segs = [s for s in path[len("/api/v1/frames/") :].split("/") if s]
    if len(segs) >= 2 and segs[1] in WRITE_OPS:
        return pid, segs[0]
    if len(segs) >= 3 and segs[2] in WRITE_OPS:
        return pid, segs[1]
    return None


def project_of(path: str) -> str | None:
    """Mã dự án mà request đụng tới: /p/{pid}/api/v1/... hoặc /api/v1/projects/{pid}[/...]."""
    if path.startswith("/p/"):
        parts = path.split("/", 3)
        return parts[2] if len(parts) > 2 else None
    if path.startswith("/api/v1/projects/"):
        pid = path[len("/api/v1/projects/") :].split("/", 1)[0]
        return pid if pid.startswith("p-") else None
    return None


READ_METHODS = ("GET", "HEAD", "OPTIONS")


def access_denied(path: str, user, method: str = "GET") -> JSONResponse | None:
    """Khi bắt đăng nhập: chỉ thành viên dự án (hoặc admin) vào được dự án; workspace chung chỉ admin (tuỳ cấu hình).
    Dự án chưa có thành viên (tạo trước khi bật đăng nhập) chỉ admin vào được. Dự án mẫu (public): ai đã đăng nhập cũng
    xem / xuất được, không sửa được."""
    if user is None or user.admin or path.startswith(PUBLIC_PREFIXES):
        return None
    pid = project_of(path)
    if pid:
        from src.services.projects import ProjectError, get_manager

        try:
            p = get_manager().get(pid)
        except ProjectError:
            return None  # để route trả 404 / 400 đúng
        if not any(m.get("user_id") == user.id for m in p.members):
            if p.public and (method in READ_METHODS or path.rstrip("/").endswith(f"/projects/{pid}/export")):
                return None
            if p.public:
                return JSONResponse(status_code=403, content={"detail": {"code": "SAMPLE_READ_ONLY",
                                    "message": "Dự án mẫu chỉ để xem, hãy tạo dự án riêng để sửa nhãn"}})  # fmt: skip
            return JSONResponse(status_code=403, content={"detail": {"code": "NOT_MEMBER",
                                                                     "message": "Bạn không ở trong dự án này"}})  # fmt: skip
        return None
    if get_settings().shared_workspace_admin_only and path.startswith("/api/v1/") and not path.startswith(USER_PREFIXES):
        return JSONResponse(status_code=403, content={"detail": {"code": "ADMIN_ONLY",
                                                                 "message": "Chỉ admin dùng workspace chung"}})  # fmt: skip
    return None


def busy_on_worker(path: str, method: str) -> JSONResponse | None:
    """Chế độ remote: dự án đang chờ xử lý lần đầu trên worker GPU (chưa có nhãn) thì không cho sửa frame."""
    if method not in ("POST", "PUT", "PATCH", "DELETE") or get_settings().processing_mode != "remote":
        return None
    hit = frame_of_write(path.replace("/api/v1/3d/frames/", "/api/v1/frames/", 1))  # 3D: /3d/frames/{model}/{fid}/...
    if not hit or not hit[0]:
        return None
    from src.services.projects import ProjectError, get_manager

    try:
        p = get_manager().get(hit[0])
    except ProjectError:
        return None
    # Chỉ khoá lúc chưa có nhãn của lần xử lý đầu (run). Việc nền (áp dụng lại, lan truyền...) và các đợt kết quả gửi
    # về được gộp từng file, giữ phần người dùng sửa trong lúc chờ (remote._apply_merge): không cần khoá
    if p.task == "run" and p.status in ("queued", "processing") and not p.worker.get("labels_ready"):
        return JSONResponse(status_code=409, content={"detail": {"code": "PROJECT_BUSY", "message":
            "Dự án đang chạy trên máy GPU, chờ xong rồi sửa để không bị ghi đè"}})  # fmt: skip
    return None


def _store_root(pid: str | None):
    if pid:
        from src.services.projects import get_manager

        return get_manager().store(pid).root
    return get_settings().workspace_dir


async def auth_middleware(request: Request, call_next):
    path = request.url.path
    is_api = path.startswith("/api/") or (path.startswith("/p/") and "/api/v1/" in path)
    if not is_api:
        return await call_next(request)
    s = get_settings()
    from src.api.auth_routes import current_user

    user = current_user(request)
    if s.auth_required and user is None and not path.startswith(PUBLIC_PREFIXES):
        return JSONResponse(status_code=401, content={"detail": {"code": "LOGIN_REQUIRED", "message": "Cần đăng nhập"}})
    if s.auth_required and (denied := access_denied(path, user, request.method)) is not None:
        return denied
    if (busy := busy_on_worker(path, request.method)) is not None:
        return busy
    if user is not None and request.method == "POST":
        hit = frame_of_write(path)
        if hit:
            from src.services.users import AuthError, Collab

            pid, fid = hit
            try:
                Collab(_store_root(pid)).acquire(fid, user.id)  # giữ / gia hạn khoá cho người đang sửa
            except AuthError as e:
                return JSONResponse(status_code=e.status, content={"detail": {"code": e.code, "message": str(e)}})
            except Exception:  # dự án không tồn tại...: để route trả lỗi đúng
                pass
    response = await call_next(request)
    if request.method == "POST" and response.status_code < 400 and (ev := audited(path)) is not None:
        _audit(request, user, *ev)
    return response


_FRAME_EVENT = re.compile(r"^(?:/p/(?P<pid>[^/]+))?/api/v1/(?:3d/frames/(?P<model>[^/]+)|frames)/(?P<fid>[^/]+)/"
                          r"(?P<op>approve|reject)$")  # fmt: skip
_RELABEL = re.compile(r"^(?:/p/(?P<pid>[^/]+))?/api/v1/relabel$")


def audited(path: str) -> tuple[str, str | None, dict] | None:
    """(hành động, mã dự án, chi tiết) của các thao tác ghi vào nhật ký bảo mật mà route không tự ghi."""
    if m := _FRAME_EVENT.match(path):
        detail = {"frame": m["fid"], **({"model3d": m["model"]} if m["model"] else {})}
        return f"frame.{m['op']}", m["pid"], detail
    if m := _RELABEL.match(path):
        return "project.relabel", m["pid"], {}
    return None


def _audit(request: Request, user, action: str, pid: str | None, detail: dict) -> None:
    from src.services import audit

    project = pid
    if pid:
        from src.services.projects import ProjectError, get_manager

        try:
            project = get_manager().get(pid)
        except ProjectError:
            pass
    audit.record(action, request, user, project, **detail)
