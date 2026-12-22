"""API cho worker GPU (chế độ remote, src/services/remote.py) và tải file lớn theo phần (src/services/chunked.py).

/api/v1/worker/*: chỉ worker có WORKER_TOKEN (header Authorization: Bearer <token>) gọi được; tắt khi máy chủ không ở
chế độ remote hoặc chưa đặt token.
/api/v1/uploads/*: người dùng (đã đăng nhập nếu AUTH_REQUIRED) tải file lên theo phần rồi tạo dự án bằng mã phiên.
"""

from __future__ import annotations

import hmac
import re
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from src.config import get_settings
from src.services import remote
from src.services.chunked import ChunkedUploads, UploadError
from src.services.projects import ProjectError, get_manager

worker_router = APIRouter()
uploads_router = APIRouter()
MAX_UPLOAD = 2 << 30  # 2 GB (file kết quả của worker có thể lớn hơn video gốc)


def _err(e: ProjectError | UploadError) -> HTTPException:
    return HTTPException(status_code=e.status, detail={"code": e.code, "message": str(e)})


def require_worker(request: Request) -> None:
    s = get_settings()
    if s.processing_mode != "remote" or not s.worker_token:
        raise HTTPException(404, {"code": "WORKER_DISABLED", "message": "Máy chủ không ở chế độ remote"})
    got = request.headers.get("authorization", "")
    if not hmac.compare_digest(got.encode(), f"Bearer {s.worker_token}".encode()):
        raise HTTPException(401, {"code": "BAD_WORKER_TOKEN", "message": "Sai WORKER_TOKEN"})


def _uploads() -> ChunkedUploads:
    return ChunkedUploads(get_manager().root, MAX_UPLOAD)


class ClaimIn(BaseModel):
    worker_id: str = Field("worker", max_length=64)
    caps: dict | None = None  # khả năng worker báo, vd {"dam4sam": ["thiếu ..."]} (rỗng = chạy được)


class LeaseIn(BaseModel):
    lease: str
    project: dict | None = None
    progress: float | None = None
    phase: str | None = None
    message: str = ""
    upload_id: str | None = None
    partial: bool = False  # nhãn xong, worker còn làm mờ ảnh: áp kết quả nhưng giữ việc
    # anon: chỉ ảnh đã làm mờ (sau partial); merge: chỉ file đổi, gộp từng file (giữ phần người dùng sửa)
    mode: str = Field("full", pattern="^(full|anon|merge)$")
    deleted: list[str] = Field(default_factory=list, max_length=100_000)  # merge: file worker đã xoá


class BundleIn(BaseModel):
    lease: str
    paths: list[str] = Field(default_factory=list, max_length=1_000_000)


class UploadIn(BaseModel):
    name: str = Field(..., max_length=255)
    size: int


@worker_router.post("/worker/claim", dependencies=[Depends(require_worker)])
def claim(body: ClaimIn):
    remote.note_worker(get_manager(), body.worker_id, body.caps)
    p = remote.claim(get_manager(), body.worker_id, get_settings().worker_lease_s)
    if p is None:
        return Response(status_code=204)
    return {"project_id": p.id, "task": p.task, "lease": p.worker["lease"], "kind": p.kind}


@worker_router.get("/worker/projects/{pid}/bundle", dependencies=[Depends(require_worker)])
def bundle(pid: str, lease: str, background: BackgroundTasks):
    m = get_manager()
    try:
        p = m.get(pid)
        remote._check_lease(p, lease)
        path = remote.build_bundle(m, pid)
    except ProjectError as e:
        raise _err(e) from e
    background.add_task(path.unlink, missing_ok=True)
    return FileResponse(path, media_type="application/zip", filename=f"{pid}.zip")


@worker_router.get("/worker/projects/{pid}/manifest", dependencies=[Depends(require_worker)])
def manifest(pid: str, lease: str):
    """Danh sách file dự án {đường dẫn: [cỡ, mtime_ns]}: worker so với bản sao đang giữ, chỉ tải phần đổi."""
    m = get_manager()
    try:
        remote._check_lease(m.get(pid), lease)
    except ProjectError as e:
        raise _err(e) from e
    return {"files": remote.manifest(m, pid)}


@worker_router.post("/worker/projects/{pid}/bundle", dependencies=[Depends(require_worker)])
def bundle_some(pid: str, body: BundleIn, background: BackgroundTasks):
    """Như GET bundle nhưng chỉ các file `paths` (worker đã có phần còn lại)."""
    m = get_manager()
    try:
        remote._check_lease(m.get(pid), body.lease)
        path = remote.build_bundle(m, pid, body.paths)
    except ProjectError as e:
        raise _err(e) from e
    background.add_task(path.unlink, missing_ok=True)
    return FileResponse(path, media_type="application/zip", filename=f"{pid}.zip")


@worker_router.post("/worker/projects/{pid}/heartbeat", dependencies=[Depends(require_worker)])
def heartbeat(pid: str, body: LeaseIn):
    upd = {
        k: v
        for k, v in (("project", body.project), ("progress", body.progress), ("phase", body.phase))
        if v is not None
    }
    try:
        p = remote.heartbeat(get_manager(), pid, body.lease, upd)
    except ProjectError as e:
        raise _err(e) from e
    return {"status": p.status}


@worker_router.post("/worker/projects/{pid}/fail", dependencies=[Depends(require_worker)])
def fail(pid: str, body: LeaseIn):
    try:
        return remote.fail(get_manager(), pid, body.lease, body.message).model_dump()
    except ProjectError as e:
        raise _err(e) from e


@worker_router.post("/worker/projects/{pid}/result", dependencies=[Depends(require_worker)])
def result(pid: str, body: LeaseIn):
    m = get_manager()
    tmp = Path(tempfile.mkdtemp(prefix="result-", dir=m.root))
    try:
        path = _uploads().finish(body.upload_id or "", "worker", tmp)
        p = remote.apply_result(m, pid, body.lease, path, partial=body.partial, mode=body.mode, deleted=body.deleted)
        # bản sao của worker khớp máy chủ tới đâu: worker ghi lại để lần sau chỉ tải file đổi
        return {**p.model_dump(), "manifest": remote.manifest(m, pid)}
    except (ProjectError, UploadError) as e:
        raise _err(e) from e
    except OSError as e:  # vd hết chỗ đĩa: báo rõ cho worker / người dùng thay vì 500 trống
        shutil.rmtree(m.dir(pid) / "_incoming", ignore_errors=True)
        raise HTTPException(507, {"code": "SERVER_DISK", "message": f"Máy chủ không ghi được kết quả: {e}"}) from e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@worker_router.post("/worker/uploads", dependencies=[Depends(require_worker)])
def worker_upload_create(body: UploadIn):
    try:
        return _uploads().create(body.name, body.size, "worker")
    except UploadError as e:
        raise _err(e) from e


@worker_router.put("/worker/uploads/{uid}/{index}", dependencies=[Depends(require_worker)])
async def worker_upload_put(uid: str, index: int, request: Request):
    try:
        return _uploads().put(uid, index, await request.body(), "worker")
    except UploadError as e:
        raise _err(e) from e
    except OSError as e:  # hết chỗ đĩa: báo rõ, bỏ phiên để trả chỗ
        if re.fullmatch(r"u-[0-9a-f]{32}", uid):
            shutil.rmtree(_uploads().root / uid, ignore_errors=True)
        raise HTTPException(507, {"code": "SERVER_DISK", "message": f"Máy chủ hết chỗ lưu: {e}"}) from e


# ---------------------------------------------------------------- tải lên theo phần cho người dùng


def uploader_id(request: Request) -> str:
    from src.api.auth_routes import current_user

    u = current_user(request)
    return f"user:{u.id}" if u is not None else "anon"


@uploads_router.post("/uploads")
def upload_create(body: UploadIn, request: Request):
    from src.services.ingest import IMAGE_EXT, VIDEO_EXT, is_archive

    if not (is_archive(body.name) or Path(body.name).suffix.lower() in VIDEO_EXT | IMAGE_EXT):
        raise HTTPException(422, {"code": "FILE_TYPE", "message": f"Không nhận loại file {body.name}"})
    try:
        return _uploads().create(body.name, body.size, uploader_id(request))
    except UploadError as e:
        raise _err(e) from e


@uploads_router.put("/uploads/{uid}/{index}")
async def upload_put(uid: str, index: int, request: Request):
    try:
        return _uploads().put(uid, index, await request.body(), uploader_id(request))
    except UploadError as e:
        raise _err(e) from e
