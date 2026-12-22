"""API dự án cho end-user: tạo dự án kèm tải dữ liệu lên, theo dõi tiến độ, chạy lại, xoá, xuất kết quả.

Sau khi dự án xử lý xong, UI duyệt dùng chính API duyệt ở /p/{project_id}/api/v1/... (xem src/main.py).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config import get_settings
from src.models.qa_config import get_autolabel_config
from src.services import audit, ingest
from src.services.projects import MODEL3D, Project, ProjectError, ProjectOptions, get_manager

STEPS_3D = ("predict3d", "fuse2d", "verify3d")

projects_router = APIRouter(prefix="/projects")


def _err(e: ProjectError | ValueError, status: int = 422, code: str = "INVALID") -> HTTPException:
    if isinstance(e, ProjectError):
        status, code = e.status, e.code
    return HTTPException(status_code=status, detail={"code": code, "message": str(e)})


def _get(pid: str) -> Project:
    try:
        return get_manager().get(pid)
    except ProjectError as e:
        raise _err(e) from e


@projects_router.get("", response_model=list[Project])
def list_projects(request: Request):
    """Đã đăng nhập: chỉ dự án mình là thành viên (hoặc dự án chưa có thành viên, khi không bắt đăng nhập); admin thấy
    hết. Bắt đăng nhập (AUTH_REQUIRED): dự án chưa có thành viên chỉ admin thấy, như middleware chặn truy cập."""
    from src.api.auth_routes import current_user

    user = current_user(request)
    projects = get_manager().list()
    if user is None or user.admin:
        return projects
    open_old = not get_settings().auth_required
    return [p for p in projects
            if p.public or (open_old and not p.members) or any(m.get("user_id") == user.id for m in p.members)]  # fmt: skip


@projects_router.post("", response_model=Project)
def create_project(
    request: Request,
    files: list[UploadFile] = File(None),
    upload_ids: list[str] = Form(None),
    name: str = Form(""),
    kind: str = Form("auto"),
    tta: bool = Form(False),
    sequential: bool = Form(False),
    max_frames: int | None = Form(None),
    export_2d: bool = Form(False),
):
    """Tải lên: một video, nhiều ảnh, hoặc một file nén (.zip/.tar) chứa nuScenes / KITTI / LiDAR + camera / ảnh.

    File lớn: tải trước theo phần qua POST/PUT /api/v1/uploads rồi gửi upload_ids thay cho files."""
    files = files or []
    n_files = len(files) + len(upload_ids or [])
    if not n_files:
        raise HTTPException(422, {"code": "NO_FILES", "message": "Chưa chọn file nào"})
    if len(files) > 1 and not all(Path(f.filename or "").suffix.lower() in ingest.IMAGE_EXT for f in files):
        raise HTTPException(
            422, {"code": "MULTI_FILES", "message": "Chỉ tải nhiều file cùng lúc với ảnh, dữ liệu khác hãy nén thành một file .zip"}
        )
    tmp_dir = Path(tempfile.mkdtemp(prefix="upload-"))
    saved = []
    try:
        for f in files:
            dest = tmp_dir / Path(f.filename or "upload.bin").name
            with open(dest, "wb") as out:
                shutil.copyfileobj(f.file, out, 1 << 20)
            saved.append(dest)
        if upload_ids:
            from src.api.worker_routes import _uploads, uploader_id
            from src.services.chunked import UploadError

            try:
                saved += [_uploads().finish(uid, uploader_id(request), tmp_dir) for uid in upload_ids]
            except UploadError as e:
                raise HTTPException(e.status, {"code": e.code, "message": str(e)}) from e
        if len(saved) > 1 and not all(p.suffix.lower() in ingest.IMAGE_EXT for p in saved):
            raise HTTPException(
                422, {"code": "MULTI_FILES", "message": "Chỉ tải nhiều file cùng lúc với ảnh, dữ liệu khác hãy nén thành một file .zip"}
            )
        ok_ext = ingest.VIDEO_EXT | ingest.IMAGE_EXT
        for p in saved:
            if not (ingest.is_archive(p.name) or p.suffix.lower() in ok_ext):
                raise HTTPException(422, {"code": "FILE_TYPE", "message": f"Không nhận loại file {p.name}"})
        m = get_manager()
        opts = ProjectOptions(tta=tta, sequential=sequential, max_frames=max_frames or None, export_2d=export_2d)
        sizes = [{"name": p.name, "bytes": p.stat().st_size} for p in saved]  # trước khi create chuyển file đi
        project = m.create(name or Path(saved[0].name).stem, saved, kind, opts)
        from src.api.auth_routes import current_user

        user = current_user(request)
        if user is not None:  # người tạo là owner của dự án (mời người, chia việc)
            project.members = [{"user_id": user.id, "role": "owner"}]
            m.save(project)
        audit.record("project.create", request, user, project, files=sizes[:50], n_files=len(sizes),
                     total_bytes=sum(f["bytes"] for f in sizes))  # fmt: skip
        return m.enqueue(project.id)
    except ProjectError as e:
        raise _err(e) from e
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@projects_router.get("/env")
def environment(request: Request):
    """Máy chủ có đủ thư viện cho model 2D và môi trường 3D không (trang Dự án hiện cảnh báo nếu thiếu)."""
    import sys

    from src.services.detectors import missing_core, missing_packages

    m = get_manager()
    detectors = get_autolabel_config(get_settings().autolabel_config).detection.detectors
    if get_settings().processing_mode == "remote":  # model chạy trên worker GPU: báo theo worker đang nối
        from src.services import remote

        live = remote.live_workers(m)
        caps = [w.get("caps") or {} for w in live.values()]
        missing = [c.get("missing_2d", []) for c in caps]
        now = remote._now()
        # Trạng thái máy GPU cho trang Dự án: còn nối (hỏi việc trong 60 s) / mất kết nối, đang xử lý dự án nào
        gpu = [{"id": k, "seen_s": round(now - float(v.get("seen_at", 0))), "online": now - float(v.get("seen_at", 0)) <= 60}
               for k, v in live.items()]  # fmt: skip
        visible = {p.id for p in list_projects(request)}  # việc của dự án người khác: chỉ báo "bận", không lộ tên
        busy = [{"project_id": p.id if p.id in visible else None, "worker": p.worker.get("id"),
                 "phase": p.worker.get("phase") if p.id in visible else None,
                 "progress": p.worker.get("progress") if p.id in visible else None}
                for p in m.list() if p.status == "processing"]  # fmt: skip
        return {
            "remote": True,
            "workers": len(caps),
            "gpu": gpu,
            "busy": busy,
            "detectors": detectors,
            "missing_2d": min(missing, key=len) if missing else [],
            "missing_core": missing_core(),
            # None: worker bản cũ chưa báo
            "mm3d": True if any(c.get("mm3d") for c in caps) else (False if any("mm3d" in c for c in caps) else None),
        }
    py3d = m.mm3d()
    return {
        "python": sys.executable,
        "detectors": detectors,
        "missing_2d": missing_packages(detectors),
        "missing_core": missing_core(),
        "mm3d_python": str(py3d) if py3d else None,
    }


def _can_manage(request: Request, members: list[dict]) -> bool:
    """Xoá / khôi phục dự án: admin hoặc owner của dự án. Không bắt đăng nhập và chưa đăng nhập: được (máy một người)."""
    from src.api.auth_routes import current_user

    user = current_user(request)
    if user is None:
        return not get_settings().auth_required
    return user.admin or any(m.get("user_id") == user.id and m.get("role") == "owner" for m in members)


@projects_router.get("/trash")
def list_trash(request: Request):
    """Dự án đã xoá còn khôi phục được (7 ngày): admin thấy hết, owner thấy dự án mình làm owner."""
    return [t for t in get_manager().list_trash() if _can_manage(request, t.get("members") or [])]


@projects_router.post("/trash/{pid}/restore", response_model=Project)
def restore_project(pid: str, request: Request):
    m = get_manager()
    try:
        meta = m.trash_meta(pid)
        if not _can_manage(request, meta.get("members") or []):
            raise HTTPException(403, {"code": "OWNER_ONLY", "message": "Chỉ owner hoặc admin khôi phục được dự án"})
        p = m.restore(pid)
    except ProjectError as e:
        raise _err(e) from e
    audit.record("project.restore", request, project=p)
    return p


@projects_router.delete("/trash/{pid}")
def purge_project(pid: str, request: Request):
    """Xoá hẳn khỏi thùng rác (không khôi phục được nữa)."""
    m = get_manager()
    try:
        meta = m.trash_meta(pid)
        if not _can_manage(request, meta.get("members") or []):
            raise HTTPException(403, {"code": "OWNER_ONLY", "message": "Chỉ owner hoặc admin xoá được dự án"})
        m.purge(pid)
    except ProjectError as e:
        raise _err(e) from e
    audit.record("project.purge", request, project=pid, name=meta.get("name"))
    return {"purged": pid}


@projects_router.get("/{pid}", response_model=Project)
def get_project(pid: str):
    return _get(pid)


class ProjectPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    export_2d: bool | None = None  # dự án có LiDAR: bật / tắt tab duyệt nhãn 2D


@projects_router.patch("/{pid}", response_model=Project)
def rename_project(pid: str, body: ProjectPatch, request: Request):
    """Đổi tên hiển thị của dự án (id và thư mục giữ nguyên) và / hoặc bật tắt duyệt nhãn 2D."""
    m = get_manager()
    try:
        p = m.get(pid)
        if body.name is not None and body.name != p.name:
            old = p.name
            p = m.rename(pid, body.name)
            audit.record("project.rename", request, project=p, old=old)
        if body.export_2d is not None:
            with m._lock:
                p = m.get(pid)
                p.options.export_2d = body.export_2d
                m.save(p)
    except ProjectError as e:
        raise _err(e) from e
    return p


class PublicPatch(BaseModel):
    public: bool


@projects_router.post("/{pid}/public", response_model=Project)
def set_public(pid: str, body: PublicPatch, request: Request):
    """Admin: đặt / bỏ dự án mẫu (mọi tài khoản đã đăng nhập xem được, chỉ đọc)."""
    from src.api.auth_routes import current_user

    user = current_user(request)
    if get_settings().auth_required and (user is None or not user.admin):
        raise HTTPException(403, {"code": "ADMIN_ONLY", "message": "Chỉ admin đặt dự án mẫu"})
    m = get_manager()
    with m._lock:
        p = _get(pid)
        p.public = body.public
        m.save(p)
    return p


@projects_router.post("/{pid}/run", response_model=Project)
def rerun_project(pid: str, request: Request):
    """Chạy lại: bước lỗi / chưa xong được làm tiếp, bước đã xong giữ nguyên. Dự án chạy lúc chưa cài .venv-mm3d
    (bước Dự đoán 3D bị bỏ qua) mà giờ đã cài: làm lại cả chuỗi 3D."""
    p = _get(pid)
    audit.record("project.run", request, project=p)
    if p.status == "processing":
        raise HTTPException(409, {"code": "PROJECT_BUSY", "message": "Dự án đang xử lý, thử lại sau"})
    mgr = get_manager()
    redo3d = mgr.mm3d() is not None and any(s.name == "predict3d" and s.status == "skipped" for s in p.steps)
    for s in p.steps:
        if s.status == "error" or (redo3d and s.name in STEPS_3D):
            s.status, s.message = "pending", None
    if p.steps and all(s.status in ("done", "skipped") for s in p.steps):
        # mọi bước đã xong (vd lỗi chỉ ở lúc gửi kết quả về): không chạy / tải lại cả dự án
        p.status, p.message = "ready", None
        mgr.save(p)
        return p
    mgr.save(p)
    return mgr.enqueue(pid)


@projects_router.delete("/{pid}")
def delete_project(pid: str, request: Request, confirm: str | None = None):
    """Chuyển dự án vào thùng rác (khôi phục được 7 ngày). Chỉ owner / admin. confirm: tên dự án người dùng gõ lại
    (bắt buộc khi bắt đăng nhập, để không xoá nhầm)."""
    from src.api.auth_routes import current_user

    p = _get(pid)
    if not _can_manage(request, p.members):
        raise HTTPException(403, {"code": "OWNER_ONLY", "message": "Chỉ owner hoặc admin xoá được dự án"})
    if get_settings().auth_required and (confirm or "").strip() != p.name.strip():
        raise HTTPException(422, {"code": "CONFIRM_NAME", "message": "Gõ đúng tên dự án để xác nhận xoá"})
    user = current_user(request)
    try:
        info = get_manager().delete(pid, by={"user_id": user.id, "name": user.name} if user else None)
    except ProjectError as e:
        raise _err(e) from e
    audit.record("project.delete", request, user, p, expires_at=info["expires_at"])
    return {"deleted": pid, "trash": info}


@projects_router.get("/{pid}/log/{step}")
def project_log(pid: str, step: str, lines: int = Query(80, ge=1, le=2000)):
    _get(pid)
    path = get_manager().dir(pid) / "logs" / f"{Path(step).name}.log"
    if not path.exists():
        return {"lines": []}
    return {"lines": path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]}


@projects_router.post("/{pid}/export")
def export_project(pid: str, request: Request, fmt: str = Query("nuscenes", alias="format"),
                   include_pending: bool = False):  # fmt: skip
    """format=nuscenes / kitti / waymo: nhãn 3D. coco / yolo / yolo_seg / voc / cvat: nhãn 2D (export_formats.py)."""
    res = _export(pid, fmt, include_pending)
    if res.get("duplicate"):
        return res  # không tạo file mới: không ghi nhật ký xuất
    audit.record("project.export", request, project=_get(pid), format=fmt, include_pending=include_pending,
                 file=Path(res.get("url", "")).name or None)  # fmt: skip
    return res


FORMATS_2D = ("coco", "yolo", "yolo_seg", "voc", "cvat")  # src/services/export_formats.py
EXPORT_INDEX = ".exports.json"  # trong <dự án>/exports: file -> dấu vân tay dữ liệu lúc xuất + số liệu trả về


def _export_fingerprint(store, fmt: str, include_pending: bool) -> str:
    """Dấu vân tay của dữ liệu đem xuất: định dạng + tuỳ chọn + nội dung mọi file nhãn 2D / 3D. Nhãn không đổi thì
    lần xuất sau cho ra đúng file cũ, không cần tạo thêm file."""
    import hashlib

    h = hashlib.sha1(f"{fmt}|{int(include_pending)}".encode())
    root = Path(store.root)
    for sub in ("frames", "frames3d"):
        d = root / sub
        for f in sorted(d.rglob("*.json")) if d.is_dir() else []:
            h.update(str(f.relative_to(root)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def _export(pid: str, fmt: str, include_pending: bool) -> dict:
    """Xuất; dữ liệu không đổi so với một lần xuất trước (file đó còn) thì trả lại file đó (duplicate=True)."""
    import json

    from src.services.fsutil import loads_lenient, write_text_atomic

    m = get_manager()
    exports = m.dir(pid) / "exports"
    index_path = exports / EXPORT_INDEX
    try:
        index = loads_lenient(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    except ValueError:
        index = {}
    index = {k: v for k, v in index.items() if (exports / k).is_file()}
    fp = _export_fingerprint(m.store(pid), fmt, include_pending)
    for file, rec in index.items():
        if rec.get("fp") == fp:
            return dict(rec.get("info") or {}, file=file, url=f"/api/v1/projects/{pid}/exports/{file}", duplicate=True)
    res = _export_new(pid, fmt, include_pending)
    file = Path(res.get("url", "")).name
    if file:
        index[file] = {"fp": fp, "info": {k: v for k, v in res.items() if k not in ("url", "file")}}
        write_text_atomic(index_path, json.dumps(index, ensure_ascii=False))
    return res


def _free_name(exports: Path, name: str) -> str:
    """Hai lần xuất trong cùng một giây: không ghi đè file trước, thêm -2, -3…"""
    stem, n = name[:-4], 2
    while (exports / name).exists():
        name, n = f"{stem}-{n}.zip", n + 1
    return name


def _export_new(pid: str, fmt: str, include_pending: bool) -> dict:
    p = _get(pid)
    m = get_manager()
    store = m.store(pid)
    exports = m.dir(pid) / "exports"
    if fmt == "kitti":
        if not p.stats.get("has_lidar"):
            raise HTTPException(409, {"code": "NO_3D", "message": "Dự án chỉ có dữ liệu 2D, hãy xuất COCO"})
        from src.services.export_kitti import export_kitti
        from src.services.privacy import image_loader
        from src.services.review import now_iso

        root, version = m.dataset(pid)
        name = _free_name(exports, f"kitti-{now_iso().replace(':', '').replace('-', '')[:15]}.zip")
        cfg = get_autolabel_config(get_settings().autolabel_config)
        try:
            info = export_kitti(store, root, version, MODEL3D, exports / name, include_pending=include_pending,
                                image_loader=image_loader(store, cfg.privacy))  # fmt: skip
        except ValueError as e:
            raise HTTPException(409, {"code": "NOTHING_TO_EXPORT", "message": str(e)}) from e
        return dict(info, url=f"/api/v1/projects/{pid}/exports/{name}")
    if fmt == "nuscenes":
        if not p.stats.get("has_lidar"):
            raise HTTPException(409, {"code": "NO_3D", "message": "Dự án chỉ có dữ liệu 2D, hãy xuất COCO"})
        from src.services.export_nusc import export_nuscenes
        from src.services.review import now_iso

        root, version = m.dataset(pid)
        name = _free_name(exports, f"nuscenes-{now_iso().replace(':', '').replace('-', '')[:15]}.zip")
        try:
            info = export_nuscenes(store, root, version, MODEL3D, exports / name, include_pending=include_pending)
        except ValueError as e:
            raise HTTPException(409, {"code": "NOTHING_TO_EXPORT", "message": str(e)}) from e
        return dict(info, url=f"/api/v1/projects/{pid}/exports/{name}")
    if fmt == "waymo":
        if not p.stats.get("has_lidar"):
            raise HTTPException(409, {"code": "NO_3D", "message": "Dự án chỉ có dữ liệu 2D, hãy xuất COCO"})
        from src.services.export_waymo import export_waymo
        from src.services.review import now_iso

        root, version = m.dataset(pid)
        name = _free_name(exports, f"waymo-{now_iso().replace(':', '').replace('-', '')[:15]}.zip")
        try:
            info = export_waymo(store, root, version, MODEL3D, exports / name, include_pending=include_pending)
        except ValueError as e:
            raise HTTPException(409, {"code": "NOTHING_TO_EXPORT", "message": str(e)}) from e
        return dict(info, url=f"/api/v1/projects/{pid}/exports/{name}")
    if fmt in FORMATS_2D:
        from src.services import ui_settings
        from src.services.export_coco_client import build_client_zip
        from src.services.exporter import NothingToExportError, export_dataset

        # config của dự án (gồm lớp người dùng thêm), không phải config mặc định
        cfg = ui_settings.with_classes(ui_settings.apply(get_autolabel_config(get_settings().autolabel_config),
                                                         ui_settings.load(store.root)), store.root)  # fmt: skip
        try:
            res = export_dataset(store, cfg)
        except NothingToExportError as e:
            raise HTTPException(409, {"code": "NOTHING_TO_EXPORT", "message": str(e)}) from e
        src_dir = store.exports_dir / res.export_id  # bản nội bộ (manifest, QA report...) giữ trong workspace
        name = _free_name(exports, f"{fmt.replace('_', '-')}-{res.export_id}.zip")
        root, _ = m.dataset(pid)
        info = build_client_zip(src_dir, store, root, cfg.privacy, exports / name, fmt=fmt)
        if not info["frames"]:
            (exports / name).unlink(missing_ok=True)
            raise HTTPException(409, {"code": "NOTHING_TO_EXPORT", "message": "Ảnh chưa làm mờ xong, thử lại sau ít phút"})
        return dict(info, file=name, url=f"/api/v1/projects/{pid}/exports/{name}")
    raise HTTPException(422, {"code": "FORMAT", "message": "Định dạng không hỗ trợ, chọn nuscenes, kitti, waymo (3D) hoặc "
                                                       + ", ".join(FORMATS_2D)})


@projects_router.get("/{pid}/exports")
def list_project_exports(pid: str):
    _get(pid)
    d = get_manager().dir(pid) / "exports"
    files = sorted(d.glob("*.zip"), key=lambda f: f.stat().st_mtime, reverse=True) if d.exists() else []
    return [dict(file=f.name, size=f.stat().st_size, url=f"/api/v1/projects/{pid}/exports/{f.name}") for f in files]


@projects_router.get("/{pid}/exports/{name}")
def download_project_export(pid: str, name: str):
    _get(pid)
    path = get_manager().dir(pid) / "exports" / Path(name).name
    if not path.exists() or path.suffix != ".zip":
        raise HTTPException(404, {"code": "FILE_NOT_FOUND", "message": name})
    return FileResponse(path, filename=path.name, media_type="application/zip")
