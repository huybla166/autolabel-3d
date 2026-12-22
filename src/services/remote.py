"""Chế độ remote: máy chủ web (không GPU, vd Railway) xếp hàng việc, máy có GPU chạy src/worker.py nhận việc.

Vòng đời một việc (một dự án):
    queued --claim--> processing (worker giữ việc bằng mã `lease`, gửi heartbeat kèm tiến độ)
           --result--> ready / error (máy chủ thay thư mục kết quả bằng bản worker gửi lên)
Worker im lặng quá settings.worker_lease_s thì việc được giao lại cho lần claim sau. Kết quả / heartbeat mang mã lease
cũ (worker bị giao lại việc) bị từ chối.

Việc gồm: run (các bước xử lý của dự án, ProjectManager.run) và relabel (áp dụng lại cài đặt, relabel_auto_frames).
Worker tải bản sao thư mục dự án (bundle), chạy, làm mờ trước mọi ảnh (privacy.warm_store), rồi gửi lại các thư mục kết
quả. File người dùng sửa trên máy chủ trong lúc chờ (cài đặt, khoá / chia việc) được giữ bản của máy chủ.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from src.services.fsutil import write_text_atomic
from src.services.projects import Project, ProjectError, ProjectManager

RESULT_DIRS = ("workspace", "dataset", "work3d", "logs")  # thư mục worker gửi lại (upload/ máy chủ đã có)
KEEP_SERVER_FILES = ("settings.json", "settings_users.json", "collab.json", "classes_extra.json")  # trong workspace/: bản của máy chủ thắng
# Ảnh của dự án: việc nền (áp dụng lại, lan truyền...) không đổi nên worker không gửi lại; máy chủ chuyển bản đang có sang
# bản mới (anon: gộp ảnh làm mờ mới worker gửi kèm với ảnh đã có)
CARRY = ("dataset", "workspace/videos", "workspace/anon")
HEARTBEAT_FIELDS = ("kind", "steps", "stats", "message")


def _now() -> float:
    return time.time()


def _check_lease(p: Project, lease: str) -> None:
    if p.status != "processing" or not lease or p.worker.get("lease") != lease:
        raise ProjectError("LEASE_LOST", "Việc đã được giao cho worker khác hoặc đã xong", 409)


WORKERS_FILE = "_workers.json"  # trong thư mục dự án gốc: worker nào hỏi việc lần cuối khi nào, cài được gì


def note_worker(m: ProjectManager, worker_id: str, caps: dict | None) -> None:
    """Ghi lại worker vừa hỏi việc và khả năng nó báo (vd lỗi cài DAM4SAM) để UI chỉ cho chọn việc worker làm được."""
    path = m.root / WORKERS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except ValueError:
        data = {}
    prev = data.get(worker_id[:64], {})
    data[worker_id[:64]] = {"seen_at": _now(), "caps": caps if caps is not None else prev.get("caps", {})}
    if prev.get("caps") == data[worker_id[:64]]["caps"] and _now() - float(prev.get("seen_at", 0)) < 60:
        return  # 5 s một lần: không ghi file mỗi lần hỏi
    m.root.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(data, ensure_ascii=False))


def live_workers(m: ProjectManager, within_s: float = 900) -> dict[str, dict]:
    """Worker đã hỏi việc trong within_s giây gần đây: {id: {seen_at, caps}}."""
    path = m.root / WORKERS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except ValueError:
        return {}
    return {k: v for k, v in data.items() if _now() - float(v.get("seen_at", 0)) <= within_s}


def cleanup_disk(m: ProjectManager) -> list[str]:
    """Dọn phần còn sót trên đĩa máy chủ khi nhận kết quả bị lỗi giữa chừng (vd hết chỗ): thư mục tạm result-*,
    _incoming/_old trong dự án, phiên tải lên của worker. Gọi khi máy chủ khởi động. Trả về các đường dẫn đã xoá."""
    gone = []
    if not m.root.exists():
        return gone
    for d in [*m.root.glob("result-*"), *m.root.glob("*/_incoming"), *m.root.glob("*/_old")]:
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
            gone.append(str(d))
    up = m.root / "_uploads"
    for d in up.iterdir() if up.is_dir() else []:
        try:
            owner = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("owner")
        except (OSError, ValueError):
            owner = "worker"
        if owner == "worker":  # worker gửi lại từ đầu khi có việc mới; phiên của người dùng giữ (họ có thể đang tải)
            shutil.rmtree(d, ignore_errors=True)
            gone.append(str(d))
    return gone


def claim(m: ProjectManager, worker_id: str, lease_s: int) -> Project | None:
    """Giao việc chờ lâu nhất (hoặc việc của worker đã im lặng quá lease_s) cho worker_id."""
    now = _now()
    with m._lock:
        for p in sorted(m.list(), key=lambda p: p.updated_at or p.created_at):
            stale = p.status == "processing" and now - float(p.worker.get("heartbeat_at", 0)) > lease_s
            if p.status == "queued" or stale:
                p.status = "processing"
                p.message = "Đang xử lý trên máy GPU"
                p.worker = {"id": worker_id[:64], "lease": uuid.uuid4().hex, "claimed_at": now, "heartbeat_at": now,
                            "progress": 0.0, "phase": "Đang tải dữ liệu về máy xử lý"}  # fmt: skip
                m.save(p)
                return p
    return None


def heartbeat(m: ProjectManager, pid: str, lease: str, update: dict) -> Project:
    """update: {project: {kind, steps, stats, message}, progress, phase}: tiến độ từ worker để UI hiển thị."""
    with m._lock:
        p = m.get(pid)
        _check_lease(p, lease)
        src = update.get("project") or {}
        if src:
            fresh = Project.model_validate({**p.model_dump(), **{k: src[k] for k in HEARTBEAT_FIELDS if k in src}})
            p.kind, p.steps, p.stats = fresh.kind, fresh.steps, fresh.stats
            p.message = fresh.message or "Đang xử lý trên máy GPU"
        if "progress" in update:
            p.worker["progress"] = max(0.0, min(1.0, float(update["progress"])))
        if "phase" in update:
            p.worker["phase"] = str(update["phase"])[:200]
        p.worker["heartbeat_at"] = _now()
        m.save(p)
        return p


def fail(m: ProjectManager, pid: str, lease: str, message: str) -> Project:
    """Worker không làm được việc (tải dữ liệu lỗi, thiếu thư viện...): dự án báo lỗi, người dùng bấm Chạy lại."""
    with m._lock:
        p = m.get(pid)
        _check_lease(p, lease)
        p.status, p.message, p.worker = "error", f"Máy xử lý báo lỗi: {message}"[:500], {}
        m.save(p)
        return p


SYNC_FILE = "_worker_sync.json"  # trong thư mục dự án: file worker đã ghi lên máy chủ -> mtime_ns lúc ghi


def _bundle_files(root: Path):
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root)
        if f.is_file() and rel.parts[0] not in ("_incoming", "_old", SYNC_FILE) and f.suffix != ".tmp":
            yield f, rel.as_posix()


def manifest(m: ProjectManager, pid: str) -> dict[str, list[int]]:
    """{đường dẫn: [cỡ, mtime_ns]} của mọi file dự án: worker giữ bản sao dự án, so với lần trước để chỉ tải phần đổi."""
    out = {}
    for f, rel in _bundle_files(m.dir(pid)):
        try:
            st = f.stat()
        except OSError:  # vừa bị xoá / thay
            continue
        out[rel] = [st.st_size, st.st_mtime_ns]
    return out


def build_bundle(m: ProjectManager, pid: str, paths: list[str] | None = None) -> Path:
    """Zip thư mục dự án (trừ phiên tải lên dở) để worker tải về; `paths`: chỉ các file này (worker đã có phần còn
    lại). Người gọi xoá file sau khi gửi."""
    root = m.dir(pid)
    want = None if paths is None else set(paths)
    fd, tmp = tempfile.mkstemp(prefix=f"{pid}-", suffix=".zip")
    import os

    os.close(fd)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:  # ảnh / video đã nén sẵn
        for f, rel in _bundle_files(root):
            if want is None or rel in want:
                try:
                    z.write(f, rel)
                except FileNotFoundError:  # vừa bị xoá: lần đồng bộ sau sẽ thấy
                    continue
    return Path(tmp)


def _safe_extract(z: zipfile.ZipFile, dest: Path, only_anon: bool = False) -> None:
    dest = dest.resolve()
    for info in z.infolist():
        if only_anon and info.filename != "project.json" and not info.filename.startswith("workspace/anon/"):
            raise ProjectError("BAD_RESULT", f"Phần ảnh làm mờ chỉ được chứa workspace/anon/: {info.filename}", 400)
        target = (dest / info.filename).resolve()
        if not target.is_relative_to(dest) or info.filename.startswith(("/", "\\")):
            raise ProjectError("BAD_RESULT", f"Đường dẫn lạ trong file kết quả: {info.filename}", 400)
        top = Path(info.filename).parts[0] if Path(info.filename).parts else ""
        if top not in (*RESULT_DIRS, "project.json"):
            raise ProjectError("BAD_RESULT", f"Thư mục lạ trong file kết quả: {top}", 400)
    z.extractall(dest)


def _apply_anon(m: ProjectManager, pid: str, p: Project, zip_path: Path) -> Project:
    """Phần cuối của việc "run" khi worker đã gửi nhãn trước (partial): chỉ thêm ảnh đã làm mờ vào workspace/anon/
    (không thay thư mục nhãn: người dùng có thể đã sửa nhãn trong lúc chờ), rồi trả việc."""
    root = m.dir(pid)
    incoming = root / "_incoming"
    shutil.rmtree(incoming, ignore_errors=True)
    incoming.mkdir()
    try:
        with zipfile.ZipFile(zip_path) as z:
            _safe_extract(z, incoming, only_anon=True)
        src = json.loads((incoming / "project.json").read_text(encoding="utf-8")) if (
            incoming / "project.json").exists() else {}  # fmt: skip
        anon = root / "workspace" / "anon"
        anon.mkdir(parents=True, exist_ok=True)
        for f in (incoming / "workspace" / "anon").glob("*") if (incoming / "workspace" / "anon").is_dir() else []:
            if f.is_file() and not (anon / f.name).exists():
                f.replace(anon / f.name)
    finally:
        shutil.rmtree(incoming, ignore_errors=True)
    status = src.get("status") if src.get("status") in ("ready", "error") else "ready"
    p.status, p.message, p.worker = status, src.get("message"), {}
    m.save(p)
    return p


def _carry_over(root: Path, incoming: Path) -> None:
    """Ảnh worker không gửi lại (CARRY): chuyển bản của máy chủ sang thư mục mới (đổi tên, không chép)."""
    for rel in CARRY:
        cur, new = root / rel, incoming / rel
        if not cur.exists():
            continue
        if not new.exists():
            new.parent.mkdir(parents=True, exist_ok=True)
            cur.rename(new)
        elif cur.is_dir():  # vd anon: worker gửi vài ảnh mới, giữ thêm ảnh cũ của máy chủ
            for f in cur.rglob("*"):
                t = new / f.relative_to(cur)
                if f.is_file() and not t.exists():
                    t.parent.mkdir(parents=True, exist_ok=True)
                    f.replace(t)


def apply_result(m: ProjectManager, pid: str, lease: str, zip_path: Path, partial: bool = False,
                 mode: str = "full", deleted: list[str] | None = None) -> Project:  # fmt: skip
    """Thay các thư mục kết quả của dự án bằng bản worker gửi; cập nhật project.json; trả việc.

    partial=True: nhãn đã xong, worker còn làm mờ phần ảnh còn lại: áp kết quả nhưng giữ việc (status processing, lease
    còn hiệu lực, worker.labels_ready) để người dùng mở dự án duyệt / sửa ngay. Sau đó worker gửi mode="anon": chỉ ảnh
    đã làm mờ, không đụng tới nhãn.

    mode="merge": chỉ các file worker đổi (việc nền, hoặc từng đợt kết quả trong lúc gán nhãn): ghi đè từng file, giữ
    file người dùng sửa trên máy chủ sau khi worker nhận việc (xem _apply_merge) — dự án không phải khoá trong lúc chờ."""
    with m._lock:
        p = m.get(pid)
        _check_lease(p, lease)
        if mode == "anon":
            return _apply_anon(m, pid, p, zip_path)
        if mode == "merge":
            return _apply_merge(m, pid, p, zip_path, partial, deleted or [])
        root = m.dir(pid)
        incoming = root / "_incoming"
        shutil.rmtree(incoming, ignore_errors=True)
        incoming.mkdir()
        try:
            with zipfile.ZipFile(zip_path) as z:
                _safe_extract(z, incoming)
            Path(zip_path).unlink(missing_ok=True)  # bớt chỗ đĩa trước khi chuyển thư mục
            src = json.loads((incoming / "project.json").read_text(encoding="utf-8")) if (
                incoming / "project.json").exists() else {}  # fmt: skip
            if (incoming / "workspace").is_dir():
                _carry_over(root, incoming)
            for name in KEEP_SERVER_FILES:
                cur = root / "workspace" / name
                if cur.exists() and (incoming / "workspace").is_dir():
                    shutil.copy2(cur, incoming / "workspace" / name)
            old = root / "_old"
            shutil.rmtree(old, ignore_errors=True)
            old.mkdir()
            m._stores.pop(pid, None)
            for name in RESULT_DIRS:
                if (incoming / name).exists():
                    if (root / name).exists():
                        (root / name).rename(old / name)
                    (incoming / name).rename(root / name)
            shutil.rmtree(old, ignore_errors=True)
        finally:
            shutil.rmtree(incoming, ignore_errors=True)
        status = src.get("status") if src.get("status") in ("ready", "error") else "ready"
        fresh = Project.model_validate({**p.model_dump(), **{k: src[k] for k in HEARTBEAT_FIELDS if k in src}})
        p.kind, p.steps, p.stats = fresh.kind, fresh.steps, fresh.stats
        if partial:
            p.worker.update(labels_ready=True, heartbeat_at=_now(), phase="Đã có nhãn, đang làm mờ các ảnh còn lại")
            p.message = "Đã duyệt được; máy xử lý đang làm mờ các ảnh còn lại"
        else:
            p.status, p.message, p.worker = status, src.get("message"), {}  # task giữ nguyên: UI hỏi /relabel thấy "xong"
        m.save(p)
        return p


def _load_sync(root: Path) -> dict[str, int]:
    try:
        return json.loads((root / SYNC_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _user_changed(target: Path, rel: str, since: float, sync: dict[str, int]) -> bool:
    """File trên máy chủ bị người dùng sửa sau khi worker nhận việc: mới hơn `since` và không phải bản worker ghi."""
    try:
        st = target.stat()
    except OSError:
        return False
    return st.st_mtime > since and sync.get(rel) != st.st_mtime_ns


def _check_rel(rel: str) -> str:
    parts = Path(rel).parts
    if not parts or rel.startswith(("/", "\\")) or ".." in parts or parts[0] not in RESULT_DIRS:
        raise ProjectError("BAD_RESULT", f"Đường dẫn lạ: {rel}", 400)
    return Path(rel).as_posix()


def _apply_merge(m: ProjectManager, pid: str, p: Project, zip_path: Path, partial: bool, deleted: list[str]) -> Project:
    """Gộp từng file worker gửi vào dự án (không thay cả thư mục). File người dùng đã sửa trên máy chủ kể từ lúc worker
    nhận việc thì giữ bản của người dùng; cài đặt / khoá (KEEP_SERVER_FILES) luôn giữ bản máy chủ. `deleted`: file worker
    đã xoá (vd nhãn bị thay), xoá theo nếu người dùng chưa sửa."""
    root = m.dir(pid)
    since = float(p.worker.get("claimed_at") or 0)
    sync = _load_sync(root)
    keep = {f"workspace/{n}" for n in KEEP_SERVER_FILES}
    incoming = root / "_incoming"
    shutil.rmtree(incoming, ignore_errors=True)
    incoming.mkdir()
    kept = 0
    try:
        with zipfile.ZipFile(zip_path) as z:
            _safe_extract(z, incoming)
        Path(zip_path).unlink(missing_ok=True)
        src = json.loads((incoming / "project.json").read_text(encoding="utf-8")) if (
            incoming / "project.json").exists() else {}  # fmt: skip
        for f in sorted(incoming.rglob("*")):
            rel = f.relative_to(incoming).as_posix()
            if not f.is_file() or rel == "project.json":
                continue
            target = root / rel
            if rel.startswith("workspace/anon/") and target.exists():  # ảnh làm mờ đặt tên theo nội dung: đã có là giống
                continue
            if (rel in keep and target.exists()) or _user_changed(target, rel, since, sync):
                kept += rel not in keep
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            f.replace(target)
            sync[rel] = target.stat().st_mtime_ns
        for rel in deleted:
            rel = _check_rel(rel)
            target = root / rel
            if target.is_file() and rel not in keep and not _user_changed(target, rel, since, sync):
                target.unlink()
                sync.pop(rel, None)
    finally:
        shutil.rmtree(incoming, ignore_errors=True)
    write_text_atomic(root / SYNC_FILE, json.dumps(sync))
    m._stores.pop(pid, None)
    fresh = Project.model_validate({**p.model_dump(), **{k: src[k] for k in HEARTBEAT_FIELDS if k in src}})
    p.kind, p.steps, p.stats = fresh.kind, fresh.steps, fresh.stats
    p.stats.pop("kept_user_edits", None)  # số của lần gộp này (không giữ số của việc trước)
    if kept:
        p.stats["kept_user_edits"] = kept
    if partial:
        p.worker.update(labels_ready=True, heartbeat_at=_now(), batches=int(p.worker.get("batches", 0)) + 1)
        p.message = "Đã duyệt được phần đã gán nhãn; máy xử lý đang làm tiếp"
    else:
        status = src.get("status") if src.get("status") in ("ready", "error") else "ready"
        p.status, p.message, p.worker = status, src.get("message"), {}
    m.save(p)
    return p
