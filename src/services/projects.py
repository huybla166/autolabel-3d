"""Dự án của end-user: nhận dữ liệu, xử lý nền (đổi định dạng -> nhãn 2D -> dự đoán 3D -> kiểm chứng 3D), theo dõi tiến độ.

Mỗi dự án một thư mục data/projects/<id>/:
    project.json    trạng thái + tiến độ từng bước
    upload/         file người dùng tải lên (giữ nguyên)
    dataset/        dữ liệu đã đổi sang nuScenes (v1.0-custom/ hoặc bảng gốc của zip nuScenes) — dự án có LiDAR
    workspace/      frame, nhãn, log sửa, export (WorkspaceStore) — UI duyệt đọc ở đây
    work3d/         file info / dự đoán của tools3d/run3d.py (môi trường MMDetection3D riêng)
    logs/           log từng bước

Các bước chạy lần lượt trên một luồng nền (một GPU, detector không an toàn khi chạy song song). Bước nào cũng làm
tiếp được: chạy lại dự án chỉ làm phần còn thiếu.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.models.qa_config import AutoLabelConfig
from src.services import ingest
from src.services.fsutil import write_text_atomic
from src.services.store import WorkspaceStore

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
StepStatus = Literal["pending", "running", "done", "skipped", "error"]
STEP_LABEL = {
    "ingest": "Nhận dữ liệu",
    "label2d": "Gán nhãn 2D + QA",
    "predict3d": "Dự đoán 3D",
    "fuse2d": "Gộp box 3D vào nhãn 2D",
    "verify3d": "Kiểm chứng 3D bằng camera",
}
STEPS = {
    "video": ["ingest", "label2d"],
    "images": ["ingest", "label2d"],
    "nuscenes": ["ingest", "label2d", "predict3d", "fuse2d", "verify3d"],
    "kitti": ["ingest", "label2d", "predict3d", "fuse2d", "verify3d"],
    "lidar_cam": ["ingest", "label2d", "predict3d", "fuse2d", "verify3d"],
}
TRASH_DAYS = 7  # dự án bị xoá nằm trong thùng rác bao lâu trước khi xoá hẳn
MODEL3D = "ensemble"  # tên "mô hình" 3D của dự án trong workspace (frames3d/ensemble)
# Cấu hình 3D chọn thêm được trên ô "Mô hình 3D" của màn hình 3D trong dự án (ngoài bản mặc định "ensemble"): tên frame
# 3D -> tham số -m của tools3d/run3d.py predict (nhiều mô hình: gộp; mọi cấu hình đều tinh chỉnh theo track). Chọn lần đầu
# thì chạy dự đoán rồi tạo frame (POST /3d/models/{tên}/build). Số liệu từng cấu hình: eval/results/det3d_strong.md
_ENSEMBLE4 = ["centerpoint_voxel", "centerpoint_pillar", "ssn", "pointpillars"]  # = ENSEMBLE4 của tools3d/run3d.py
COMBOS3D: dict[str, dict] = {
    "bevfusion_track": dict(label="BEVFusion + track", sensor="LiDAR + Camera", models=["bevfusion"]),
    "transfusion_l_track": dict(label="TransFusion-L + track", sensor="LiDAR", models=["transfusion_l"]),
    "transfusion_bevfusion": dict(
        label="TransFusion-L + BEVFusion + track", sensor="LiDAR + Camera", models=["transfusion_l", "bevfusion"]
    ),  # fmt: skip
    "ensemble4": dict(
        label="PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + track", sensor="LiDAR", models=_ENSEMBLE4
    ),
    "ensemble4_bevfusion": dict(
        label="PointPillars + SSN + CenterPoint pillar + CenterPoint voxel + BEVFusion + track",
        sensor="LiDAR + Camera",
        models=[*_ENSEMBLE4, "bevfusion"],
    ),  # fmt: skip
}


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ProjectStep(BaseModel):
    name: str
    label: str
    status: StepStatus = "pending"
    progress: float = 0.0
    message: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class ProjectOptions(BaseModel):
    tta: bool = False  # 3D: thêm 3 lượt lật trục (chậm ~4 lần, chính xác hơn)
    sequential: bool = False  # bộ ảnh: True = frame liên tiếp ~10 fps (gán nhãn 1/5 ảnh, còn lại lan truyền)
    max_frames: int | None = None  # giới hạn số frame (thử nhanh)
    # Dự án có LiDAR: cho duyệt / xuất nhãn 2D (tab Ảnh) bên cạnh 3D. False = chỉ tab 3D (bước 2D vẫn chạy ngầm để
    # kiểm chứng box 3D bằng camera). None = dự án tạo trước khi có tuỳ chọn này: giữ như cũ (có tab 2D)
    export_2d: bool | None = None


class Project(BaseModel):
    id: str
    name: str
    kind: str | None = None  # None: chưa nhận dạng (tự nhận khi xử lý)
    status: Literal["queued", "processing", "ready", "error"] = "queued"
    message: str | None = None
    created_at: str
    updated_at: str | None = None
    options: ProjectOptions = Field(default_factory=ProjectOptions)
    uploads: list[str] = Field(default_factory=list)
    steps: list[ProjectStep] = Field(default_factory=list)
    stats: dict = Field(default_factory=dict)  # frames, scenes, cameras, has_lidar, version, video_id...
    # Nhiều người dùng: [{user_id, role}] (owner | reviewer | annotator); rỗng = dự án cũ, ai cũng vào được
    members: list[dict] = Field(default_factory=list)
    # Dự án mẫu (admin bật): mọi tài khoản đã đăng nhập thấy và xem được, chỉ thành viên / admin sửa được
    public: bool = False
    # Chế độ remote (src/services/remote.py): việc đang chờ worker GPU làm — run (các bước xử lý) | relabel (áp dụng lại
    # cài đặt) | propagate (lan truyền chạy GPU, vd DAM4SAM) | build3d (thêm mô hình 3D) | eval_temporal (đánh giá
    # trước / sau) | anon (chỉ làm mờ lại ảnh khi cách làm mờ đổi) — tham số của việc (task_args), worker đang giữ việc {id, lease, heartbeat_at, progress, phase}
    task: Literal["run", "relabel", "propagate", "build3d", "eval_temporal", "anon"] = "run"
    task_args: dict = Field(default_factory=dict)
    worker: dict = Field(default_factory=dict)


class ProjectError(ValueError):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code = code
        self.status = status


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()[:24]
    return f"p-{s or 'du-an'}-{uuid.uuid4().hex[:6]}"


def eta_text(seconds: float) -> str:
    """Thời gian còn lại cho thẻ dự án: "còn ~5 phút", "còn ~1 giờ 20 phút", "sắp xong"."""
    minutes = round(seconds / 60)
    if minutes < 1:
        return "sắp xong"
    if minutes < 60:
        return f"còn ~{minutes} phút"
    return f"còn ~{minutes // 60} giờ {minutes % 60} phút" if minutes % 60 else f"còn ~{minutes // 60} giờ"


def friendly_warning(line: str) -> str:
    """Dòng "Cảnh báo: ..." của run3d.py -> câu ngắn có dấu ⚠ cho thẻ dự án."""
    text = line.split(":", 1)[1].strip() if line.lower().startswith("cảnh báo") else line.strip()
    if "sweep" in text:
        n = re.match(r"(\d+/\d+) keyframe", text)
        return f"⚠ {n.group(1) + ' keyframe' if n else 'Dữ liệu'} thiếu sweep LiDAR: box 3D kém chính xác hơn."
    return "⚠ " + text


def count_missing_sweeps(root: Path, version: str) -> tuple[int, int]:
    """(số keyframe LiDAR thiếu lần quét liền trước, tổng keyframe LiDAR) — cùng cách đếm với tools3d/run3d.py. Thiếu =
    bảng ghi lần quét trước mà không có dòng / file, hoặc bảng bỏ trống `prev` (zip đã cắt sweep) dù keyframe không phải
    keyframe đầu scene (keyframe đầu scene vốn không có lần quét trước)."""
    rows = json.loads((Path(root) / version / "sample_data.json").read_text(encoding="utf-8"))
    first = {s["token"] for s in json.loads((Path(root) / version / "sample.json").read_text(encoding="utf-8"))
             if not s.get("prev")}  # fmt: skip
    by_token = {r["token"]: r for r in rows}
    keys = [r for r in rows if r.get("is_key_frame") and "/LIDAR_TOP/" in "/" + r["filename"].replace("\\", "/")]
    def missing(prev: str) -> bool:  # bảng không có dòng của lần quét trước, hoặc có mà thiếu file
        return prev not in by_token or not (Path(root) / by_token[prev]["filename"]).exists()

    short = sum(1 for r in keys if (missing(r["prev"]) if r.get("prev") else r.get("sample_token") not in first))
    return short, len(keys)


class ProjectManager:
    def __init__(self, root: str | Path, config_loader, mm3d_python: str = "", models3d: list[str] | None = None,
                 predict_args: list[str] | None = None, remote: bool = False):  # fmt: skip
        # remote: máy chủ không tự xử lý, chỉ xếp hàng cho worker có GPU (src/services/remote.py)
        self.remote = remote
        self.root = Path(root).resolve()  # tiến trình 3D chạy với cwd = gốc repo: đường dẫn phải tuyệt đối
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_loader = config_loader  # () -> AutoLabelConfig
        self.mm3d_python = mm3d_python
        # Lệnh 3D chạy bằng subprocess với danh sách tham số (không qua shell), và các giá trị này chỉ đến từ cấu hình
        # máy chủ (.env / code), không từ người dùng; vẫn kiểm tra để một cấu hình sai không thành tham số lạ
        for name in models3d or []:
            if not re.fullmatch(r"[a-z0-9_]+", name):
                raise ValueError(f"Tên mô hình 3D không hợp lệ: {name!r}")
        self.models3d = models3d  # None: run3d.py tự chọn (BEVFusion nếu đủ 6 camera, không thì TransFusion-L)
        self.predict_args = predict_args or []
        self._lock = threading.RLock()
        self._stores: dict[str, WorkspaceStore] = {}
        self._queue: queue.Queue[str] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._queued: set[str] = set()

    # ---------------------------------------------------------------- đường dẫn
    def dir(self, pid: str) -> Path:
        if not re.fullmatch(r"p-[a-z0-9-]{1,40}", pid or ""):
            raise ProjectError("INVALID_PROJECT_ID", f"Mã dự án không hợp lệ: {pid}", 400)
        return self.root / pid

    def store(self, pid: str) -> WorkspaceStore:
        with self._lock:
            if pid not in self._stores:
                self._stores[pid] = WorkspaceStore(self.dir(pid) / "workspace")
            return self._stores[pid]

    def dataset(self, pid: str) -> tuple[Path, str]:
        p = self.get(pid)
        ds = self.dir(pid) / "dataset"
        return Path(p.stats.get("dataroot") or ds), p.stats.get("version", "v1.0-custom")

    # ---------------------------------------------------------------- CRUD
    def _path(self, pid: str) -> Path:
        return self.dir(pid) / "project.json"

    def get(self, pid: str) -> Project:
        path = self._path(pid)
        if not path.exists():
            raise ProjectError("PROJECT_NOT_FOUND", f"Không tìm thấy dự án {pid}", 404)
        return self._migrate(Project.model_validate_json(path.read_text(encoding="utf-8")))

    def _migrate(self, p: Project) -> Project:
        """Dự án nuScenes chạy trước khi sửa cảnh báo thiếu sweep (đếm nhầm keyframe đầu scene): đếm lại từ bảng trên
        đĩa, thay câu cũ bằng câu ngắn hoặc bỏ hẳn. Làm một lần (stats.sweeps_checked) rồi lưu."""
        step = next((s for s in p.steps if s.name == "predict3d" and s.status == "done"), None)
        if step is None or p.kind != "nuscenes" or p.status not in ("ready", "error") or p.stats.get("sweeps_checked", 0) >= 2:
            return p
        root = Path(p.stats.get("dataroot") or self.dir(p.id) / "dataset")
        try:
            short, total = count_missing_sweeps(root, p.stats.get("version", "v1.0-custom"))
        except (OSError, ValueError, KeyError) as e:
            log.warning("Không đếm lại được sweep của %s: %s", p.id, e)
            return p
        if step.message is None or "sweep" in step.message or "lượt quét" in step.message:  # giữ cảnh báo khác
            step.message = friendly_warning(f"Cảnh báo: {short}/{total} keyframe không có sweep LiDAR") if short else None
        p.stats["sweeps_checked"] = 2  # 2: đếm cả bảng bỏ trống prev
        self.save(p)
        return p

    def save(self, p: Project) -> None:
        with self._lock:
            p.updated_at = now_iso()
            path = self._path(p.id)
            write_text_atomic(path, p.model_dump_json(indent=1))  # thay file có thử lại (UI có thể đang đọc project.json)

    def list(self) -> list[Project]:
        out = []
        for d in sorted(self.root.iterdir()) if self.root.exists() else []:
            if (d / "project.json").exists():
                try:
                    out.append(self._migrate(Project.model_validate_json((d / "project.json").read_text(encoding="utf-8"))))
                except ValueError:
                    log.warning("Bỏ qua dự án hỏng %s", d.name)
        return sorted(out, key=lambda p: p.created_at, reverse=True)

    def create(self, name: str, uploads: list[Path], kind: str | None = None,
               options: ProjectOptions | None = None) -> Project:  # fmt: skip
        """uploads: file đã lưu tạm; được chuyển vào thư mục dự án."""
        if kind not in (None, "auto", *ingest.KINDS):
            raise ProjectError("INVALID_KIND", f"Loại dữ liệu không hợp lệ: {kind}")
        if not uploads:
            raise ProjectError("NO_FILES", "Chưa chọn file nào")
        pid = slug(name)
        up = self.dir(pid) / "upload"
        up.mkdir(parents=True, exist_ok=True)
        names = []
        for f in uploads:
            dest = up / Path(f.name).name
            shutil.move(str(f), dest)
            names.append(dest.name)
        p = Project(id=pid, name=self.unique_name(" ".join(name.split()) or pid),
                    kind=None if kind in (None, "auto") else kind, created_at=now_iso(),
                    options=options or ProjectOptions(), uploads=names)  # fmt: skip
        self.save(p)
        return p

    def rename(self, pid: str, name: str) -> Project:
        """Đổi tên hiển thị. Không đổi khi dự án đang xử lý: tiến trình nền giữ bản Project riêng và sẽ ghi đè tên."""
        name = " ".join(name.split())
        if not name:
            raise ProjectError("BAD_NAME", "Tên dự án không được để trống", 422)
        p = self.get(pid)
        if p.status in ("queued", "processing"):
            raise ProjectError("PROJECT_BUSY", "Dự án đang xử lý, chờ xong rồi đổi tên", 409)
        p.name = self.unique_name(name, exclude=pid)
        self.save(p)
        return p

    def unique_name(self, name: str, exclude: str | None = None) -> str:
        """Tên chưa dự án nào dùng; trùng thì thêm số như Windows: "scene-0001 (2)", "scene-0001 (3)"…"""
        taken = {p.name.casefold() for p in self.list() if p.id != exclude}
        if name.casefold() not in taken:
            return name
        base = re.sub(r" \(\d+\)$", "", name)
        n = 2
        while f"{base} ({n})".casefold() in taken:
            n += 1
        return f"{base} ({n})"

    # ---------------------------------------------------------------- thùng rác
    # Xoá dự án = chuyển cả thư mục vào <projects>/.trash/<id>/ (kèm trash.json: ai xoá, lúc nào). Khôi phục được trong
    # TRASH_DAYS ngày; quá hạn thì tự xoá hẳn (purge_trash, gọi mỗi lần xoá / xem thùng rác).
    def trash_dir(self) -> Path:
        return self.root / ".trash"

    def delete(self, pid: str, by: dict | None = None) -> dict:
        """Chuyển dự án vào thùng rác. by: {user_id, name} người xoá. Trả về thông tin mục trong thùng rác."""
        p = self.get(pid)
        if p.status == "processing":
            raise ProjectError("PROJECT_BUSY", "Dự án đang xử lý, chờ xong rồi xoá", 409)
        with self._lock:
            self._stores.pop(pid, None)
            self._queued.discard(pid)
            dst = self.trash_dir() / pid
            if dst.exists():  # cùng mã đã từng bị xoá (rồi khôi phục): bản cũ trong thùng rác bỏ đi
                shutil.rmtree(dst, ignore_errors=True)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(self.dir(pid)), str(dst))
            meta = {"id": pid, "name": p.name, "kind": p.kind, "deleted_at": now_iso(), "deleted_by": by or {},
                    "members": p.members, "created_at": p.created_at}  # fmt: skip
            (dst / "trash.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        self.purge_trash()
        return self._trash_view(meta)

    def _trash_view(self, meta: dict) -> dict:
        deleted = datetime.fromisoformat(meta["deleted_at"])
        return {**meta, "expires_at": (deleted + timedelta(days=TRASH_DAYS)).isoformat(timespec="seconds")}

    def list_trash(self) -> list[dict]:
        self.purge_trash()
        out = []
        for d in sorted(self.trash_dir().iterdir()) if self.trash_dir().exists() else []:
            meta = d / "trash.json"
            if meta.exists():
                try:
                    out.append(self._trash_view(json.loads(meta.read_text(encoding="utf-8"))))
                except (ValueError, KeyError):
                    log.warning("Bỏ qua mục hỏng trong thùng rác: %s", d.name)
        return sorted(out, key=lambda m: m["deleted_at"], reverse=True)

    def trash_meta(self, pid: str) -> dict:
        self.dir(pid)  # kiểm tra mã hợp lệ (chặn ../)
        meta = self.trash_dir() / pid / "trash.json"
        if not meta.exists():
            raise ProjectError("TRASH_NOT_FOUND", "Không tìm thấy dự án trong thùng rác, có thể đã quá 7 ngày", 404)
        return self._trash_view(json.loads(meta.read_text(encoding="utf-8")))

    def restore(self, pid: str) -> Project:
        meta = self.trash_meta(pid)
        with self._lock:
            if self.dir(pid).exists():
                raise ProjectError("PROJECT_EXISTS", "Đã có dự án trùng mã nên không khôi phục được", 409)
            src = self.trash_dir() / pid
            (src / "trash.json").unlink(missing_ok=True)
            shutil.move(str(src), str(self.dir(pid)))
        p = self.get(pid)
        name = self.unique_name(p.name, exclude=pid)  # trong lúc nằm thùng rác có thể đã có dự án mới cùng tên
        if p.status in ("queued", "processing"):  # bị xoá giữa chừng: chạy lại phần còn thiếu
            p.status, p.message = "error", "Đã khôi phục, bấm Thử lại để làm tiếp"
        if name != p.name or p.status == "error":
            p.name = name
            self.save(p)
        log.info("Khôi phục dự án %s (%s)", pid, meta.get("name"))
        return p

    def purge(self, pid: str) -> dict:
        """Xoá hẳn một dự án trong thùng rác."""
        meta = self.trash_meta(pid)
        shutil.rmtree(self.trash_dir() / pid, ignore_errors=True)
        return meta

    def purge_trash(self, now: datetime | None = None) -> list[str]:
        """Xoá hẳn các mục quá TRASH_DAYS ngày. Trả về mã đã xoá."""
        now = now or datetime.now(UTC)
        gone = []
        for d in list(self.trash_dir().iterdir()) if self.trash_dir().exists() else []:
            try:
                meta = json.loads((d / "trash.json").read_text(encoding="utf-8"))
                if now - datetime.fromisoformat(meta["deleted_at"]) > timedelta(days=TRASH_DAYS):
                    shutil.rmtree(d, ignore_errors=True)
                    gone.append(d.name)
            except (OSError, ValueError, KeyError):
                continue
        return gone

    # ---------------------------------------------------------------- hàng đợi
    def enqueue(self, pid: str, task: str = "run", args: dict | None = None) -> Project:
        p = self.get(pid)
        if self.remote:  # chỉ ghi trạng thái chờ; worker nhận việc qua POST /api/v1/worker/claim
            with self._lock:
                if p.status == "processing":
                    if p.task == task:
                        return p
                    raise ProjectError("PROJECT_BUSY", "Dự án đang xử lý, chờ xong rồi chạy lại", 409)
                p.status, p.task, p.task_args, p.worker = "queued", task, dict(args or {}), {}
                p.message = "Đang chờ máy xử lý (GPU) nhận việc"
                self.save(p)
            return p
        with self._lock:
            if pid in self._queued:
                return p
            self._queued.add(pid)
            p.status, p.message = "queued", "Đang chờ tới lượt xử lý"
            self.save(p)
            self._queue.put(pid)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._work, name="project-worker", daemon=True)
                self._worker.start()
        return p

    def resume(self) -> list[str]:
        """Khi server khởi động: dự án đang chờ / đang xử lý dở được xếp hàng lại (các bước làm tiếp được)."""
        pending = [p.id for p in self.list() if p.status in ("queued", "processing")]
        if self.remote:  # việc nằm sẵn trong project.json, worker tự nhận lại (hết hạn giữ việc thì giao lại)
            return pending
        for pid in pending:
            self.enqueue(pid)
        return pending

    def _work(self) -> None:
        while True:
            pid = self._queue.get()
            try:
                self.run(pid)
            except Exception:  # không để lỗi của một dự án làm chết luồng nền
                log.exception("Dự án %s lỗi", pid)
            finally:
                with self._lock:
                    self._queued.discard(pid)
                self._queue.task_done()

    def wait_idle(self, timeout: float = 600) -> None:
        """Chờ hàng đợi trống (dùng trong test)."""
        t0 = time.time()
        while (self._queued or not self._queue.empty()) and time.time() - t0 < timeout:
            time.sleep(0.05)

    # ---------------------------------------------------------------- chạy các bước
    def _step(self, p: Project, name: str) -> ProjectStep:
        return next(s for s in p.steps if s.name == name)

    def _set(self, p: Project, name: str, **kw) -> None:
        st = self._step(p, name)
        for k, v in kw.items():
            setattr(st, k, v)
        self.save(p)

    def run(self, pid: str) -> Project:
        from src.services.video import _PROCESS_LOCK

        p = self.get(pid)
        p.status, p.message = "processing", None
        if p.kind is None:
            try:
                p.kind = self._detect_kind(p)
            except ingest.IngestError as e:
                p.status, p.message = "error", str(e)
                self.save(p)
                return p
        names = STEPS[p.kind]
        old = {s.name: s for s in p.steps}
        p.steps = [old.get(n) or ProjectStep(name=n, label=STEP_LABEL[n]) for n in names]
        self.save(p)
        from src.services import ui_settings

        config = ui_settings.apply(self.config_loader(), ui_settings.load(self.store(pid).root))  # tab ⚙ Cài đặt
        for name in names:
            st = self._step(p, name)
            if st.status in ("done", "skipped"):
                continue
            self._set(p, name, status="running", progress=0.0, message=None, started_at=now_iso(), finished_at=None)
            try:
                with _PROCESS_LOCK:  # dùng chung khoá GPU với video tải lên ở chế độ cũ
                    result = getattr(self, f"_do_{name}")(p, config)
                if isinstance(result, tuple):  # ("done", cảnh báo): xong nhưng có điều người dùng cần biết
                    status, msg = result
                else:
                    status, msg = ("skipped", result) if isinstance(result, str) else ("done", None)
                self._set(p, name, status=status, progress=1.0, message=msg, finished_at=now_iso())
            except Exception as e:
                log.exception("Dự án %s, bước %s lỗi", pid, name)
                from src.services.detectors import MissingPackagesError

                msg = str(e) if isinstance(e, MissingPackagesError) else f"{type(e).__name__}: {e}"
                self._set(p, name, status="error", message=msg, finished_at=now_iso())
                p.status, p.message = "error", f"{STEP_LABEL[name]}: {e}"
                self.save(p)
                return p
        p.status, p.message = "ready", None
        self.save(p)
        return p

    def _progress(self, p: Project, name: str):
        last = [0.0]

        def cb(done: int, total: int) -> None:
            now = time.time()
            if now - last[0] < 0.5 and done < total:  # không ghi project.json quá dày
                return
            last[0] = now
            self._set(p, name, progress=round(done / max(total, 1), 3), message=f"{done}/{total}")

        return cb

    def _detect_kind(self, p: Project) -> str:
        up = self.dir(p.id) / "upload"
        files = [up / n for n in p.uploads]
        if len(files) == 1 and ingest.is_archive(files[0].name):
            tmp = self.dir(p.id) / "extracted"
            if not tmp.exists():
                ingest.safe_extract(files[0], tmp)
            return ingest.detect_kind(tmp)
        return ingest.detect_kind(up)

    def _source_dir(self, p: Project) -> Path:
        up = self.dir(p.id) / "upload"
        files = [up / n for n in p.uploads]
        if len(files) == 1 and ingest.is_archive(files[0].name):
            tmp = self.dir(p.id) / "extracted"
            if not tmp.exists():
                ingest.safe_extract(files[0], tmp)
            return tmp
        return up

    # ---- bước 1: nhận dữ liệu
    def _do_ingest(self, p: Project, config: AutoLabelConfig):
        from src.services import video as video_service

        store = self.store(p.id)
        src = self._source_dir(p)
        ds = self.dir(p.id) / "dataset"
        prog = self._progress(p, "ingest")
        if p.kind == "video":
            vid = next(f for f in sorted(src.rglob("*")) if f.suffix.lower() in ingest.VIDEO_EXT)
            rec = video_service.import_video(store, config, vid, vid.name, config.detection.detectors,
                                             max_frames=p.options.max_frames, progress=prog)  # fmt: skip
            p.stats.update(video_id=rec.video_id, frames=len(rec.timeline), has_lidar=False,
                           keyframes=sum(1 for e in rec.timeline if e.sample_token))  # fmt: skip
        elif p.kind == "images":
            files = ingest.image_files(src)
            if p.options.max_frames:
                files = files[: p.options.max_frames]
            rec = video_service.import_images(store, config, files, p.name, config.detection.detectors,
                                              sequential=p.options.sequential)  # fmt: skip
            p.stats.update(video_id=rec.video_id, frames=len(rec.timeline), has_lidar=False,
                           keyframes=sum(1 for e in rec.timeline if e.sample_token))  # fmt: skip
        elif p.kind == "nuscenes":
            found = ingest.find_nuscenes(src)
            if not found:
                raise ingest.IngestError("Không thấy bảng nuScenes (thư mục v1.0-*/ có scene.json)")
            root, version = found
            if ds.exists():
                shutil.rmtree(ds)
            shutil.move(str(root), ds)  # dataset/ = dataroot (samples/, sweeps/, v1.0-*/)
            p.stats.update(version=version, has_lidar=True, has_poses=True, **self._count(ds, version))
        else:
            from src.services.ingest import kitti, lidarcam

            if ds.exists():
                shutil.rmtree(ds)
            conv = kitti.convert if p.kind == "kitti" else lidarcam.convert
            kw = {"calib_refine": config.calib_refine} if p.kind == "lidar_cam" else {}
            info = conv(src, ds, "v1.0-custom", max_frames=p.options.max_frames,
                        progress=lambda n: self._set(p, "ingest", message=f"{n} frame"), **kw)  # fmt: skip
            p.stats.update(info)
            p.stats.setdefault("has_poses", p.kind == "kitti")
        extracted = self.dir(p.id) / "extracted"
        if extracted.exists() and p.kind in ("nuscenes", "kitti", "lidar_cam"):
            shutil.rmtree(extracted, ignore_errors=True)  # đã chuyển / đổi xong, bỏ bản giải nén
        prog(1, 1)
        self.save(p)
        warn = [f"{c} lệch ~{v['moved_deg']:.1f}°" + (" (đã thay bằng ngoại vi tinh chỉnh)" if v["applied"] else "")
                for c, v in p.stats.get("calib_check", {}).items() if v.get("warning")]  # fmt: skip
        if warn:
            return ("done", "Hiệu chuẩn LiDAR-camera trong calib.json có thể lệch: " + "; ".join(warn)
                    + ". Kiểm tra lại lidar_to_camera (xem eval/results/calib/README.md).")  # fmt: skip
        return None

    @staticmethod
    def _count(ds: Path, version: str) -> dict:
        t = ds / version
        scenes = json.loads((t / "scene.json").read_text())
        samples = json.loads((t / "sample.json").read_text())
        return dict(scenes=len(scenes), frames=len(samples))

    # ---- bước 2: nhãn 2D
    def _do_label2d(self, p: Project, config: AutoLabelConfig):
        from src.services import video as video_service
        from src.services.detectors import MissingPackagesError, missing_core, missing_packages

        missing = missing_packages(config.detection.detectors) + missing_core()
        if missing:  # kiểm tra trước khi đụng tới dữ liệu, để thông báo rõ và "Chạy lại" sau khi cài là xong
            raise MissingPackagesError(missing)

        store = self.store(p.id)
        prog = self._progress(p, "label2d")
        if p.kind in ("video", "images"):
            from src.services.detectors import DetectorEnsemble

            ens = DetectorEnsemble(config, store.root / "cache" / "detections")
            vid = p.stats["video_id"]
            video_service._process_video(store, ens, config, vid, progress=prog)  # đã giữ khoá GPU ở run()
            rec = store.load_video(vid)
            if rec is not None and rec.status == "error":
                raise RuntimeError(rec.message)
            return None
        from src.services.nuscenes_data import NuScenesMini
        from src.services.pipeline import AutoLabelPipeline

        root, version = self.dataset(p.id)
        data = NuScenesMini(root, version)
        pipe = AutoLabelPipeline(data, store, config)
        done = pipe.run(limit=p.options.max_frames, progress=prog)
        p.stats["frames2d"] = len(store.frame_ids())
        self.save(p)
        return None if done or store.frame_ids() else "Không có keyframe có CAM_FRONT"

    # ---- bước 3: dự đoán 3D (môi trường MMDetection3D riêng)
    def mm3d(self) -> Path | None:
        if self.mm3d_python:
            py = Path(self.mm3d_python).absolute()  # absolute, không resolve: python của venv là symlink
            return py if py.exists() else None
        for cand in (ROOT / ".venv-mm3d" / "Scripts" / "python.exe", ROOT / ".venv-mm3d" / "bin" / "python"):
            if cand.exists():
                return cand
        return None

    def _do_predict3d(self, p: Project, config: AutoLabelConfig):
        py = self.mm3d()
        if py is None:
            return "Chưa cài môi trường 3D (.venv-mm3d, xem tools3d/README.md): dự án chỉ có nhãn 2D"
        root, version = self.dataset(p.id)
        work = self.dir(p.id) / "work3d"
        out = work / "preds.json"
        if out.exists():
            return None
        self._set(p, "predict3d", message="Đang nạp mô hình 3D…")
        warn = self.run_predict3d(p, self.models3d, out, lambda frac: self._set(p, "predict3d", progress=frac),
                                  on_status=lambda msg: self._set(p, "predict3d", message=msg))  # fmt: skip
        if warn:  # cảnh báo của run3d.py (vd. thiếu sweep LiDAR): hiện trên thẻ dự án bằng câu ngắn
            log.warning("%s: %s", p.id, warn)
            return ("done", friendly_warning(warn))
        return None

    def run_predict3d(self, p: Project, models: list[str] | None, out: Path, on_progress, log_name: str = "predict3d",
                      on_status=None) -> str | None:  # fmt: skip
        """Chạy tools3d/run3d.py predict cho dự án, ghi dự đoán vào out. models None: run3d.py tự chọn (và tự lùi khi
        lỗi). on_progress(0..1); on_status(câu ngắn cho thẻ dự án, vd. "còn ~5 phút"). Trả về dòng "Cảnh báo:" cuối của
        run3d.py nếu có; lỗi thì RuntimeError."""
        py = self.mm3d()
        if py is None:
            raise RuntimeError("Chưa cài môi trường 3D (.venv-mm3d, xem tools3d/README.md)")
        root, version = self.dataset(p.id)
        work = self.dir(p.id) / "work3d"
        cmd = [str(py), str(ROOT / "tools3d" / "run3d.py"), "predict", "--dataroot", str(root), "--version", version,
               "--work", str(work), "--out", str(out)]  # fmt: skip
        if models:
            cmd += ["-m", *models]
        if p.options.tta:
            cmd.append("--tta")
        if not p.stats.get("has_poses", True):
            cmd += ["--max-sweeps", "0"]  # không có tư thế xe: gộp các lần quét trước sẽ bị nhoè khi xe chạy
        cmd += self.predict_args
        n_runs = len(models or [1])  # run3d.py in số lượt thật ở dòng "Mô hình 3D: ... (N lượt)"
        logs = self.dir(p.id) / "logs"
        logs.mkdir(exist_ok=True)
        done_runs, tail, warn = 0, [], None
        with open(logs / f"{log_name}.log", "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"))  # fmt: skip
            for line in proc.stdout:
                lf.write(line)
                lf.flush()  # nút "Xem log" đọc file này trong lúc đang chạy
                tail = (tail + [line.rstrip()])[-15:]
                if line.startswith("Cảnh báo:"):
                    warn = line.strip()
                plan = re.match(r"Mô hình 3D: .*\((\d+) lượt\)", line)
                if plan:  # in lại khi mô hình mạnh lỗi và run3d.py chuyển sang phương án dự phòng
                    n_runs, done_runs = max(int(plan.group(1)), 1), 0
                m = re.search(r"Epoch\(test\)\s*\[\s*(\d+)/(\d+)\]", line)
                if m:
                    frac = (done_runs + int(m.group(1)) / int(m.group(2))) / n_runs
                    on_progress(round(min(frac, 0.99), 3))
                    eta = re.search(r"eta:\s*(?:(\d+) days?, )?(\d+):(\d\d):(\d\d)", line)
                    if on_status and eta:
                        d, h, mi, sec = (int(x or 0) for x in eta.groups())
                        left = eta_text(((d * 24 + h) * 60 + mi) * 60 + sec)
                        on_status(left if n_runs == 1 else f"lượt {done_runs + 1}/{n_runs} · {left}")
                elif re.match(r"^\S+: \d+s \(", line):
                    done_runs += 1
            code = proc.wait()
        if code != 0 or not out.exists():
            raise RuntimeError("run3d.py predict lỗi:\n" + "\n".join(tail[-8:]))
        return warn

    # ---- bước 3b: box 3D chiếu xuống ảnh, gộp vào nhãn 2D của các frame chưa ai duyệt (src/services/lidar2d.py)
    def _do_fuse2d(self, p: Project, config: AutoLabelConfig):
        if not config.detection.lidar3d.enabled:
            return "Đã tắt (detection.lidar3d.enabled)"
        preds_file = self.dir(p.id) / "work3d" / "preds.json"
        if not preds_file.exists():
            return "Không có dự đoán 3D: giữ nhãn 2D của detector ảnh"
        from src.services.nuscenes_data import NuScenesMini
        from src.services.pipeline import AutoLabelPipeline

        preds = json.loads(preds_file.read_text())["results"]
        root, version = self.dataset(p.id)
        store = self.store(p.id)
        pipe = AutoLabelPipeline(NuScenesMini(root, version), store, config, preds3d=preds)
        keys = [k for k in pipe.data.keyframes()[: p.options.max_frames] if k[2] in preds]
        prog, done = self._progress(p, "fuse2d"), 0
        for n, (scene, index, token) in enumerate(keys, start=1):
            # detection đã có trong cache từ bước nhãn 2D; frame người đã duyệt / đã nhận nhãn lan truyền giữ nguyên
            done += pipe.process(scene, index, token, overwrite=True, keep_propagated=True) is not None
            prog(n, len(keys))
        p.stats["fused2d"] = done
        self.save(p)
        return None if done else "Không có frame 2D nào còn ở trạng thái tự động"

    # ---- bước 4: kiểm chứng 3D bằng camera, tạo frame 3D cho UI
    def _do_verify3d(self, p: Project, config: AutoLabelConfig):
        from src.services.detectors import MissingPackagesError, missing_core, missing_packages

        missing = missing_packages(config.detection.detectors) + missing_core()
        if missing:
            raise MissingPackagesError(missing)
        from src.services.label3d import auto_min_score, run_label3d
        from src.services.nuscenes_data import NuScenesMini

        preds_file = self.dir(p.id) / "work3d" / "preds.json"
        if not preds_file.exists():
            return "Không có dự đoán 3D"
        preds = json.loads(preds_file.read_text())["results"]
        root, version = self.dataset(p.id)
        data = NuScenesMini(root, version)
        min_score = auto_min_score(MODEL3D, config.verify3d.min_score, ROOT / "eval" / "results" / "det3d")
        n = run_label3d(self.store(p.id), data, config, MODEL3D, preds, min_score=min_score,
                        progress=self._progress(p, "verify3d"))  # fmt: skip
        p.stats["frames3d"] = len(self.store(p.id).frame3d_ids(MODEL3D))
        p.stats["min_score3d"] = min_score
        self.save(p)
        return None if n or p.stats["frames3d"] else "Không có keyframe nào có dự đoán 3D"


_manager: ProjectManager | None = None


def get_manager() -> ProjectManager:
    global _manager
    if _manager is None:
        from src.config import get_settings
        from src.models.qa_config import get_autolabel_config

        s = get_settings()
        _manager = ProjectManager(s.projects_dir, lambda: get_autolabel_config(s.autolabel_config), s.mm3d_python,
                                  remote=s.processing_mode == "remote")  # fmt: skip
    return _manager


if __name__ == "__main__":  # pragma: no cover - tiện chạy tay: python -m src.services.projects <id>
    logging.basicConfig(level=logging.INFO)
    print(get_manager().run(sys.argv[1]).model_dump_json(indent=1))
