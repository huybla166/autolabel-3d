"""Worker GPU cho chế độ remote: chạy trên máy có GPU, nhận việc từ máy chủ web (vd Railway) qua API /api/v1/worker/*.

    python -m src.worker --server https://<app>.up.railway.app            # WORKER_TOKEN lấy từ biến môi trường / .env
    python -m src.worker --server http://localhost:8000 --token abc --once  # làm một việc rồi thoát (thử)

Mỗi việc: tải bản sao thư mục dự án -> chạy các bước xử lý (ProjectManager.run) hoặc "áp dụng lại cài đặt" ->
làm mờ trước mọi ảnh (mặt / biển số) -> gửi kết quả theo từng phần 64 MB. Trong lúc chạy gửi heartbeat 5 s một lần để
UI thấy tiến độ. Máy chỉ kết nối ra ngoài: không cần mở cổng, không cần tunnel.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import socket
import threading
import time
import zipfile
from pathlib import Path

import httpx

from src.services.chunked import CHUNK_MAX

log = logging.getLogger("worker")
RESULT_DIRS = ("workspace", "dataset", "work3d", "logs")
BLUR_WORKERS = 3  # số ảnh làm mờ cùng lúc (biển số chạy song song với mặt người của ảnh khác)
BATCH_S = 15.0  # lúc đang gán nhãn: cứ ngần này giây gửi một đợt kết quả mới (frame vừa gán + ảnh keyframe làm mờ)
BATCH_MIN = 10  # ... khi có ít nhất ngần này frame mới (hoặc đã quá 3 * BATCH_S từ đợt trước)
KEEP_PROJECTS = 6  # bản sao dự án worker giữ lại (dự án dùng gần nhất), để lần sau chỉ tải file đổi
SYNC_SUFFIX = ".sync.json"  # cạnh thư mục dự án: {đường dẫn: [cỡ, mtime_ns]} của bản máy chủ mà bản sao đang khớp

FATAL_GPU = ("AcceleratorError", "CUDA error", "cudaError", "illegal memory access", "CUBLAS_STATUS_EXECUTION_FAILED",
             "CUDNN_STATUS_EXECUTION_FAILED", "device-side assert")  # fmt: skip
FATAL_EXIT = 3
BUSY_FILE = "_busy"  # có trong lúc worker làm một việc: tiến trình GPU khác (train thí nghiệm) đọc để nhường GPU


def fatal_gpu_error(text: str) -> bool:
    """Lỗi CUDA không phục hồi được (truy cập bộ nhớ sai, kernel hỏng...): context CUDA của tiến trình đã hỏng, mọi việc
    GPU sau đó đều lỗi theo. Hết bộ nhớ ("CUDA out of memory") thì không tính: việc sau vẫn chạy được."""
    return any(k in text for k in FATAL_GPU)


class Worker:
    def __init__(self, server: str, token: str, root: str | Path, worker_id: str, poll_s: float = 5.0,
                 client: httpx.Client | None = None):  # fmt: skip
        self.server = server.rstrip("/")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.worker_id = worker_id
        self.poll_s = poll_s
        self.http = client or httpx.Client(timeout=httpx.Timeout(600, connect=15), follow_redirects=True)
        self.headers = {"Authorization": f"Bearer {token}"}
        self._caps: dict | None = None
        (self.root / BUSY_FILE).unlink(missing_ok=True)  # còn sót từ tiến trình trước bị dừng giữa chừng
        self._fatal = False  # lỗi CUDA không phục hồi: làm xong việc đang dở (báo lỗi) rồi thoát để chạy lại tiến trình

    # ---------------------------------------------------------------- HTTP
    def _url(self, path: str) -> str:
        return f"{self.server}/api/v1/worker{path}"

    def _post(self, path: str, body: dict) -> httpx.Response:
        r = self.http.post(self._url(path), json=body, headers=self.headers)
        if r.status_code >= 400:
            raise RuntimeError(f"{path}: HTTP {r.status_code} {r.text[:300]}")
        return r

    def caps(self) -> dict:
        """Khả năng của máy này (tính một lần), máy chủ dùng để báo trên UI: lỗi cài DAM4SAM (rỗng = chạy được), thư viện
        thiếu cho model 2D, có môi trường 3D (MMDetection3D) không."""
        if self._caps is None:
            caps: dict = {}
            try:
                m = self.manager()
                config = m.config_loader()
            except Exception as e:
                return {"dam4sam": [f"{type(e).__name__}: {e}"], "missing_2d": [f"{type(e).__name__}: {e}"], "mm3d": False}
            try:
                from src.services import dam4sam

                caps["dam4sam"] = dam4sam.check_install(config.propagation.dam4sam_model)
            except Exception as e:  # thiếu torch...: báo là không chạy được
                caps["dam4sam"] = [f"{type(e).__name__}: {e}"]
            try:
                from src.services.detectors import missing_packages

                caps["missing_2d"] = missing_packages(config.detection.detectors)
            except Exception as e:
                caps["missing_2d"] = [f"{type(e).__name__}: {e}"]
            caps["mm3d"] = m.mm3d() is not None
            self._caps = caps
        return self._caps

    def claim(self) -> dict | None:
        r = self._post("/claim", {"worker_id": self.worker_id, "caps": self.caps()})
        return None if r.status_code == 204 else r.json()

    def download(self, job: dict, dest: Path, paths: list[str] | None = None) -> None:
        """Tải bundle dự án về `dest`; `paths`: chỉ các file này (bản sao đã có phần còn lại)."""
        url = self._url(f"/projects/{job['project_id']}/bundle")
        if paths is None:
            req = self.http.stream("GET", url, params={"lease": job["lease"]}, headers=self.headers)
        else:
            req = self.http.stream("POST", url, json={"lease": job["lease"], "paths": paths}, headers=self.headers)
        with req as r:
            if r.status_code >= 400:
                raise RuntimeError(f"Tải dữ liệu dự án lỗi: HTTP {r.status_code}")
            total = int(r.headers.get("content-length") or 0)
            done = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    self._progress("Đang tải dữ liệu về máy xử lý", done, total)

    def _progress(self, label: str, done: int, total: int) -> None:
        """Tiến độ tải xuống / gửi lên (MB) cho heartbeat: UI hiện "label 35% (120/340 MB)"."""
        st = getattr(self, "_state", None)
        if st is None:
            return
        mb = f"{done / 2**20:.0f}/{total / 2**20:.0f} MB" if total else f"{done / 2**20:.0f} MB"
        st["progress"] = done / total if total else 0.0
        st["phase"] = f"{label} ({mb})"

    def upload(self, path: Path, label: str = "Đang gửi kết quả lên máy chủ") -> str:
        size = path.stat().st_size
        up = self._post("/uploads", {"name": path.name, "size": size}).json()
        step = min(int(up.get("chunk_size", CHUNK_MAX)), CHUNK_MAX)
        with open(path, "rb") as f:
            for i in range(max(1, -(-size // step))):
                data = f.read(step)
                for attempt in range(3):
                    r = self.http.put(self._url(f"/uploads/{up['id']}/{i}"), content=data, headers=self.headers)
                    if r.status_code < 400:
                        break
                    log.warning("Gửi phần %d lỗi (HTTP %d), thử lại", i, r.status_code)
                    time.sleep(2 * (attempt + 1))
                else:
                    raise RuntimeError(f"Gửi kết quả lỗi ở phần {i}: HTTP {r.status_code} {r.text[:200]}")
                self._progress(label, min(size, (i + 1) * step), size)
        return up["id"]

    # ---------------------------------------------------------------- một việc
    def run_once(self) -> bool:
        """Nhận và làm một việc. False nếu không có việc."""
        job = self.claim()
        if not job:
            return False
        pid, lease = job["project_id"], job["lease"]
        log.info("Nhận việc %s (%s)", pid, job["task"])
        busy = self.root / BUSY_FILE
        try:
            busy.write_text(f"{pid} {job['task']} {time.time():.0f}", encoding="utf-8")
        except OSError:
            pass
        local = self.root / pid
        state = {"progress": 0.0, "phase": "Đang tải dữ liệu về máy xử lý"}
        self._state = state
        stop = threading.Event()
        beat = threading.Thread(target=self._heartbeat_loop, args=(pid, lease, local, state, stop), daemon=True)
        beat.start()
        try:
            before = self.sync(job, local)
            started = time.time()
            self._batch_cut = started
            # Dự án đã nhận dữ liệu từ lần chạy trước (vd "Chạy lại" sau lỗi): dataset / ảnh không đổi, không gửi lại
            self._carry_since = started if (job["task"] != "run" or self._ingested(local)) else None
            mode = self.process(pid, job["task"], state, lease) or "full"
            if fatal_gpu_error(self.manager().get(pid).message or ""):
                self._fatal = True
            if job["task"] != "run":  # việc nền: chỉ file đổi, máy chủ gộp từng file (người dùng sửa tiếp được)
                mode = "merge"
            state["phase"] = "Đang gửi kết quả lên máy chủ"
            deleted: list[str] = []
            if mode == "merge":
                result, sent = self.pack_changed(pid, self._batch_cut)
                if job["task"] != "run":
                    deleted = [r for r in before if r.split("/", 1)[0] in RESULT_DIRS and not (local / r).exists()]
            else:
                # việc nền (áp dụng lại, lan truyền...) không đổi ảnh: chỉ gửi nhãn + ảnh làm mờ mới, máy chủ giữ phần còn lại
                result = self.pack(pid, anon_only=mode == "anon", since=self._carry_since)
                sent = self._names(result)
            uid = self.upload(result)
            stop.set()
            r = self._post(f"/projects/{pid}/result", {"lease": lease, "upload_id": uid, "mode": mode, "deleted": deleted})
            self._record(pid, sent, r.json().get("manifest"), drop=deleted)
            result.unlink(missing_ok=True)
            self._evict(keep=pid)
            log.info("Xong %s", pid)
        except Exception as e:
            stop.set()
            log.exception("Việc %s lỗi", pid)
            self._fatal = self._fatal or fatal_gpu_error(f"{type(e).__name__}: {e}")
            self._forget(pid)  # bản sao có thể dở dang: lần sau tải lại từ đầu
            try:
                self._post(f"/projects/{pid}/fail", {"lease": lease, "message": f"{type(e).__name__}: {e}"})
            except Exception:
                log.exception("Không báo lỗi được cho máy chủ")
        finally:
            stop.set()
            busy.unlink(missing_ok=True)
            if self._fatal:
                # CUDA của tiến trình đã hỏng (vd "illegal memory access"): thoát hẳn, 63_worker.cmd chạy lại sau 15 s
                log.error("Lỗi CUDA không phục hồi được: thoát để khởi động lại worker")
                logging.shutdown()
                os._exit(FATAL_EXIT)
        return True

    # ---------------------------------------------------------------- bản sao dự án (chỉ tải file đổi)
    def _sync_path(self, pid: str) -> Path:
        return self.root / f"{pid}{SYNC_SUFFIX}"

    def _load_sync(self, pid: str) -> dict:
        import json

        try:
            return json.loads(self._sync_path(pid).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_sync(self, pid: str, rec: dict) -> None:
        import json

        from src.services.fsutil import write_text_atomic

        write_text_atomic(self._sync_path(pid), json.dumps(rec))

    def _forget(self, pid: str) -> None:
        self._sync_path(pid).unlink(missing_ok=True)

    def sync(self, job: dict, local: Path) -> list[str]:
        """Cập nhật bản sao dự án `local` theo máy chủ: chỉ tải file mới / đổi, xoá file máy chủ không còn. Ảnh (CARRY)
        so theo cỡ (tên ảnh đổi khi nội dung đổi), file khác so theo cỡ + mtime máy chủ đã ghi lần trước. Trả về danh
        sách file của máy chủ. Máy chủ cũ (chưa có manifest): tải cả dự án như trước."""
        from src.services.remote import CARRY

        pid = job["project_id"]
        try:
            r = self.http.get(self._url(f"/projects/{pid}/manifest"), params={"lease": job["lease"]}, headers=self.headers)
        except httpx.HTTPError:
            r = None
        if r is None or r.status_code == 404 or r.status_code == 405:
            shutil.rmtree(local, ignore_errors=True)
            local.mkdir(parents=True)
            self._forget(pid)
            bundle = self.root / f"{pid}.zip"
            self.download(job, bundle)
            with zipfile.ZipFile(bundle) as z:
                z.extractall(local)
            bundle.unlink(missing_ok=True)
            return [f.relative_to(local).as_posix() for f in local.rglob("*") if f.is_file()]
        if r.status_code >= 400:
            raise RuntimeError(f"/manifest: HTTP {r.status_code} {r.text[:300]}")
        server: dict[str, list[int]] = r.json()["files"]
        rec = self._load_sync(pid) if local.is_dir() else {}
        local.mkdir(parents=True, exist_ok=True)
        need = []
        for rel, (size, mtime) in server.items():
            f = local / rel
            try:
                same_size = f.stat().st_size == size
            except OSError:
                same_size = False
            carry = any(rel.startswith(c + "/") for c in CARRY)
            if not (same_size and (carry or rec.get(rel) == [size, mtime])):
                need.append(rel)
        for f in [f for f in local.rglob("*") if f.is_file()]:  # máy chủ không còn (vd người dùng xoá nhãn)
            if f.relative_to(local).as_posix() not in server:
                f.unlink(missing_ok=True)
        log.info("Đồng bộ %s: tải %d / %d file", pid, len(need), len(server))
        if need:
            bundle = self.root / f"{pid}.zip"
            self.download(job, bundle, need)
            with zipfile.ZipFile(bundle) as z:
                z.extractall(local)
            bundle.unlink(missing_ok=True)
        self._save_sync(pid, server)
        return list(server)

    def _record(self, pid: str, sent: list[str], server: dict | None, drop: list[str] = ()) -> None:
        """Sau khi máy chủ nhận kết quả: file vừa gửi giờ giống hệt bản máy chủ -> ghi cỡ + mtime máy chủ, lần sau khỏi
        tải lại. Cài đặt / khoá (máy chủ giữ bản của nó) và project.json luôn tải lại."""
        from src.services.remote import KEEP_SERVER_FILES

        if server is None:
            self._forget(pid)
            return
        rec = self._load_sync(pid)
        skip = {"project.json", *(f"workspace/{n}" for n in KEEP_SERVER_FILES)}
        local = self.root / pid
        for rel in sent:
            if rel in skip or rel not in server:
                continue
            try:
                if (local / rel).stat().st_size == server[rel][0]:
                    rec[rel] = server[rel]
            except OSError:
                continue
        for rel in drop:
            rec.pop(rel, None)
        self._save_sync(pid, rec)

    def _evict(self, keep: str) -> None:
        """Giữ KEEP_PROJECTS bản sao dùng gần nhất, xoá phần còn lại (đĩa máy worker)."""
        recs = sorted(self.root.glob(f"*{SYNC_SUFFIX}"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in recs[KEEP_PROJECTS:]:
            pid = p.name[: -len(SYNC_SUFFIX)]
            if pid != keep:
                shutil.rmtree(self.root / pid, ignore_errors=True)
                p.unlink(missing_ok=True)

    @staticmethod
    def _names(zip_path: Path) -> list[str]:
        with zipfile.ZipFile(zip_path) as z:
            return z.namelist()

    def pack_changed(self, pid: str, since: float, extra: list[Path] = ()) -> tuple[Path, list[str]]:
        """Zip các file kết quả sửa từ `since` (cộng `extra`), cho mode="merge". Trả về (zip, danh sách đường dẫn)."""
        local = self.root / pid
        out = self.root / f"{pid}-result.zip"
        names: list[str] = []
        seen = set()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            z.write(local / "project.json", "project.json")
            files = [f for d in RESULT_DIRS if (local / d).is_dir() for f in sorted((local / d).rglob("*"))]
            for f in [*files, *extra]:
                try:
                    if not f.is_file() or f.suffix == ".tmp" or (f.stat().st_mtime < since and f not in extra):
                        continue
                    rel = f.relative_to(local).as_posix()
                    if rel in seen:
                        continue
                    z.write(f, rel)
                except (OSError, ValueError):  # file vừa bị thay / xoá trong lúc đóng gói: đợt sau gửi
                    continue
                seen.add(rel)
                names.append(rel)
        return out, names

    @staticmethod
    def _ingested(local: Path) -> bool:
        """Bản tải về đã qua bước nhận dữ liệu (dataset / ảnh video đã có trên máy chủ)."""
        import json

        try:
            steps = json.loads((local / "project.json").read_text(encoding="utf-8")).get("steps", [])
        except (OSError, ValueError):
            return False
        return any(s.get("name") == "ingest" and s.get("status") == "done" for s in steps)

    def _heartbeat_loop(self, pid: str, lease: str, local: Path, state: dict, stop: threading.Event) -> None:
        while not stop.wait(5.0):
            body = {"lease": lease, "progress": state["progress"], "phase": state["phase"]}
            pj = local / "project.json"
            try:
                if pj.exists():
                    import json

                    body["project"] = json.loads(pj.read_text(encoding="utf-8"))
                self._post(f"/projects/{pid}/heartbeat", body)
            except Exception as e:  # file đang ghi dở / mạng chập chờn: lần sau gửi lại
                log.debug("heartbeat: %s", e)

    def manager(self):
        from src.config import get_settings
        from src.models.qa_config import load_autolabel_config
        from src.services.projects import ProjectManager

        s = get_settings()
        return ProjectManager(self.root, lambda: load_autolabel_config(s.autolabel_config), s.mm3d_python)

    def process(self, pid: str, task: str, state: dict, lease: str | None = None) -> str:
        """Chạy việc trên bản sao cục bộ (cùng code với máy chủ ở chế độ local), rồi làm mờ trước mọi ảnh.

        Việc "run": trong lúc gán nhãn, cứ BATCH_S giây gửi một đợt frame mới (kèm ảnh keyframe đã làm mờ) để người dùng
        duyệt dần; xong thì làm mờ ảnh keyframe còn lại, gửi nhãn (partial) rồi mới làm mờ các ảnh còn lại (sweep / ảnh
        phát video). Trả về chế độ của lần gửi cuối: "merge" (đã gửi theo đợt: chỉ phần đổi), "anon" (đã gửi nhãn,
        lần cuối chỉ ảnh làm mờ) hoặc "full"."""
        from src.services import privacy, ui_settings

        m = self.manager()
        sent_batches = False
        if task == "run":
            state["phase"] = "Đang xử lý"
            sent_batches = self._run_with_batches(m, pid, state, lease)
        else:
            if lease:
                self._preblur(m, pid, lease, state)
            self._task(m, pid, task, state)
        p = m.get(pid)
        store = m.store(pid)
        config = ui_settings.apply(m.config_loader(), ui_settings.load(store.root))
        if not (config.privacy.enabled and p.status == "ready"):
            return "merge" if sent_batches else "full"
        root = m.dataset(pid)[0]

        def prog(label: str):
            def cb(done: int, total: int) -> None:
                state["progress"], state["phase"] = done / max(total, 1), f"{label} {done}/{total} ảnh"

            return cb

        mode = "merge" if sent_batches else "full"
        try:
            if task == "run" and lease:
                keys = privacy.keyframe_images(store, root)
                privacy.warm_store(store, root, config.privacy, prog("Làm mờ ảnh keyframe"), paths=keys, workers=BLUR_WORKERS)
                done = set(keys)
                rest = [x for x in privacy.project_images(store, root) if x not in done]
                if rest:  # còn sweep / ảnh video: gửi nhãn trước, làm mờ phần còn lại sau
                    state["phase"], state["progress"] = "Đang gửi nhãn lên máy chủ", 0.0
                    if sent_batches:
                        self._send_batch(pid, lease, "Đang gửi nhãn lên máy chủ")
                    else:
                        packed = self.pack(pid, since=getattr(self, "_carry_since", None))
                        uid = self.upload(packed, "Đang gửi nhãn lên máy chủ")
                        r = self._post(f"/projects/{pid}/result", {"lease": lease, "upload_id": uid, "partial": True})
                        self._record(pid, self._names(packed), r.json().get("manifest"))
                        packed.unlink(missing_ok=True)
                        self._batch_cut = time.time()
                    privacy.warm_store(store, root, config.privacy, prog("Làm mờ ảnh còn lại"), paths=rest,
                                       workers=BLUR_WORKERS)  # fmt: skip
                    mode = "merge" if sent_batches else "anon"
            else:
                privacy.warm_store(store, root, config.privacy, prog("Làm mờ mặt / biển số"), workers=BLUR_WORKERS)
            return mode
        except privacy.PrivacyError as e:  # ảnh chưa làm mờ: máy chủ trả 503 thay vì gửi ảnh gốc
            p = m.get(pid)
            p.message = f"Chưa làm mờ được ảnh (mặt / biển số): {e}"
            m.save(p)
            return mode  # đã gửi nhãn (anon): lần cuối chỉ báo lỗi, không gửi lại nhãn

    # ---------------------------------------------------------------- gửi kết quả theo đợt trong lúc gán nhãn
    def _run_with_batches(self, m, pid: str, state: dict, lease: str | None) -> bool:
        """m.run trong một luồng; luồng chính cứ BATCH_S giây xem có frame mới chưa, có thì làm mờ ảnh keyframe của
        chúng rồi gửi một đợt (merge, partial). True nếu đã gửi ít nhất một đợt."""
        t = threading.Thread(target=m.run, args=(pid,), name="run", daemon=True)
        t.start()
        sent, last_n, last_t = False, 0, time.time()
        while True:
            t.join(BATCH_S)
            if not t.is_alive():
                return sent
            if not lease:
                continue
            try:
                n = self._labelled(m, pid)
                if n is None or n <= last_n or (n - last_n < BATCH_MIN and time.time() - last_t < 3 * BATCH_S):
                    continue
                phase = state.get("phase")
                self._blur_keyframes(m, pid)
                self._send_batch(pid, lease, f"Đang gửi {n} frame đã gán nhãn")
                state["phase"] = phase
                sent, last_n, last_t = True, n, time.time()
                log.info("%s: đã gửi đợt %d frame", pid, n)
            except Exception:  # một đợt lỗi (mạng, file đang ghi): lần sau gửi gộp
                log.warning("Gửi đợt kết quả lỗi", exc_info=True)

    @staticmethod
    def _labelled(m, pid: str) -> int | None:
        """Số frame đã gán nhãn, None khi chưa qua bước nhận dữ liệu (chưa có ảnh trên máy chủ để duyệt)."""
        p = m.get(pid)
        if not any(s.name == "ingest" and s.status == "done" for s in p.steps):
            return None
        d = m.store(pid).root / "frames"
        return sum(1 for _ in d.glob("*.json")) if d.is_dir() else 0

    def _preblur(self, m, pid: str, lease: str, state: dict) -> None:
        """Việc nền (áp dụng lại, làm mờ lại...) trên dự án có ảnh keyframe chưa có bản làm mờ theo cấu hình hiện tại
        (vd vừa đổi cách làm mờ): làm mờ và gửi các ảnh đó trước, để người dùng xem được ảnh trong lúc việc chạy."""
        from src.services import privacy, ui_settings

        store = m.store(pid)
        config = ui_settings.apply(m.config_loader(), ui_settings.load(store.root))
        if not config.privacy.enabled:
            return
        root = m.dataset(pid)[0]
        miss = [x for x in privacy.keyframe_images(store, root) if privacy.cached_anonymized(store.root, x, config.privacy) is None]
        if not miss:
            return
        phase = state.get("phase")
        try:
            state["phase"] = f"Làm mờ {len(miss)} ảnh keyframe"
            privacy.warm_store(store, root, config.privacy, paths=miss, workers=BLUR_WORKERS)
            self._send_batch(pid, lease, "Đang gửi ảnh đã làm mờ")
        except Exception:  # không làm mờ / gửi được lúc này: bước làm mờ sau việc nền làm lại
            log.warning("Làm mờ trước ảnh keyframe lỗi", exc_info=True)
        state["phase"] = phase

    def _blur_keyframes(self, m, pid: str) -> None:
        from src.services import privacy, ui_settings

        store = m.store(pid)
        config = ui_settings.apply(m.config_loader(), ui_settings.load(store.root))
        if config.privacy.enabled:
            keys = privacy.keyframe_images(store, m.dataset(pid)[0])
            privacy.warm_store(store, m.dataset(pid)[0], config.privacy, paths=keys, workers=BLUR_WORKERS)

    def _send_batch(self, pid: str, lease: str, label: str) -> None:
        """Gửi các file đổi từ đợt trước (merge, partial): máy chủ gộp, mở cho người dùng duyệt phần đã có."""
        cut = time.time()
        packed, names = self.pack_changed(pid, self._batch_cut)
        uid = self.upload(packed, label)
        r = self._post(f"/projects/{pid}/result", {"lease": lease, "upload_id": uid, "partial": True, "mode": "merge"})
        self._record(pid, names, r.json().get("manifest"))
        packed.unlink(missing_ok=True)
        self._batch_cut = cut

    def _task(self, m, pid: str, task: str, state: dict) -> None:
        """Việc nền của một dự án đã xử lý xong (áp dụng lại cài đặt, lan truyền GPU, thêm mô hình 3D, đánh giá trước /
        sau): cùng hàm máy chủ gọi ở chế độ local. Kết quả ghi vào stats.task_result cho UI đọc qua API trạng thái."""
        from src.services import ui_settings
        from src.services.detectors import DetectorEnsemble

        store = m.store(pid)
        root, version = m.dataset(pid)
        p = m.get(pid)
        args = p.task_args
        # cài đặt chung của dự án + cài đặt riêng của người bấm (máy chủ gửi kèm trong task_args)
        try:
            mine = ui_settings.validate(args.get("settings") or {})
        except ValueError:
            mine = {}  # trường cũ (máy chủ mới hơn worker): dùng cài đặt chung
        config = ui_settings.with_classes(ui_settings.apply(m.config_loader(), {**ui_settings.load(store.root), **mine}),
                                          store.root)  # fmt: skip

        def prog(frac: float, msg: str) -> None:
            state["progress"], state["phase"] = frac, msg

        def ensemble():
            return DetectorEnsemble(config, store.root / "cache" / "detections")

        def nuscenes():
            from src.services.nuscenes_data import NuScenesMini

            return NuScenesMini(root, version)

        label = {"relabel": "Áp dụng lại cài đặt", "propagate": "Lan truyền", "build3d": "Thêm mô hình 3D",
                 "eval_temporal": "Đánh giá trước / sau", "anon": "Làm mờ lại ảnh"}.get(task, task)  # fmt: skip
        try:
            if task == "anon":  # chỉ làm mờ lại (cách làm mờ đổi): process() làm mờ mọi ảnh của dự án sau bước này
                res = {"anon": True}
            elif task == "relabel":
                from src.services.relabel import relabel_auto_frames

                res = relabel_auto_frames(store, config, ensemble(), root, version, prog, user=args.get("user"))
            elif task == "propagate":
                from src.services.sequence import WorkspaceSequenceSource, propagate_from, with_engine

                prog(0.05, f"Đang lan truyền từ {args['frame_id']} ({args.get('engine', 'default')})…")
                source = WorkspaceSequenceSource(store, ensemble(), nuscenes, root)
                cfg = with_engine(config, args.get("engine"))
                out = propagate_from(store, source, cfg, args["frame_id"], args.get("max_frames"))
                res = {"frame_id": args["frame_id"], "engine": args.get("engine"), **out.model_dump()}
            elif task == "build3d":
                from src.api.routes3d import _raw_models, build_model3d
                from src.services.projects import COMBOS3D

                model = args["model"]
                res = build_model3d(store, config, model, _raw_models(store).get(model), COMBOS3D.get(model), root,
                                    version, pid, prog, manager=m)  # fmt: skip
            elif task == "eval_temporal":
                from src.services import temporal_eval

                out = temporal_eval.evaluate(nuscenes(), Path(store.root), Path(store.root) / "eval_temporal", config,
                                             progress=prog)  # fmt: skip
                res = temporal_eval.summary_rows(out)
            else:
                raise ValueError(f"Không biết việc {task}")
            p = m.get(pid)
            p.stats["task_result"] = res
            p.status, p.message = "ready", None
        except Exception as e:
            log.exception("%s lỗi", label)
            self._fatal = self._fatal or fatal_gpu_error(f"{type(e).__name__}: {e}")
            p = m.get(pid)
            p.status, p.message = "error", f"{label} lỗi: {type(e).__name__}: {e}"[:500]
        m.save(p)

    def pack(self, pid: str, anon_only: bool = False, since: float | None = None) -> Path:
        """Zip kết quả gửi máy chủ. anon_only: chỉ ảnh đã làm mờ (lần gửi cuối sau khi đã gửi nhãn). since: việc nền
        của dự án đã có trên máy chủ: bỏ ảnh (dataset/, workspace/videos/) và ảnh làm mờ có từ trước `since` — máy chủ
        giữ bản của nó (remote.CARRY), gói gửi đi nhỏ hơn hàng trăm lần."""
        from src.services.remote import CARRY

        local = self.root / pid
        out = self.root / f"{pid}-result.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            z.write(local / "project.json", "project.json")
            for name in ("workspace/anon",) if anon_only else RESULT_DIRS:
                d = local / name
                for f in sorted(d.rglob("*")) if d.is_dir() else []:
                    if not f.is_file() or f.suffix == ".tmp":
                        continue
                    rel = f.relative_to(local).as_posix()
                    if since is not None and any(rel.startswith(c + "/") for c in CARRY):
                        if not (rel.startswith("workspace/anon/") and f.stat().st_mtime >= since):
                            continue
                    z.write(f, rel)
        return out

    def loop(self) -> None:
        log.info("Worker %s đang chờ việc từ %s", self.worker_id, self.server)
        while True:
            try:
                if not self.run_once():
                    time.sleep(self.poll_s)
            except Exception as e:  # máy chủ tắt / mạng rớt: chờ rồi thử lại
                log.warning("Không liên lạc được máy chủ: %s", e)
                time.sleep(max(self.poll_s, 15))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--server", default="", help="URL máy chủ web (mặc định WORKER_SERVER trong biến môi trường / .env)"
    )
    ap.add_argument("--token", default="", help="WORKER_TOKEN (mặc định đọc biến môi trường / .env)")
    ap.add_argument("--root", default="./data/worker", help="thư mục làm việc tạm của worker")
    ap.add_argument("--id", default=socket.gethostname(), help="tên worker (hiện trong project.json)")
    ap.add_argument("--poll", type=float, default=5.0, help="giây chờ giữa hai lần hỏi việc")
    ap.add_argument("--once", action="store_true", help="làm một việc (nếu có) rồi thoát")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src.config import get_settings

    s = get_settings()
    server = a.server or s.worker_server
    token = a.token or s.worker_token
    if not server or not token:
        ap.error("cần --server (hoặc WORKER_SERVER) và WORKER_TOKEN, trong .env hoặc biến môi trường")
    w = Worker(server, token, a.root, a.id, a.poll)
    if a.once:
        w.run_once()
    else:
        w.loop()


if __name__ == "__main__":
    main()
