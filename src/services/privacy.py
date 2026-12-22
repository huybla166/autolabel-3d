"""Làm mờ mặt người và biển số trước khi ảnh rời máy chủ (FR-03).

Ảnh được làm mờ lần đầu khi có người xem (hoặc khi xuất), cache ở <workspace>/anon/<khoá>.jpg; khoá gồm đường dẫn,
thời điểm sửa file và cấu hình, nên đổi ảnh hay đổi ngưỡng thì tự làm lại. File gốc không bị sửa (detector và QA Agent
vẫn chạy trên ảnh gốc).

- Biển số: open-image-models (YOLOv9 ONNX chuyên cho biển số). Chạy trên cả ảnh và 4 ô cắt chồng nhau, vì biển số ở xa
  chỉ vài chục pixel.
- Mặt người: YOLOE với prompt "human face", cộng thêm vùng đầu của mỗi người đủ lớn (người thì detector bắt rất chắc,
  mặt nhỏ thì không): chấp nhận làm mờ thừa một chút để không sót.
- Thiếu thư viện / lỗi khi làm mờ: mặc định (privacy.fail_closed: true) báo PrivacyError và KHÔNG gửi ảnh gốc, API trả
  503 PRIVACY_UNAVAILABLE; đặt fail_closed: false để quay lại cách cũ (gửi ảnh gốc, ghi cảnh báo một lần).
- Ảnh BEV (2D và 3D) cũng ghép từ ảnh đã làm mờ (anonymized_rgb).
"""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

import numpy as np

from src.models.qa_config import PrivacyCfg
from src.services.fsutil import replace_file

log = logging.getLogger(__name__)


class PrivacyError(RuntimeError):
    """Không làm mờ được ảnh trong khi privacy.fail_closed bật: ảnh gốc không được rời máy chủ."""

_LOCK = threading.Lock()  # nạp model
_FACE_LOCK = threading.Lock()  # YOLOE (ultralytics) không an toàn khi gọi song song; ONNX Runtime (biển số) thì có
_MODELS: dict[str, object] = {}
_WARNED: set[str] = set()


def _warn_once(key: str, msg: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        log.warning(msg)


def _ort_providers() -> list[str] | None:
    """CUDA rồi CPU cho detector biển số. Mặc định open-image-models xin cả TensorRT: máy không có TensorRT thì ONNX
    Runtime lùi thẳng về CPU (bỏ qua CUDA), chậm ~5 lần."""
    try:
        try:  # torch nạp sẵn DLL CUDA / cuDNN để ONNX Runtime bản CUDA dùng chung (Windows)
            import torch  # noqa: F401
        except Exception:
            pass
        import onnxruntime as ort

        have = ort.get_available_providers()
    except Exception:
        return None
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in have] or None


def _plate_detector(cfg: PrivacyCfg):
    key = "plate:" + cfg.plate_model
    if key not in _MODELS:
        try:
            import open_image_models as oim

            if hasattr(oim, "create_detector"):
                _MODELS[key] = oim.create_detector(cfg.plate_model, conf_thresh=cfg.plate_conf,
                                                   providers=_ort_providers())  # fmt: skip
            else:  # bản cũ
                _MODELS[key] = oim.LicensePlateDetector(detection_model=cfg.plate_model, conf_thresh=cfg.plate_conf)
        except Exception as e:  # chưa cài / không tải được model
            _warn_once(key, f"Không làm mờ được biển số (open-image-models: {e}); cài: pip install open-image-models")
            _MODELS[key] = None
    return _MODELS[key]


def _face_model(cfg: PrivacyCfg):
    key = "yoloe:" + ",".join(cfg.face_prompts)
    if key not in _MODELS:
        try:
            from ultralytics import YOLOE

            m = YOLOE("yoloe-26l-seg.pt")
            names = [*cfg.face_prompts, "person"]
            m.set_classes(names, m.get_text_pe(names))
            _MODELS[key] = (m, names)
        except Exception as e:
            _warn_once(key, f"Không làm mờ được mặt người (YOLOE: {e})")
            _MODELS[key] = None
    return _MODELS[key]


def readiness(cfg: PrivacyCfg) -> dict:
    """Trạng thái làm mờ cho /status, không nạp model: có đủ thư viện cho biển số và mặt người chưa."""
    from importlib.util import find_spec

    plate, face = find_spec("open_image_models") is not None, find_spec("ultralytics") is not None
    missing = [n for n, ok in (("open-image-models", plate), ("ultralytics", face)) if not ok]
    return {"enabled": cfg.enabled, "fail_closed": cfg.fail_closed, "plate": plate, "face": face,
            "ready": not cfg.enabled or not missing, "missing": missing}  # fmt: skip


def _tiles(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """4 ô cắt chồng nhau 20%, cộng cả ảnh."""
    tw, th = int(w * 0.6), int(h * 0.6)
    return [(0, 0, w, h)] + [(x, y, x + tw, y + th) for x in (0, w - tw) for y in (0, h - th)]


def detect_regions(img: np.ndarray, cfg: PrivacyCfg) -> list[tuple[float, float, float, float, str]]:
    """Vùng cần làm mờ (x1, y1, x2, y2, loại) trên ảnh BGR."""
    h, w = img.shape[:2]
    out = []
    with _LOCK:
        plate = _plate_detector(cfg)
        face = _face_model(cfg)
    if cfg.fail_closed and (plate is None or face is None):
        what = " và ".join(n for n, m in (("biển số (open-image-models)", plate), ("mặt người (YOLOE)", face)) if m is None)
        raise PrivacyError(f"Chưa nạp được mô hình làm mờ {what}, xem log máy chủ")
    if plate is not None:
        for x0, y0, x1, y1 in _tiles(w, h) if cfg.plate_tiles else [(0, 0, w, h)]:
            for d in plate.predict(np.ascontiguousarray(img[y0:y1, x0:x1])):
                b = d.bounding_box
                out.append((b.x1 + x0, b.y1 + y0, b.x2 + x0, b.y2 + y0, "plate"))
    if face is not None:
        model, names = face
        boxes = []
        for sz in sorted(set(cfg.face_imgsz or [cfg.imgsz])):  # gộp nhiều cỡ: ưu tiên không sót mặt
            with _FACE_LOCK:
                r = model.predict(img, conf=min(cfg.face_conf, cfg.person_conf), imgsz=sz, verbose=False)[0]
            boxes += zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist(), strict=True)
        for (x1, y1, x2, y2), c, s in boxes:
            if names[int(c)] != "person":
                if s >= cfg.face_conf:
                    out.append((x1, y1, x2, y2, "face"))
            elif s >= cfg.person_conf and y2 - y1 >= cfg.min_person_px:
                bh, bw = y2 - y1, x2 - x1
                head_w = min(bw, bh * 0.3)
                cx = (x1 + x2) / 2
                out.append((cx - head_w / 2, y1, cx + head_w / 2, y1 + bh * 0.18, "head"))
    return out


def blur_regions(img: np.ndarray, regions, pad: float) -> np.ndarray:
    """Pixel hoá rồi làm nhoè từng vùng (không khôi phục lại được bằng làm nét)."""
    import cv2

    out = img.copy()
    h, w = img.shape[:2]
    for x1, y1, x2, y2, _ in regions:
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
        c, d = min(w, int(x2 + px + 1)), min(h, int(y2 + py + 1))
        if c - a < 2 or d - b < 2:
            continue
        roi = out[b:d, a:c]
        small = cv2.resize(roi, (max(1, (c - a) // 8), max(1, (d - b) // 8)), interpolation=cv2.INTER_AREA)
        roi = cv2.resize(small, (c - a, d - b), interpolation=cv2.INTER_NEAREST)
        k = max(3, ((min(c - a, d - b) // 4) | 1))
        out[b:d, a:c] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def _key(src: Path, cfg: PrivacyCfg) -> str:
    """Khoá theo nội dung ảnh + cấu hình (không theo đường dẫn / thời điểm sửa): ảnh làm mờ sẵn ở máy xử lý (worker,
    src/worker.py) được máy chủ web dùng lại dù đường dẫn hai máy khác nhau. Băm ~200 KB mất < 1 ms."""
    h = hashlib.sha1(src.read_bytes())
    h.update(cfg.model_dump_json().encode())
    return h.hexdigest()[:20]


def anonymized_path(cache_root: Path, src: Path, cfg: PrivacyCfg, detector=None) -> Path:
    """Đường dẫn ảnh đã làm mờ (tạo nếu chưa có); ảnh gốc nếu tắt. Không làm mờ được: PrivacyError khi
    cfg.fail_closed (mặc định), ảnh gốc khi fail_closed tắt."""
    if not cfg.enabled or not src.exists():
        return src

    def give_up(why: str) -> Path:
        if cfg.fail_closed:
            raise PrivacyError(f"Không làm mờ được ảnh {src.name}: {why}")
        _warn_once("anon-error", f"Làm mờ ảnh lỗi, gửi ảnh gốc: {why}")
        return src

    try:
        dst = Path(cache_root) / "anon" / f"{_key(src, cfg)}.jpg"
        if dst.exists():
            return dst
        import cv2

        img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return give_up("không đọc được file ảnh")
        import time

        from src.services import timing

        t0 = time.perf_counter()
        regions = (detector or detect_regions)(img, cfg)
        out = blur_regions(img, regions, cfg.pad) if regions else img
        timing.record("privacy_blur", time.perf_counter() - t0)
        dst.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return give_up("không nén được ảnh đã làm mờ")
        # tên tạm riêng mỗi luồng: hai ảnh trùng nội dung (cùng khoá) làm mờ cùng lúc không giẫm lên nhau
        tmp = dst.with_name(f"{dst.stem}.{threading.get_ident()}.tmp")
        tmp.write_bytes(buf.tobytes())
        try:
            replace_file(tmp, dst)
        except OSError:
            if not dst.exists():  # luồng khác đã ghi xong cùng ảnh thì thôi
                raise
            tmp.unlink(missing_ok=True)
        return dst
    except PrivacyError:
        raise
    except Exception as e:  # lỗi bất ngờ của detector / đĩa
        return give_up(str(e))


def cached_anonymized(cache_root: Path, src: Path, cfg: PrivacyCfg) -> Path | None:
    """Ảnh đã làm mờ sẵn trong cache (không làm mờ mới); None nếu chưa có."""
    try:
        dst = Path(cache_root) / "anon" / f"{_key(Path(src), cfg)}.jpg"
    except OSError:
        return None
    return dst if dst.exists() else None


def nearest_anonymized(cache_root: Path, candidates: list[Path], cfg: PrivacyCfg, limit: int = 40) -> Path | None:
    """Ảnh làm mờ sẵn đầu tiên trong `candidates` (đã xếp theo độ gần ảnh cần xem). Bản web: máy xử lý làm mờ keyframe
    trước, ảnh giữa hai keyframe làm mờ sau; trong lúc chờ, phát video hiện ảnh gần nhất đã làm mờ thay vì ô trống."""
    for c in candidates[:limit]:
        if c.exists() and (hit := cached_anonymized(cache_root, c, cfg)) is not None:
            return hit
    return None


def anonymized_rgb(cache_root: Path, src: Path, cfg: PrivacyCfg) -> np.ndarray | None:
    """Ảnh RGB đã làm mờ cho các ảnh dẫn xuất gửi ra ngoài (BEV 2D / 3D); None nếu không có file."""
    from src.services import bev

    src = Path(src)
    if not src.exists():
        return None
    return bev.load_rgb(anonymized_path(cache_root, src, cfg))


def project_images(store, dataroot: str | Path) -> list[Path]:
    """Mọi ảnh của workspace mà UI có thể gửi ra ngoài: keyframe + sweep của từng frame 2D, mọi ảnh trong timeline video
    (phát lại), ảnh camera của frame 3D. Không trùng, giữ thứ tự."""
    from src.services.pipeline import image_path, resolve_image

    seen: dict[str, Path] = {}

    def add(p: Path) -> None:
        seen.setdefault(str(p), p)

    for f in store.list_frames():
        add(image_path(dataroot, f, 0, workspace=store.root))
        for s in f.sweeps:
            add(image_path(dataroot, f, s.offset, workspace=store.root))
    for v in store.list_videos():
        for e in v.timeline:
            if e.path:
                add(resolve_image(dataroot, store.root, e.path))
    for m in store.models3d():
        for f3 in store.list_frames3d(m):
            for cam in f3.cameras.values():
                add(Path(dataroot) / cam.path)
    return [p for p in seen.values() if p.exists()]


def keyframe_images(store, dataroot: str | Path) -> list[Path]:
    """Ảnh keyframe của mọi frame 2D (ảnh người duyệt mở đầu tiên): worker làm mờ phần này trước, gửi nhãn lên sớm."""
    from src.services.pipeline import image_path

    out = {str(p): p for p in (image_path(dataroot, f, 0, workspace=store.root) for f in store.list_frames())}
    return [p for p in out.values() if p.exists()]


def warm_store(store, dataroot: str | Path, cfg: PrivacyCfg, progress=lambda done, total: None,
               paths: list[Path] | None = None, workers: int = 1) -> int:  # fmt: skip
    """Làm mờ trước mọi ảnh của workspace (hoặc `paths`) — worker chạy sau khi xử lý dự án, xem src/worker.py.
    Trả về số ảnh."""
    if not cfg.enabled:
        return 0
    paths = project_images(store, dataroot) if paths is None else paths
    if workers <= 1 or len(paths) < 2:
        for i, p in enumerate(paths, start=1):
            anonymized_path(store.root, p, cfg)
            progress(i, len(paths))
        return len(paths)
    # Vài ảnh cùng lúc: biển số (ONNX Runtime) của ảnh này chạy song song với mặt người (YOLOE, GPU) của ảnh khác
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(lambda p: anonymized_path(store.root, p, cfg), paths), start=1):
            progress(i, len(paths))
    return len(paths)


def cache_tag(cfg: PrivacyCfg) -> str:
    """Hậu tố tên file cache của ảnh dẫn xuất: ảnh ghép từ ảnh gốc (bản cũ / lúc tắt làm mờ) không bị dùng lại."""
    return "_anon" if cfg.enabled else ""


def image_loader(store, cfg: PrivacyCfg | None = None):
    """Hàm path -> PIL.Image đã làm mờ, cho các bộ xuất có chép ảnh (KITTI)."""
    from PIL import Image

    if cfg is None:
        from src.config import get_settings
        from src.models.qa_config import get_autolabel_config

        cfg = get_autolabel_config(get_settings().autolabel_config).privacy

    def load(path: Path):
        return Image.open(anonymized_path(store.root, Path(path), cfg))

    return load
