"""Tải file lớn lên theo từng phần (Railway và nhiều proxy chặn request quá ~100 MB).

Trình duyệt / worker: POST tạo phiên -> PUT từng phần (mỗi phần <= CHUNK_MAX) theo thứ tự 0, 1, 2… -> dùng mã phiên
(ghép thành một file khi xong). Phiên lưu ở <root>/_uploads/<id>/ (meta.json + các phần), quá TTL thì bị dọn.
"""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from pathlib import Path

CHUNK_MAX = 64 << 20  # 64 MB một phần
TTL_S = 24 * 3600


class UploadError(ValueError):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code = code
        self.status = status


class ChunkedUploads:
    def __init__(self, root: str | Path, max_bytes: int):
        self.root = Path(root) / "_uploads"
        self.max_bytes = max_bytes

    def _dir(self, uid: str) -> Path:
        if not re.fullmatch(r"u-[0-9a-f]{32}", uid or ""):
            raise UploadError("BAD_UPLOAD_ID", "Mã phiên tải lên không hợp lệ", 400)
        return self.root / uid

    def _meta(self, uid: str) -> dict:
        path = self._dir(uid) / "meta.json"
        if not path.exists():
            raise UploadError("UPLOAD_NOT_FOUND", "Phiên tải lên không tồn tại hoặc đã hết hạn", 404)
        return json.loads(path.read_text(encoding="utf-8"))

    def create(self, name: str, size: int, owner: str) -> dict:
        """owner: ai được dùng phiên này (user id, hoặc "worker")."""
        self.cleanup()
        name = Path(name or "upload.bin").name
        if size <= 0 or size > self.max_bytes:
            raise UploadError("FILE_TOO_LARGE", f"File phải nhỏ hơn {self.max_bytes >> 20} MB", 413)
        uid = "u-" + uuid.uuid4().hex
        d = self._dir(uid)
        d.mkdir(parents=True)
        meta = {"id": uid, "name": name, "size": size, "owner": owner, "created": time.time(), "received": 0}
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return {"id": uid, "chunk_size": CHUNK_MAX}

    def put(self, uid: str, index: int, data: bytes, owner: str) -> dict:
        meta = self._meta(uid)
        if meta["owner"] != owner:
            raise UploadError("NOT_YOURS", "Phiên tải lên của người khác", 403)
        if len(data) > CHUNK_MAX:
            raise UploadError("CHUNK_TOO_LARGE", f"Mỗi phần tối đa {CHUNK_MAX >> 20} MB", 413)
        d = self._dir(uid)
        part = d / f"{index:06d}.part"
        others = sum(p.stat().st_size for p in d.glob("*.part") if p != part)
        if index < 0 or others + len(data) > meta["size"]:
            raise UploadError("TOO_MUCH_DATA", "Dữ liệu vượt quá kích thước đã khai báo", 413)
        part.write_bytes(data)
        meta["received"] = others + len(data)
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return {"received": meta["received"], "size": meta["size"]}

    def finish(self, uid: str, owner: str, dest_dir: str | Path) -> Path:
        """Ghép các phần thành <dest_dir>/<tên file> rồi xoá phiên."""
        meta = self._meta(uid)
        if meta["owner"] != owner:
            raise UploadError("NOT_YOURS", "Phiên tải lên của người khác", 403)
        d = self._dir(uid)
        parts = sorted(d.glob("*.part"))
        if sum(p.stat().st_size for p in parts) != meta["size"]:
            raise UploadError("INCOMPLETE", f"Chưa nhận đủ file {meta['name']}", 409)
        dest = Path(dest_dir) / meta["name"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as out:
            for p in parts:
                with open(p, "rb") as f:
                    shutil.copyfileobj(f, out, 1 << 20)
                p.unlink()  # xoá từng phần ngay: đĩa chỉ cần thêm ~1 phần thay vì gấp đôi file
        shutil.rmtree(d, ignore_errors=True)
        return dest

    def cleanup(self) -> None:
        if not self.root.exists():
            return
        now = time.time()
        for d in self.root.iterdir():
            try:
                meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                old = now - meta.get("created", 0) > TTL_S
            except (OSError, ValueError):
                old = now - d.stat().st_mtime > TTL_S
            if old:
                shutil.rmtree(d, ignore_errors=True)
