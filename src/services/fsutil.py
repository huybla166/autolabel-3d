"""Thao tác file dùng chung."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

_PATH_LOCKS: dict[str, threading.RLock] = {}
_GUARD = threading.Lock()


def tmp_path(path: str | Path) -> Path:
    """File tạm riêng cho mỗi tiến trình + luồng. Dùng chung một tên `x.tmp` thì hai request ghi cùng lúc ghi đè lên
    nhau trong file tạm (A ghi 200 byte, B ghi 144 byte từ đầu) và file đích thành JSON thừa đuôi ("Extra data")."""
    path = Path(path)
    return path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def path_lock(path: str | Path) -> threading.RLock:
    """Một khoá cho mỗi file trong cả tiến trình (đọc - sửa - ghi không mất thay đổi của request khác)."""
    key = str(Path(path).resolve())
    with _GUARD:
        return _PATH_LOCKS.setdefault(key, threading.RLock())


def write_text_atomic(path: str | Path, text: str) -> None:
    """Ghi file nguyên khối: ghi file tạm riêng rồi thay file đích."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        replace_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def loads_lenient(text: str):
    """json.loads; file đã bị ghi chồng (JSON đúng + đuôi thừa) thì lấy object đầu tiên thay vì báo lỗi."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        if not e.msg.startswith("Extra data"):
            raise
        return json.JSONDecoder().raw_decode(text.lstrip())[0]


def replace_file(tmp: str | Path, path: str | Path, attempts: int = 40, delay_s: float = 0.05) -> None:
    """os.replace có thử lại. Windows không cho thay file đang được mở ở chỗ khác (request khác đang đọc để báo tiến
    độ, OneDrive đang đồng bộ, phần mềm diệt virus đang quét) và ném PermissionError [WinError 5]; file thường được nhả
    sau vài chục mili giây. Hết số lần thử (mặc định ~2 s) mới ném lỗi."""
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay_s)
