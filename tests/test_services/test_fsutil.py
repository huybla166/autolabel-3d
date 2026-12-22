"""fsutil: thay file có thử lại (Windows giữ file), ghi JSON nguyên khối khi nhiều request ghi cùng lúc (lỗi
"JSONDecodeError: Extra data" khi Áp dụng lại)."""

import json
import os
import threading

import pytest

from src.services import fsutil
from src.services.fsutil import loads_lenient, write_text_atomic
from src.services.users import Collab


def test_replace_file_retries_when_target_is_briefly_locked(tmp_path, monkeypatch):
    tmp, dst = tmp_path / "a.tmp", tmp_path / "a.json"
    tmp.write_text("new")
    dst.write_text("old")
    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:  # hai lần đầu: file đích đang bị process khác mở (WinError 5)
            raise PermissionError(13, "Access is denied")
        real(a, b)

    monkeypatch.setattr(fsutil.os, "replace", flaky)
    fsutil.replace_file(tmp, dst, delay_s=0)
    assert dst.read_text() == "new" and len(calls) == 3


def test_replace_file_gives_up_after_all_attempts(tmp_path, monkeypatch):
    def locked(a, b):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(fsutil.os, "replace", locked)
    with pytest.raises(PermissionError):
        fsutil.replace_file(tmp_path / "a.tmp", tmp_path / "a.json", attempts=3, delay_s=0)


def test_loads_lenient_keeps_first_object():
    assert loads_lenient('{"a": 1}\n}\n  }') == {"a": 1}
    assert loads_lenient('{"a": 2}') == {"a": 2}


def test_collab_reads_file_left_corrupted_by_old_writer(tmp_path):
    (tmp_path / "collab.json").write_text('{\n "assignments": {"f1": "u1"},\n "locks": {}\n}\n 1.5\n }\n}', encoding="utf-8")
    c = Collab(tmp_path)
    assert c.assignments() == {"f1": "u1"}
    c.assign(["f2"], "u2")
    assert json.loads((tmp_path / "collab.json").read_text(encoding="utf-8"))["assignments"] == {"f1": "u1", "f2": "u2"}


def test_concurrent_writes_stay_valid(tmp_path):
    path = tmp_path / "x.json"

    def work(i: int) -> None:
        for n in range(60):
            write_text_atomic(path, json.dumps({"who": i, "pad": "x" * (i * 37 + n)}))
            Collab(tmp_path).acquire(f"f{i}", f"u{i}")

    threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    json.loads(path.read_text(encoding="utf-8"))
    assert set(json.loads((tmp_path / "collab.json").read_text(encoding="utf-8"))["locks"]) == {f"f{i}" for i in range(6)}
    assert not list(tmp_path.glob("*.tmp"))
