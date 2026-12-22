"""Cài đặt chỉnh trên UI (tab ⚙ Cài đặt), lưu theo workspace / dự án ở `<workspace>/settings.json`.

configs/autolabel.yaml vẫn là mặc định chung; file này chỉ ghi các giá trị người dùng đổi và được áp đè lên khi đọc
config (routes.get_config, bước gán nhãn của dự án). Chỉ các trường trong FIELDS được đổi, mỗi trường có kiểu và
khoảng hợp lệ, nên UI không thể làm hỏng config.

Mỗi người đăng nhập có cài đặt riêng (`<workspace>/settings_users.json`: user_id -> giá trị khác với cài đặt chung của
dự án), áp đè lên settings.json khi chính người đó làm việc: xem / sửa cài đặt, "Áp dụng lại" (chỉ cho frame giao cho
người đó hoặc chưa giao), lan truyền. Không đăng nhập thì dùng cài đặt chung như trước.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.models.qa_config import AutoLabelConfig
from src.services.fsutil import loads_lenient, write_text_atomic

SETTINGS_FILE = "settings.json"
USERS_FILE = "settings_users.json"
REPO_ROOT = Path(__file__).resolve().parents[2]  # đường dẫn trọng số trong config tính từ gốc repo

# path trong config -> mô tả cho UI. kind: choice | bool | float | int
# label / choices: ngắn, hiện thẳng trên trang. detail: tác dụng của mục và của từng lựa chọn + khuyên dùng, hiện khi rê
# chuột vào ⓘ (mỗi dòng một ý; không ghi số đo eval ở đây, số đo nằm trong eval/report).
# group: tiêu đề nhóm trên trang. applies: now = có hiệu lực ngay | relabel = cần bấm "Áp dụng lại" cho frame cũ
# advanced: núm kỹ thuật (ngưỡng, cách ghép, flow…) — UI gom vào mục "Nâng cao", mặc định đã chọn sẵn
FIELDS: dict[str, dict] = {
    "propagation.flow": {
        "advanced": True,
        "kind": "choice",
        "group": "Lan truyền 2D",
        "label": "Dự đoán chuyển động",
        "choices": {
            "always": "Optical flow",
            "dam4sam": "DAM4SAM",
            "flow+dam4sam": "Optical flow + DAM4SAM",
            "missing": "Optical flow cho ảnh chưa có box",
            "off": "Vận tốc không đổi",
        },
        "help": "",
        "detail": "\n".join(
            [
                "Cách đoán vị trí mới của từng đối tượng ở frame sau để lan truyền nhãn đã duyệt.",
                "• Optical flow: theo chuyển động điểm ảnh. Nhanh, không cần GPU.",
                "• DAM4SAM: nhận lại hình dáng từng đối tượng. Bám tốt khi bị che, nhưng chậm và cần GPU.",
                "• Optical flow + DAM4SAM: chỉ gọi DAM4SAM khi mất dấu. Dễ nối nhầm hơn hai cách trên.",
                "• Optical flow cho ảnh chưa có box: chỉ dùng flow ở ảnh mô hình chưa tạo box. Nhẹ hơn nhưng kém chính xác.",
                "• Vận tốc không đổi: coi đối tượng đi thẳng đều. Nhanh nhất, sai khi rẽ hoặc dừng.",
                "Nên dùng: Optical flow. Chọn DAM4SAM khi nhiều đối tượng bị che và máy có GPU.",
            ]
        ),
        "applies": "now",
    },
    "propagation.association": {
        "advanced": True,
        "kind": "choice",
        "group": "Lan truyền 2D",
        "label": "Ghép với box mô hình",
        "choices": {
            "byte": "ByteTrack",
            "botsort": "BoT-SORT",
            "single": "IoU một lượt",
        },
        "help": "",
        "detail": "\n".join(
            [
                "Cách nối box dự đoán với box mô hình ở frame mới để mỗi đối tượng giữ đúng mã số và nhãn.",
                "• ByteTrack: nối box rõ trước, box mờ sau. Ít nối nhầm nhất.",
                "• BoT-SORT: so thêm màu sắc và bù rung camera. Nên dùng cùng DAM4SAM.",
                "• IoU một lượt: chỉ dựa vào độ chồng lấn box. Dễ mất đối tượng mờ hoặc nhỏ.",
                "Nên dùng: ByteTrack.",
            ]
        ),
        "applies": "now",
    },
    "propagation.oc_recover": {
        "advanced": True,
        "kind": "bool",
        "group": "Lan truyền 2D",
        "label": "Nhận lại đối tượng bị che",
        "help": "",
        "detail": "\n".join(
            [
                "Đối tượng bị che rồi xuất hiện lại được nối với đối tượng cũ theo vị trí thấy lần cuối, nên giữ nguyên mã số và nhãn đã duyệt (OC-SORT).",
                "Lợi: không phải duyệt lại sau khi bị che.",
                "Rủi ro: dễ nối nhầm khi nhiều đối tượng giống nhau đi sát nhau.",
                "Nên dùng: tắt. Bật khi đối tượng hay bị che lâu và ít đối tượng giống nhau.",
            ]
        ),
        "applies": "now",
    },
    "propagation.max_keyframes": {
        "kind": "int",
        "group": "Lan truyền 2D",
        "label": "Số keyframe lan truyền tối đa",
        "min": 1,
        "max": 200,
        "help": "",
        "detail": "\n".join(
            [
                "Duyệt xong một frame, nhãn được lan truyền sang tối đa bấy nhiêu keyframe tiếp theo (cách nhau 0,5 giây).",
                "Số lớn: ít phải duyệt lại, nhưng nhãn ở frame xa dễ lệch.",
                "Số nhỏ: nhãn sát hơn, nhưng phải duyệt nhiều frame hơn.",
                "Nên dùng: 20 (mặc định). Tăng khi cảnh ít chuyển động.",
            ]
        ),
        "applies": "now",
    },
    "propagation3d.max_misses": {
        "advanced": True,
        "kind": "int",
        "group": "Lan truyền 3D",
        "label": "Số keyframe giữ track khi mất dấu",
        "min": 1,
        "max": 10,
        "help": "",
        "detail": "\n".join(
            [
                "Đối tượng 3D tạm mất dấu (bị che, đi xa) vẫn được giữ thêm bấy nhiêu keyframe để chờ xuất hiện lại.",
                "Số lớn: giữ được đối tượng bị che lâu, nhưng dễ nối nhầm.",
                "Số nhỏ: ít nối nhầm, nhưng đối tượng bị che lâu thành đối tượng mới, phải duyệt lại.",
                "Nên dùng: 4 (mặc định).",
            ]
        ),
        "applies": "now",
    },
    "propagation3d.oc_recover": {
        "advanced": True,
        "kind": "bool",
        "group": "Lan truyền 3D",
        "label": "Nhận lại đối tượng bị che",
        "help": "",
        "detail": "\n".join(
            [
                "Đối tượng 3D bị che rồi xuất hiện lại được nối với đối tượng cũ theo vị trí thấy lần cuối, nên giữ nguyên mã số và nhãn đã duyệt (OC-SORT).",
                "Lợi: không phải duyệt lại sau khi bị che.",
                "Rủi ro: dễ nối nhầm khi nhiều đối tượng giống nhau đi sát nhau.",
                "Nên dùng: tắt. Bật khi đối tượng hay bị che lâu và ít đối tượng giống nhau.",
            ]
        ),
        "applies": "now",
    },
    "detection.yoloe.weights": {
        "kind": "choice",
        "group": "Gán nhãn",
        "label": "Mô hình 2D",
        "choices": {
            "weights/yoloe-26l-v4-alpseudo-1280.pt": "v4",
            "weights/yoloe-26l-v3-alnight-1280.pt": "v3",
            "weights/yoloe-26l-multidomain-1280.pt": "v2",
            "weights/yoloe-26l-nuimages-full-1280.pt": "v1",
            "yoloe-26l-seg.pt": "v0",
            "weights/sam3.1_multiplex.pt": "SAM 3.1",
        },
        "help": "",
        "detail": "\n".join(
            [
                "Mô hình tự tạo box cho ảnh và video.",
                "• v4: v2 học thêm 300 ảnh ban đêm do active learning chọn, nhãn máy tự gán (v2 + SAM 3.1). Hơn v2 ban đêm, kém v3.",
                "• v3: v2 học thêm 600 ảnh ban đêm do active learning chọn (2 vòng). Tốt nhất ban đêm và trời mưa, ngang v2 ở dữ liệu khác.",
                "• v2: ổn định trên dữ liệu mới (ban đêm, mưa, đường Việt Nam). Nhận 10 lớp chuẩn.",
                "• v1: chính xác trên ảnh giống nuScenes, kém v2 trên dữ liệu khác.",
                "• v0: nhận lớp mới khi thêm tên lớp, nhưng kém chính xác nhất.",
                "• SAM 3.1: mô hình lớn của Meta, nhận lớp mới theo tên. Tốt hơn v2 trên ảnh khác hẳn dữ liệu huấn luyện (ban đêm, nước khác), kém v2 trên ảnh đường phố thường. Chậm hơn khoảng 25 lần, cần GPU.",
                "Nên dùng: v2. Chọn v3 cho video ban đêm / mưa, SAM 3.1 khi cần lớp ngoài 10 lớp chuẩn.",
            ]
        ),
        "applies": "relabel",
    },
    "qa.temporal.rescore": {
        "advanced": True,
        "kind": "choice",
        "group": "Gán nhãn",
        "label": "Tính lại độ tin cậy theo sweep",
        "choices": {
            "off": "Tắt",
            "mean": "Trung bình 5 ảnh",
            "linked": "Trung bình các lần thấy",
        },
        "help": "",
        "detail": "\n".join(
            [
                "Video có thêm ảnh giữa hai keyframe (sweep). Mục này tính lại độ tin cậy của box theo các ảnh lân cận để lọc box chỉ hiện thoáng qua.",
                "• Tắt: dùng độ tin cậy của riêng frame đó.",
                "• Trung bình 5 ảnh: ít box sai hơn, nhưng dễ bỏ sót đối tượng.",
                "• Trung bình các lần thấy: ít bỏ sót hơn, nhưng giữ nhiều box sai hơn.",
                "Nên dùng: tắt. Bật khi box hay hiện rồi mất giữa các frame.",
            ]
        ),
        "applies": "relabel",
    },
    "qa.temporal.flow": {
        "advanced": True,
        "kind": "bool",
        "group": "Gán nhãn",
        "label": "So khớp sweep bằng optical flow",
        "help": "",
        "detail": "\n".join(
            [
                "Khi kiểm tra box có ổn định ở các ảnh lân cận không, hệ thống bù chuyển động của đối tượng trước khi so.",
                "Lợi: đánh giá đúng hơn với đối tượng chạy nhanh.",
                "Rủi ro: nhiều box sai lọt qua bước duyệt nhanh hơn.",
                "Nên dùng: tắt.",
            ]
        ),
        "applies": "relabel",
    },
    "qa.vlm.enabled": {
        "kind": "bool",
        "group": "Gán nhãn",
        "label": "Kiểm tra cuối bằng VLM",
        "help": "",
        "detail": "\n".join(
            [
                "Mô hình hiểu ảnh (VLM) xem lại ảnh sau khi gán nhãn và gợi ý thêm đối tượng bị bỏ sót, ví dụ xe bị lóa đèn ban đêm. Box gợi ý vẫn chờ duyệt.",
                "Lợi: bắt thêm các trường hợp khó.",
                "Hạn chế: chậm hơn, cần GPU khoảng 18 GB.",
                "Nên dùng: tắt. Bật khi dữ liệu nhiều cảnh đêm hoặc trường hợp khó.",
            ]
        ),
        "applies": "relabel",
    },
}


def _get(obj, path: str):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _set(obj, path: str, value) -> None:
    *parents, last = path.split(".")
    for part in parents:
        obj = getattr(obj, part)
    setattr(obj, last, value)


# Trường đã bỏ khỏi Cài đặt: giá trị cũ còn lưu trong file thì lặng lẽ bỏ qua (không làm hỏng cả file cài đặt).
# detection.min_score / suggest_min_score: 17/10/2026 thay bằng thanh "Độ tin cậy" trên màn hình gán nhãn.
REMOVED_FIELDS = {"detection.min_score", "detection.suggest_min_score"}


# Lựa chọn đã bỏ: giá trị cũ đã lưu thì quay về mặc định (v1 mini bỏ 18/10/2026: chỉ hơn v0, REPORT mục 3g)
REMOVED_CHOICES = {"detection.yoloe.weights": {"weights/yoloe-26l-nuimages-lp-1280.pt"}}


def _drop_removed(values: dict) -> dict:
    return {k: v for k, v in (values or {}).items()
            if k not in REMOVED_FIELDS and v not in REMOVED_CHOICES.get(k, ())}  # fmt: skip


def validate(values: dict) -> dict:
    """Giữ các trường biết, ép kiểu và chặn khoảng; ValueError nếu giá trị sai."""
    out = {}
    for path, v in values.items():
        spec = FIELDS.get(path)
        if spec is None:
            raise ValueError(f"Không có cài đặt '{path}'")
        kind = spec["kind"]
        if kind == "choice":
            if v not in spec["choices"]:
                raise ValueError(f"{spec['label']}: giá trị '{v}' không hợp lệ")
        elif kind == "bool":
            if not isinstance(v, bool):
                raise ValueError(f"{spec['label']}: chỉ nhận bật hoặc tắt")
        else:
            try:
                v = int(v) if kind == "int" else round(float(v), 4)
            except (TypeError, ValueError) as e:
                raise ValueError(f"{spec['label']}: cần nhập số") from e
            if not spec["min"] <= v <= spec["max"]:
                raise ValueError(f"{spec['label']}: nhập số từ {spec['min']} đến {spec['max']}")
        out[path] = v
    return out


def missing_weights(values: dict) -> str | None:
    """File trọng số được chọn mà chưa có trên máy (None nếu đủ). Tên trần như yoloe-26l-seg.pt thì Ultralytics tự tải."""
    for path, v in values.items():
        if path.endswith(".weights") and "/" in str(v) and not (REPO_ROOT / v).exists():
            return str(v)
    return None


def load(root: str | Path) -> dict:
    path = Path(root) / SETTINGS_FILE
    if not path.exists():
        return {}
    try:
        return validate(_drop_removed(json.loads(path.read_text(encoding="utf-8"))))
    except (ValueError, json.JSONDecodeError):
        return {}  # file hỏng / trường cũ: bỏ qua, dùng mặc định


def save(root: str | Path, values: dict) -> dict:
    values = validate(values)
    Path(root).mkdir(parents=True, exist_ok=True)
    (Path(root) / SETTINGS_FILE).write_text(json.dumps(values, indent=1, ensure_ascii=False), encoding="utf-8")
    return values


def _load_users(root: str | Path) -> dict:
    path = Path(root) / USERS_FILE
    try:
        d = loads_lenient(path.read_text(encoding="utf-8")) if path.exists() else {}
    except json.JSONDecodeError:
        return {}
    return d if isinstance(d, dict) else {}


def load_user(root: str | Path, user_id: str | None) -> dict:
    """Giá trị riêng của một người (chỉ phần khác cài đặt chung của dự án). {} nếu chưa đổi gì / không đăng nhập."""
    if not user_id:
        return {}
    try:
        return validate(_drop_removed(_load_users(root).get(user_id) or {}))
    except ValueError:
        return {}  # trường cũ / hỏng: bỏ qua


def save_user(root: str | Path, user_id: str, values: dict) -> dict:
    values = validate(values)
    d = _load_users(root)
    if values:
        d[user_id] = values
    else:
        d.pop(user_id, None)
    Path(root).mkdir(parents=True, exist_ok=True)
    path = Path(root) / USERS_FILE
    write_text_atomic(path, json.dumps(d, indent=1, ensure_ascii=False))
    return values


def effective(root: str | Path, user_id: str | None = None) -> dict:
    """Giá trị đè lên autolabel.yaml cho một người: cài đặt chung của dự án + phần riêng của người đó."""
    return {**load(root), **load_user(root, user_id)}


def apply(config: AutoLabelConfig, overrides: dict) -> AutoLabelConfig:
    if not overrides:
        return config
    cfg = config.model_copy(deep=True)
    for path, v in overrides.items():
        _set(cfg, path, v)
    return cfg


def describe(base: AutoLabelConfig, overrides: dict) -> list[dict]:
    """Danh sách trường cho UI: giá trị đang dùng, mặc định (từ autolabel.yaml), mô tả."""
    cfg = apply(base, overrides)
    return [
        {"path": path, **spec, "value": _get(cfg, path), "default": _get(base, path), "changed": _get(cfg, path) != _get(base, path)}
        for path, spec in FIELDS.items()
    ]


# ---------------------------------------------------------------- lớp nhãn thêm theo dự án
# Lớp người dùng thêm (trang Frame → "+ Thêm nhãn"): lưu ở workspace/classes_extra.json, gộp vào config.classes của
# dự án. Tên lớp cũng là prompt cho detector open-vocab (YOLOE) nên "Áp dụng lại" tìm được vật của lớp mới.
CLASSES_FILE = "classes_extra.json"
_CLASS_NAME = __import__("re").compile(r"^[a-z0-9][a-z0-9_ -]{0,31}$")
_PALETTE = ["#0ea5e9", "#d946ef", "#84cc16", "#f97316", "#14b8a6", "#e11d48", "#6366f1", "#a16207", "#059669", "#7c3aed"]


def load_classes(root: str | Path) -> dict:
    path = Path(root) / CLASSES_FILE
    try:
        d = loads_lenient(path.read_text(encoding="utf-8")) if path.exists() else {}
    except json.JSONDecodeError:
        return {}
    return d if isinstance(d, dict) else {}


def add_class(root: str | Path, base: AutoLabelConfig, name: str) -> dict:
    """Thêm một lớp; trả {name, color}. ValueError khi tên sai hoặc đã có."""
    name = " ".join(name.strip().lower().split())
    if not _CLASS_NAME.match(name):
        raise ValueError("Tên nhãn chỉ gồm chữ thường không dấu, số, dấu cách, _ hoặc -, tối đa 32 ký tự")
    extra = load_classes(root)
    key = name.replace(" ", "_")
    if key in base.classes or key in extra:
        raise ValueError(f"Đã có nhãn {key}")
    color = _PALETTE[len(extra) % len(_PALETTE)]
    extra[key] = {"prompts": [name], "color": color}
    write_text_atomic(Path(root) / CLASSES_FILE, json.dumps(extra, indent=1, ensure_ascii=False))
    return {"name": key, "color": color}


def with_classes(config: AutoLabelConfig, root: str | Path) -> AutoLabelConfig:
    """Gộp lớp thêm của dự án vào config (cỡ / tỉ lệ để rộng: QA không loại box của lớp mới vì kích thước)."""
    from src.models.qa_config import ClassSpec

    extra = load_classes(root)
    if not extra:
        return config
    cfg = config.model_copy(deep=True)
    for name, spec in extra.items():
        if name not in cfg.classes:
            cfg.classes[name] = ClassSpec(prompts=spec.get("prompts") or [name], height_m=(0.05, 30.0),
                                          aspect_wh=(0.05, 20.0), color=spec.get("color", "#64748b"))  # fmt: skip
    return cfg
