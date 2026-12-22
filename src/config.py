from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = "AutoLabel 3D"
    app_env: Literal["development", "production", "test"] = "development"
    app_port: int = Field(default=8000, ge=1, le=65535)
    app_host: str = "0.0.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    cors_origins: str = "http://localhost:3000"

    # Dữ liệu nuScenes: trainval blob01 (85 scene, 3376 keyframe, đủ 6 camera + LiDAR). Bảng v1.0-trainval-blob01
    # chỉ gồm các scene có file trên máy; bảng v1.0-trainval đầy đủ (850 scene) thiếu ảnh của phần lớn scene
    nuscenes_dataroot: str = "./data/nuscenes-trainval"
    nuscenes_version: str = "v1.0-trainval-blob01"

    # Nơi lưu kết quả auto-label, trạng thái review, correction log, export
    workspace_dir: str = "./data/workspace-trainval-yoloe"
    autolabel_config: str = "./configs/autolabel.yaml"
    reviewer_name: str = "annotator"

    # Dự án của end-user (trang /ui/projects.html): mỗi dự án một thư mục con
    projects_dir: str = "./data/projects"
    # Python của môi trường MMDetection3D (tools3d/setup.ps1); để trống = tự tìm .venv-mm3d trong repo
    mm3d_python: str = ""

    # Nhiều người dùng (src/services/users.py): tài khoản + phiên + lời mời; AUTH_REQUIRED=1 bắt đăng nhập mới dùng API
    users_file: str = "./data/users.json"
    audit_file: str = ""  # nhật ký bảo mật (src/services/audit.py); trống = audit.jsonl cạnh users_file
    auth_required: bool = False
    auth_open_signup: bool = False  # cho đăng ký tự do (không cần link mời) sau người đầu tiên
    public_url: str = ""  # gốc của link mời gửi cho người khác, vd http://192.168.1.10:8000; trống = lấy từ request

    # Triển khai web + GPU ở máy khác (src/services/remote.py, src/worker.py):
    #   local : máy chủ tự chạy các bước xử lý dự án (cần GPU, như trước)
    #   remote: máy chủ chỉ xếp hàng; máy có GPU chạy `python -m src.worker` nhận việc qua API /api/v1/worker/*
    processing_mode: Literal["local", "remote"] = "local"
    worker_token: str = ""  # khoá bí mật dùng chung giữa máy chủ và worker (chế độ remote); trống = tắt API worker
    worker_server: str = ""  # chỉ worker dùng: URL máy chủ web, vd https://<app>.up.railway.app
    worker_lease_s: int = Field(default=600, ge=30)  # worker im lặng quá ngần này thì dự án được giao lại
    # Khi bắt đăng nhập: workspace chung (/api/v1/frames...) chỉ admin dùng; người dùng thường chỉ thấy dự án của mình
    shared_workspace_admin_only: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
