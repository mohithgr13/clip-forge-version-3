"""ClipForge AI - Core Configuration"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings
from typing import List


def ensure_system_tools_in_path() -> None:
    """On Windows, refresh PATH with Machine/User registry entries so ffmpeg/ffprobe/yt-dlp are always found."""
    if os.name != "nt":
        return
    try:
        import winreg
        extra_paths: List[str] = []
        for root, subkey in (
            (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
            (winreg.HKEY_CURRENT_USER, r"Environment"),
        ):
            try:
                with winreg.OpenKey(root, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, "Path")
                    if val:
                        extra_paths.extend(p for p in val.split(";") if p)
            except OSError:
                pass
        current = os.environ.get("PATH", "").split(";")
        merged = list(dict.fromkeys([p for p in current if p] + extra_paths))
        os.environ["PATH"] = ";".join(merged)
    except Exception:
        pass


ensure_system_tools_in_path()


class Settings(BaseSettings):
    # Server
    APP_NAME: str = "ClipForge AI"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    DEBUG: bool = True
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ]

    # Supabase
    SUPABASE_URL: str = ""
    SUPABASE_KEY: str = ""
    SUPABASE_SERVICE_KEY: str = ""

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # LLM
    OPENAI_API_KEY: str = ""
    GOOGLE_API_KEY: str = ""
    LLM_PROVIDER: str = "gemini"  # "openai" or "gemini"
    LLM_MODEL: str = "gemini-2.0-flash"
    GEMINI_DAILY_REQUEST_LIMIT: int | None = None
    GEMINI_CLIP_FIRST: bool = False
    CLIP_AI_REQUEST_TIMEOUT_SECONDS: float = 75.0

    # Storage & Database
    UPLOAD_DIR: str = "./uploads"
    OUTPUT_DIR: str = "./outputs"
    SQLITE_DB_PATH: str = "./clipforge.db"
    MAX_UPLOAD_SIZE_MB: int = 4096

    # VOD transcription. Hosted speech recognition sends audio only when enabled.
    TRANSCRIPTION_PROVIDER: str = "auto"  # auto | local | groq
    GROQ_API_KEY: str = ""
    GROQ_TRANSCRIPTION_TIMEOUT_SECONDS: float = 480.0
    GROQ_TRANSCRIPTION_CONCURRENCY: int = 4

    # Whisper & Transcription Parallelism
    WHISPER_MODEL_SIZE: str = "small"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"
    WHISPER_CHUNK_SECONDS: int = 70
    WHISPER_CHUNK_OVERLAP_SECONDS: float = 2.0
    WHISPER_SCOUT_MODEL: str = "base"  # Fast acoustic language-boundary scout
    TRANSCRIPTION_WORKERS: int = 0     # 0 = auto-tune to CPU cores/RAM
    DEFAULT_SUBTITLE_LANGUAGE: str = "en"

    # Hardware Acceleration & Parallel Render Pool
    FFMPEG_HW_ENCODER: str = "auto"    # auto | h264_nvenc | h264_qsv | h264_amf | h264_mf | libx264
    FFMPEG_HW_DECODE: str = "auto"
    FFMPEG_HARDWARE_ATTEMPT_TIMEOUT_SECONDS: float = 120.0
    RENDER_WORKERS: int = 0            # 0 = auto-tune safely from hardware profile
    QUEUE_MAX_CONCURRENT_JOBS: int = 2
    YOUTUBE_VOD_MAX_MINUTES: int = 300  # Existing default; 0 allows any finite VOD.
    YOUTUBE_SOURCE_DOWNLOAD_TIMEOUT_SECONDS: float = 3600.0

    # Live Stream Rolling Windows
    LIVE_WINDOW_SECONDS: int = 35
    LIVE_OVERLAP_SECONDS: int = 6

    # Optional local music bed configured by the deployment owner.
    BACKGROUND_MUSIC_PATH: str = ""

    # Processing
    MAX_CLIP_DURATION: int = 60
    MIN_CLIP_DURATION: int = 15
    DEFAULT_CLIPS_COUNT: int = 5
    DELETE_SOURCE_AFTER_CLIPPING: bool = False

    # Admin & Activity Tracking
    ADMIN_EMAILS: str = ""
    ACTIVE_USER_WINDOW_SECONDS: int = 300  # 5 minutes

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    @property
    def upload_path(self) -> Path:
        p = Path(self.UPLOAD_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def output_path(self) -> Path:
        p = Path(self.OUTPUT_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def db_path(self) -> Path:
        p = Path(self.SQLITE_DB_PATH)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
