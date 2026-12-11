"""ClipForge AI - Lightweight SQLite Persistence Layer"""
import hashlib
import json
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from app.core.config import settings

_db_lock = threading.RLock()
_LOCAL_TZ = datetime.now().astimezone().tzinfo


def _enum_val(v: Any) -> Any:
    return getattr(v, "value", v)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt_utc(val: Any) -> Optional[datetime]:
    """Normalize stored naive-local or aware ISO timestamps into UTC-aware datetimes."""
    if not val:
        return None
    if isinstance(val, datetime):
        dt = val
    else:
        try:
            dt = datetime.fromisoformat(str(val))
        except Exception:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_LOCAL_TZ)
    return dt.astimezone(timezone.utc)


def _to_utc_iso(dt: Any) -> Optional[str]:
    parsed = _parse_dt_utc(dt)
    return parsed.isoformat() if parsed else None


def _local_day_str(val: Any) -> Optional[str]:
    parsed = _parse_dt_utc(val)
    return parsed.astimezone(_LOCAL_TZ).date().isoformat() if parsed else None


def _token_fingerprint(token: str) -> str:
    """Return short non-reversible identifier for session audit correlation."""
    return hashlib.sha256((token or "").encode("utf-8")).hexdigest()[:12] if token else ""


def _parse_admin_emails() -> set[str]:
    raw = getattr(settings, "ADMIN_EMAILS", "") or ""
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def _to_iso(dt: Any) -> Optional[str]:
    if dt is None:
        return None
    if isinstance(dt, datetime):
        return dt.isoformat()
    return str(dt)


def _from_iso(val: Optional[str]) -> Optional[datetime]:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val)
    except Exception:
        return datetime.now()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(settings.db_path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    """Create SQLite tables if they do not exist."""
    with _db_lock:
        with closing(_connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    full_name TEXT DEFAULT '',
                    avatar_url TEXT DEFAULT '',
                    plan TEXT DEFAULT 'free',
                    role TEXT DEFAULT 'user',
                    status TEXT DEFAULT 'active',
                    credits INTEGER DEFAULT 10,
                    videos_processed INTEGER DEFAULT 0,
                    clips_generated INTEGER DEFAULT 0,
                    login_count INTEGER DEFAULT 0,
                    last_login_at TEXT,
                    last_active_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_active_at TEXT,
                    revoked_at TEXT
                );

                CREATE TABLE IF NOT EXISTS auth_events (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    ip_address TEXT DEFAULT '',
                    user_agent TEXT DEFAULT '',
                    session_token_id TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_auth_events_created ON auth_events(created_at);
                CREATE INDEX IF NOT EXISTS idx_auth_events_user ON auth_events(user_id, event_type, created_at);

                CREATE TABLE IF NOT EXISTS admin_audit_logs (
                    id TEXT PRIMARY KEY,
                    admin_user_id TEXT NOT NULL,
                    admin_email TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_user_id TEXT,
                    target_email TEXT,
                    details_json TEXT DEFAULT '{}',
                    ip_address TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_admin_audit_created ON admin_audit_logs(created_at);

                CREATE TABLE IF NOT EXISTS videos (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    youtube_url TEXT,
                    youtube_id TEXT,
                    filename TEXT,
                    filepath TEXT,
                    subtitle_file TEXT,
                    file_size INTEGER DEFAULT 0,
                    duration REAL,
                    resolution TEXT,
                    status TEXT NOT NULL,
                    progress REAL DEFAULT 0.0,
                    current_step TEXT DEFAULT '',
                    message TEXT DEFAULT '',
                    clips_count INTEGER DEFAULT 0,
                    credit_charged INTEGER DEFAULT 0,
                    transcript_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS clips (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    user_id TEXT DEFAULT '',
                    title TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    category TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    duration REAL NOT NULL,
                    engagement_score REAL NOT NULL,
                    hook_strength REAL DEFAULT 0.0,
                    emotional_intensity REAL DEFAULT 0.0,
                    curiosity REAL DEFAULT 0.0,
                    story_completeness REAL DEFAULT 0.0,
                    visual_engagement REAL DEFAULT 0.0,
                    shareability REAL DEFAULT 0.0,
                    surprise_factor REAL DEFAULT 0.0,
                    information_value REAL DEFAULT 0.0,
                    reasoning TEXT DEFAULT '',
                    quality_report_json TEXT,
                    preset TEXT DEFAULT 'podcast',
                    aspect_ratio TEXT DEFAULT '9:16',
                    caption_template TEXT DEFAULT 'karaoke',
                    subtitle_font_size INTEGER DEFAULT 44,
                    subtitle_font TEXT DEFAULT 'auto',
                    subtitle_text_color TEXT,
                    subtitle_highlight_color TEXT,
                    subtitle_bg_color TEXT,
                    subtitle_outline TEXT DEFAULT 'auto',
                    subtitle_position TEXT DEFAULT 'bottom',
                    subtitle_animation TEXT DEFAULT 'auto',
                    subtitle_word_highlight INTEGER DEFAULT 1,
                    subtitle_language TEXT DEFAULT 'en',
                    has_captions INTEGER DEFAULT 1,
                    add_zoom INTEGER DEFAULT 1,
                    remove_silence INTEGER DEFAULT 0,
                    normalize_audio INTEGER DEFAULT 1,
                    speaker_x_norm REAL DEFAULT 0.5,
                    crop_y_norm REAL DEFAULT 0.38,
                    crop_zoom REAL DEFAULT 1.0,
                    crop_mode TEXT DEFAULT 'auto',
                    crop_keyframes_json TEXT,
                    transcript_excerpt TEXT DEFAULT '',
                    video_url TEXT DEFAULT '',
                    thumbnail_url TEXT DEFAULT '',
                    status TEXT DEFAULT 'completed',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS credit_transactions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    delta INTEGER NOT NULL,
                    balance_after INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    project_id TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pipeline_metrics (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    user_id TEXT DEFAULT '',
                    job_type TEXT DEFAULT 'vod',
                    source_duration_sec REAL DEFAULT 0.0,
                    clips_generated INTEGER DEFAULT 0,
                    encoder_used TEXT DEFAULT 'libx264',
                    worker_count INTEGER DEFAULT 1,
                    queue_wait_ms REAL DEFAULT 0.0,
                    ingestion_ms REAL DEFAULT 0.0,
                    audio_extract_ms REAL DEFAULT 0.0,
                    transcription_ms REAL DEFAULT 0.0,
                    analysis_ms REAL DEFAULT 0.0,
                    render_ms REAL DEFAULT 0.0,
                    upload_ms REAL DEFAULT 0.0,
                    first_clip_ready_ms REAL DEFAULT 0.0,
                    total_ms REAL DEFAULT 0.0,
                    cpu_percent REAL DEFAULT 0.0,
                    gpu_percent REAL DEFAULT 0.0,
                    ram_used_mb REAL DEFAULT 0.0,
                    ram_percent REAL DEFAULT 0.0,
                    status TEXT DEFAULT 'completed',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pipeline_metrics_created ON pipeline_metrics(created_at);

                CREATE TABLE IF NOT EXISTS gemini_daily_usage (
                    model TEXT NOT NULL,
                    pacific_day TEXT NOT NULL,
                    requests_used INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (model, pacific_day)
                );

                CREATE TABLE IF NOT EXISTS queue_jobs (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    job_type TEXT NOT NULL,
                    priority INTEGER DEFAULT 2,
                    status TEXT NOT NULL,
                    attempts INTEGER DEFAULT 0,
                    max_retries INTEGER DEFAULT 2,
                    payload_json TEXT DEFAULT '{}',
                    enqueued_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    last_error TEXT DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_queue_jobs_status ON queue_jobs(status, priority);
                """
            )
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(clips)").fetchall()
            }
            if "editorial_json" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN editorial_json TEXT")
            if "subtitle_font_size" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN subtitle_font_size INTEGER DEFAULT 44")
            if "subtitle_font" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN subtitle_font TEXT DEFAULT 'auto'")
            if "crop_y_norm" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN crop_y_norm REAL DEFAULT 0.38")
            if "crop_zoom" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN crop_zoom REAL DEFAULT 1.0")
            if "crop_mode" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN crop_mode TEXT DEFAULT 'auto'")
            if "crop_keyframes_json" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN crop_keyframes_json TEXT")
            if "subtitle_text_color" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN subtitle_text_color TEXT")
            if "subtitle_highlight_color" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN subtitle_highlight_color TEXT")
            if "subtitle_bg_color" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN subtitle_bg_color TEXT")
            if "subtitle_outline" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN subtitle_outline TEXT DEFAULT 'auto'")
            if "subtitle_position" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN subtitle_position TEXT DEFAULT 'bottom'")
            if "subtitle_animation" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN subtitle_animation TEXT DEFAULT 'auto'")
            if "subtitle_word_highlight" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN subtitle_word_highlight INTEGER DEFAULT 1")
            if "subtitle_language" not in existing_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN subtitle_language TEXT DEFAULT 'en'")

            user_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()
            }
            role_just_migrated = "role" not in user_cols
            login_cols_migrated = "login_count" not in user_cols
            if "role" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'user'")
            if "status" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN status TEXT DEFAULT 'active'")
            if "login_count" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN login_count INTEGER DEFAULT 0")
            if "last_login_at" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN last_login_at TEXT")
            if "last_active_at" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN last_active_at TEXT")

            sess_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "last_active_at" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN last_active_at TEXT")
            if "revoked_at" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN revoked_at TEXT")

            vid_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(videos)").fetchall()
            }
            if "submission_json" not in vid_cols:
                conn.execute("ALTER TABLE videos ADD COLUMN submission_json TEXT")
            metric_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(pipeline_metrics)").fetchall()
            }
            if "details_json" not in metric_cols:
                conn.execute("ALTER TABLE pipeline_metrics ADD COLUMN details_json TEXT")
            if "clips_ready" not in vid_cols:
                conn.execute("ALTER TABLE videos ADD COLUMN clips_ready INTEGER DEFAULT 0")
            if "is_live" not in vid_cols:
                conn.execute("ALTER TABLE videos ADD COLUMN is_live INTEGER DEFAULT 0")
            if "first_clip_ready_ms" not in vid_cols:
                conn.execute("ALTER TABLE videos ADD COLUMN first_clip_ready_ms REAL DEFAULT 0.0")
            if "perf_summary_json" not in vid_cols:
                conn.execute("ALTER TABLE videos ADD COLUMN perf_summary_json TEXT DEFAULT '{}'")

            # One-time accurate backfill of login metadata from real existing sessions rows
            if login_cols_migrated:
                sess_stats = conn.execute(
                    "SELECT user_id, COUNT(*) AS cnt, MAX(created_at) AS max_ts FROM sessions GROUP BY user_id"
                ).fetchall()
                for st in sess_stats:
                    conn.execute(
                        """
                        UPDATE users
                        SET login_count = ?, last_login_at = COALESCE(last_login_at, ?), last_active_at = COALESCE(last_active_at, ?)
                        WHERE id = ? AND COALESCE(login_count, 0) = 0 AND last_login_at IS NULL
                        """,
                        (int(st["cnt"]), st["max_ts"], st["max_ts"], st["user_id"]),
                    )

            # One-time owner / configured ADMIN_EMAILS role assignment
            admin_emails = _parse_admin_emails()
            if admin_emails:
                placeholders = ",".join("?" for _ in admin_emails)
                conn.execute(
                    f"UPDATE users SET role = 'admin' WHERE LOWER(email) IN ({placeholders})",
                    tuple(admin_emails),
                )
            elif role_just_migrated:
                admin_cnt = conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]
                if admin_cnt == 0:
                    first_row = conn.execute(
                        "SELECT id FROM users ORDER BY created_at ASC LIMIT 1"
                    ).fetchone()
                    if first_row:
                        conn.execute("UPDATE users SET role = 'admin' WHERE id = ?", (first_row["id"],))


def upsert_user(user: Dict[str, Any]) -> None:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO users (
                    id, email, password_hash, full_name, avatar_url, plan, role, status,
                    credits, videos_processed, clips_generated, login_count,
                    last_login_at, last_active_at, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    email=excluded.email,
                    password_hash=excluded.password_hash,
                    full_name=excluded.full_name,
                    avatar_url=excluded.avatar_url,
                    plan=excluded.plan,
                    role=excluded.role,
                    status=excluded.status,
                    credits=excluded.credits,
                    videos_processed=excluded.videos_processed,
                    clips_generated=excluded.clips_generated,
                    login_count=excluded.login_count,
                    last_login_at=excluded.last_login_at,
                    last_active_at=excluded.last_active_at
                """,
                (
                    user["id"],
                    user["email"],
                    user["password_hash"],
                    user.get("full_name", "") or "",
                    user.get("avatar_url", "") or "",
                    user.get("plan", "free"),
                    user.get("role", "user") or "user",
                    user.get("status", "active") or "active",
                    int(user.get("credits", 10)),
                    int(user.get("videos_processed", 0)),
                    int(user.get("clips_generated", 0)),
                    int(user.get("login_count", 0)),
                    _to_utc_iso(user.get("last_login_at")),
                    _to_utc_iso(user.get("last_active_at")),
                    _to_utc_iso(user.get("created_at") or _utc_now()),
                ),
            )


def delete_user_record(user_id: str) -> None:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM auth_events WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM clips WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM videos WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM credit_transactions WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))


def save_session(token: str, user_id: str, expires_at: datetime) -> None:
    now_iso = _utc_now().isoformat()
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (token, user_id, expires_at, created_at, last_active_at, revoked_at)
                VALUES (?, ?, ?, ?, ?, NULL)
                """,
                (token, user_id, expires_at.isoformat(), now_iso, now_iso),
            )


def delete_session(token: str) -> None:
    """Revoke session token while retaining created/ended timestamp in sessions table."""
    now_iso = _utc_now().isoformat()
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute(
                "UPDATE sessions SET revoked_at = COALESCE(revoked_at, ?), last_active_at = ? WHERE token = ?",
                (now_iso, now_iso, token),
            )


def revoke_user_sessions(user_id: str) -> int:
    """Invalidate all active sessions for a user."""
    now_iso = _utc_now().isoformat()
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                (now_iso, user_id),
            )
            return int(cur.rowcount or 0)


def touch_user_activity(user_id: str, session_token: Optional[str] = None, active_at: Optional[datetime] = None) -> None:
    """Persist user & session last_active_at timestamps."""
    ts_iso = (active_at or _utc_now()).isoformat()
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute("UPDATE users SET last_active_at = ? WHERE id = ?", (ts_iso, user_id))
            if session_token:
                conn.execute(
                    "UPDATE sessions SET last_active_at = ? WHERE token = ? AND revoked_at IS NULL",
                    (ts_iso, session_token),
                )


def record_auth_event(
    user_id: str,
    event_type: str,
    ip_address: str = "",
    user_agent: str = "",
    session_token: str = "",
    created_at: Optional[datetime] = None,
) -> None:
    """Record a real authentication or session activity event without storing raw tokens."""
    ts_iso = (created_at or _utc_now()).isoformat()
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO auth_events (id, user_id, event_type, ip_address, user_agent, session_token_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    user_id,
                    event_type,
                    (ip_address or "")[:64],
                    (user_agent or "")[:200],
                    _token_fingerprint(session_token),
                    ts_iso,
                ),
            )


def get_auth_events(limit: int = 80, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            if user_id:
                rows = conn.execute(
                    """
                    SELECT e.*, u.email, u.full_name
                    FROM auth_events e
                    LEFT JOIN users u ON u.id = e.user_id
                    WHERE e.user_id = ?
                    ORDER BY e.created_at DESC
                    LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT e.*, u.email, u.full_name
                    FROM auth_events e
                    LEFT JOIN users u ON u.id = e.user_id
                    ORDER BY e.created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [
                {
                    "id": r["id"],
                    "user_id": r["user_id"],
                    "user_email": r["email"] or "",
                    "user_name": r["full_name"] or "",
                    "event_type": r["event_type"],
                    "ip_address": r["ip_address"] or "",
                    "session_id": r["session_token_id"] or "",
                    "created_at": r["created_at"],
                }
                for r in rows
            ]


def record_admin_audit(
    admin_user_id: str,
    admin_email: str,
    action: str,
    target_user_id: Optional[str] = None,
    target_email: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    ip_address: str = "",
) -> None:
    """Persist an immutable audit log entry for security-sensitive admin actions."""
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO admin_audit_logs (
                    id, admin_user_id, admin_email, action, target_user_id, target_email,
                    details_json, ip_address, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    admin_user_id,
                    admin_email,
                    action,
                    target_user_id,
                    target_email,
                    json.dumps(details or {}),
                    (ip_address or "")[:64],
                    _utc_now().isoformat(),
                ),
            )


def get_admin_audit_logs(limit: int = 80) -> List[Dict[str, Any]]:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            rows = conn.execute(
                "SELECT * FROM admin_audit_logs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                try:
                    parsed_details = json.loads(r["details_json"] or "{}")
                except Exception:
                    parsed_details = {}
                out.append(
                    {
                        "id": r["id"],
                        "admin_user_id": r["admin_user_id"],
                        "admin_email": r["admin_email"],
                        "action": r["action"],
                        "target_user_id": r["target_user_id"],
                        "target_email": r["target_email"],
                        "details": parsed_details,
                        "ip_address": r["ip_address"] or "",
                        "created_at": r["created_at"],
                    }
                )
            return out


def upsert_video(video: Dict[str, Any]) -> None:
    with _db_lock:
        init_db()
        transcript_json = json.dumps(video["transcript"]) if video.get("transcript") else None
        perf_json = json.dumps(video["perf_summary"]) if video.get("perf_summary") else "{}"
        with closing(_connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO videos (
                    id, user_id, title, source_type, youtube_url, youtube_id, filename,
                    filepath, subtitle_file, file_size, duration, resolution, status,
                    progress, current_step, message, clips_count, clips_ready, is_live,
                    first_clip_ready_ms, perf_summary_json, credit_charged,
                    transcript_json, created_at, updated_at, submission_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    filename=excluded.filename,
                    filepath=excluded.filepath,
                    subtitle_file=excluded.subtitle_file,
                    file_size=excluded.file_size,
                    duration=excluded.duration,
                    resolution=excluded.resolution,
                    status=excluded.status,
                    progress=excluded.progress,
                    current_step=excluded.current_step,
                    message=excluded.message,
                    clips_count=excluded.clips_count,
                    clips_ready=excluded.clips_ready,
                    is_live=excluded.is_live,
                    first_clip_ready_ms=excluded.first_clip_ready_ms,
                    perf_summary_json=excluded.perf_summary_json,
                    credit_charged=excluded.credit_charged,
                    transcript_json=excluded.transcript_json,
                    updated_at=excluded.updated_at,
                    submission_json=excluded.submission_json
                """,
                (
                    video["id"],
                    video["user_id"],
                    video.get("title", "Untitled Video"),
                    video.get("source_type", "upload"),
                    video.get("youtube_url"),
                    video.get("youtube_id"),
                    video.get("filename"),
                    video.get("filepath"),
                    video.get("subtitle_file"),
                    int(video.get("file_size") or 0),
                    video.get("duration"),
                    video.get("resolution"),
                    _enum_val(video.get("status", "pending")),
                    float(video.get("progress") or 0.0),
                    video.get("current_step", "") or "",
                    video.get("message", "") or "",
                    int(video.get("clips_count") or 0),
                    int(video.get("clips_ready") or 0),
                    1 if video.get("is_live") else 0,
                    float(video.get("first_clip_ready_ms") or 0.0),
                    perf_json,
                    int(video.get("credit_charged") or 0),
                    transcript_json,
                    _to_iso(video.get("created_at") or datetime.now()),
                    _to_iso(video.get("updated_at")),
                    json.dumps({
                        key: video[key] for key in ("submitted_at", "ingestion_ms", "max_duration_minutes")
                        if key in video
                    }),
                ),
            )


def delete_video_record(project_id: str) -> None:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute("DELETE FROM clips WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM videos WHERE id = ?", (project_id,))


def upsert_clip(clip: Dict[str, Any]) -> None:
    with _db_lock:
        init_db()
        qr_json = json.dumps(clip["quality_report"]) if clip.get("quality_report") else None
        kfs_json = json.dumps(clip["crop_keyframes"]) if clip.get("crop_keyframes") else None
        with closing(_connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO clips (
                    id, project_id, user_id, title, description, category,
                    start_time, end_time, duration, engagement_score,
                    hook_strength, emotional_intensity, curiosity, story_completeness,
                    visual_engagement, shareability, surprise_factor, information_value,
                    reasoning, quality_report_json, preset, aspect_ratio, caption_template,
                    has_captions, add_zoom, remove_silence, normalize_audio, speaker_x_norm,
                    transcript_excerpt, video_url, thumbnail_url, status, created_at,
                    subtitle_font_size, subtitle_font,
                    subtitle_text_color, subtitle_highlight_color, subtitle_bg_color,
                    subtitle_outline, subtitle_position, subtitle_animation, subtitle_word_highlight,
                    subtitle_language, crop_y_norm, crop_zoom, crop_mode, crop_keyframes_json, editorial_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    description=excluded.description,
                    category=excluded.category,
                    start_time=excluded.start_time,
                    end_time=excluded.end_time,
                    duration=excluded.duration,
                    engagement_score=excluded.engagement_score,
                    hook_strength=excluded.hook_strength,
                    emotional_intensity=excluded.emotional_intensity,
                    curiosity=excluded.curiosity,
                    story_completeness=excluded.story_completeness,
                    visual_engagement=excluded.visual_engagement,
                    shareability=excluded.shareability,
                    surprise_factor=excluded.surprise_factor,
                    information_value=excluded.information_value,
                    reasoning=excluded.reasoning,
                    quality_report_json=excluded.quality_report_json,
                    preset=excluded.preset,
                    aspect_ratio=excluded.aspect_ratio,
                    caption_template=excluded.caption_template,
                    subtitle_font_size=excluded.subtitle_font_size,
                    subtitle_font=excluded.subtitle_font,
                    subtitle_text_color=excluded.subtitle_text_color,
                    subtitle_highlight_color=excluded.subtitle_highlight_color,
                    subtitle_bg_color=excluded.subtitle_bg_color,
                    subtitle_outline=excluded.subtitle_outline,
                    subtitle_position=excluded.subtitle_position,
                    subtitle_animation=excluded.subtitle_animation,
                    subtitle_word_highlight=excluded.subtitle_word_highlight,
                    subtitle_language=excluded.subtitle_language,
                    has_captions=excluded.has_captions,
                    add_zoom=excluded.add_zoom,
                    remove_silence=excluded.remove_silence,
                    normalize_audio=excluded.normalize_audio,
                    speaker_x_norm=excluded.speaker_x_norm,
                    crop_y_norm=excluded.crop_y_norm,
                    crop_zoom=excluded.crop_zoom,
                    crop_mode=excluded.crop_mode,
                    editorial_json=excluded.editorial_json,
                    crop_keyframes_json=excluded.crop_keyframes_json,
                    transcript_excerpt=excluded.transcript_excerpt,
                    video_url=excluded.video_url,
                    thumbnail_url=excluded.thumbnail_url,
                    status=excluded.status
                """,
                (
                    clip["id"],
                    clip["project_id"],
                    clip.get("user_id", ""),
                    clip["title"],
                    clip.get("description", ""),
                    _enum_val(clip.get("category", "informative")),
                    float(clip["start_time"]),
                    float(clip["end_time"]),
                    float(clip["duration"]),
                    float(clip["engagement_score"]),
                    float(clip.get("hook_strength") or 0.0),
                    float(clip.get("emotional_intensity") or 0.0),
                    float(clip.get("curiosity") or 0.0),
                    float(clip.get("story_completeness") or 0.0),
                    float(clip.get("visual_engagement") or 0.0),
                    float(clip.get("shareability") or 0.0),
                    float(clip.get("surprise_factor") or 0.0),
                    float(clip.get("information_value") or 0.0),
                    clip.get("reasoning", "") or "",
                    qr_json,
                    _enum_val(clip.get("preset", "podcast")),
                    _enum_val(clip.get("aspect_ratio", "9:16")),
                    _enum_val(clip.get("caption_template", "karaoke")),
                    1 if clip.get("has_captions", True) else 0,
                    1 if clip.get("add_zoom", True) else 0,
                    1 if clip.get("remove_silence", False) else 0,
                    1 if clip.get("normalize_audio", True) else 0,
                    float(clip.get("speaker_x_norm", 0.5)),
                    clip.get("transcript_excerpt", "") or "",
                    clip.get("video_url", "") or "",
                    clip.get("thumbnail_url", "") or "",
                    _enum_val(clip.get("status", "completed")),
                    _to_iso(clip.get("created_at") or datetime.now()),
                    int(clip.get("subtitle_font_size") or 44),
                    str(clip.get("subtitle_font") or "auto"),
                    (str(clip["subtitle_text_color"]).strip() or None) if clip.get("subtitle_text_color") else None,
                    (str(clip["subtitle_highlight_color"]).strip() or None) if clip.get("subtitle_highlight_color") else None,
                    (str(clip["subtitle_bg_color"]).strip() or None) if clip.get("subtitle_bg_color") else None,
                    str(clip.get("subtitle_outline") or "auto"),
                    str(clip.get("subtitle_position") or "bottom"),
                    str(clip.get("subtitle_animation") or "auto"),
                    1 if clip.get("subtitle_word_highlight", True) else 0,
                    str(clip.get("subtitle_language") or "en"),
                    float(clip.get("crop_y_norm", 0.38)),
                    float(clip.get("crop_zoom", 1.0)),
                    str(clip.get("crop_mode") or "auto"),
                    kfs_json,
                    json.dumps(clip["editorial"]) if clip.get("editorial") else None,
                ),
            )


def delete_clip_record(clip_id: str) -> None:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute("DELETE FROM clips WHERE id = ?", (clip_id,))


def delete_project_clips(project_id: str) -> None:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute("DELETE FROM clips WHERE project_id = ?", (project_id,))


def record_credit_transaction(
    user_id: str,
    delta: int,
    balance_after: int,
    reason: str,
    project_id: Optional[str] = None,
) -> None:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO credit_transactions (id, user_id, delta, balance_after, reason, project_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), user_id, delta, balance_after, reason, project_id, datetime.now().isoformat()),
            )


def get_credit_transactions(user_id: str, limit: int = 25) -> List[Dict[str, Any]]:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            rows = conn.execute(
                "SELECT * FROM credit_transactions WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "delta": r["delta"],
                    "balance_after": r["balance_after"],
                    "reason": r["reason"],
                    "project_id": r["project_id"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]


def count_user_monthly_uploads(user_id: str) -> int:
    month_prefix = datetime.now().strftime("%Y-%m")
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM videos WHERE user_id = ? AND created_at LIKE ?",
                (user_id, f"{month_prefix}%"),
            ).fetchone()
            return int(row["cnt"]) if row else 0


def load_initial_state() -> Tuple[Dict[str, Dict], Dict[str, Dict], Dict[str, Dict], Dict[str, Dict]]:
    """Load persisted users, active sessions, videos, and clips from SQLite."""
    init_db()
    users_by_email: Dict[str, Dict] = {}
    users_by_id: Dict[str, Dict] = {}
    sessions: Dict[str, Dict] = {}
    videos: Dict[str, Dict] = {}
    clips: Dict[str, Dict] = {}

    active_states = {
        "downloading", "uploading", "extracting_audio",
        "transcribing", "analyzing", "generating_clips", "rendering",
    }
    now_utc = datetime.now(timezone.utc)

    with _db_lock:
        with closing(_connect()) as conn, conn:
            for r in conn.execute("SELECT * FROM users").fetchall():
                u = {
                    "id": r["id"],
                    "email": r["email"],
                    "password_hash": r["password_hash"],
                    "full_name": r["full_name"] or "",
                    "avatar_url": r["avatar_url"] or "",
                    "plan": r["plan"] or "free",
                    "role": (r["role"] if "role" in r.keys() and r["role"] else "user"),
                    "status": (r["status"] if "status" in r.keys() and r["status"] else "active"),
                    "credits": int(r["credits"]),
                    "videos_processed": int(r["videos_processed"]),
                    "clips_generated": int(r["clips_generated"]),
                    "login_count": int(r["login_count"] if "login_count" in r.keys() and r["login_count"] is not None else 0),
                    "last_login_at": _parse_dt_utc(r["last_login_at"]) if "last_login_at" in r.keys() else None,
                    "last_active_at": _parse_dt_utc(r["last_active_at"]) if "last_active_at" in r.keys() else None,
                    "created_at": _parse_dt_utc(r["created_at"]),
                }
                users_by_email[u["email"]] = u
                users_by_id[u["id"]] = u

            for r in conn.execute("SELECT * FROM sessions").fetchall():
                if "revoked_at" in r.keys() and r["revoked_at"]:
                    continue
                exp = _parse_dt_utc(r["expires_at"])
                uid = r["user_id"]
                if exp and exp > now_utc and uid in users_by_id and users_by_id[uid].get("status", "active") == "active":
                    sessions[r["token"]] = users_by_id[uid]

            for r in conn.execute("SELECT * FROM videos").fetchall():
                st = r["status"]
                step = r["current_step"] or ""
                msg = r["message"] or ""
                if st in active_states:
                    st = "failed"
                    step = "Interrupted by server restart"
                    msg = "Server restarted during processing. Click Retry Processing to resume."
                    conn.execute(
                        "UPDATE videos SET status=?, progress=0, current_step=?, message=? WHERE id=?",
                        (st, step, msg, r["id"]),
                    )
                v = {
                    "id": r["id"],
                    "user_id": r["user_id"],
                    "title": r["title"],
                    "source_type": r["source_type"],
                    "youtube_url": r["youtube_url"],
                    "youtube_id": r["youtube_id"],
                    "filename": r["filename"],
                    "filepath": r["filepath"],
                    "subtitle_file": r["subtitle_file"],
                    "file_size": r["file_size"],
                    "duration": r["duration"],
                    "resolution": r["resolution"],
                    "status": st,
                    "progress": float(r["progress"] or 0.0),
                    "current_step": step,
                    "message": msg,
                    "clips_count": int(r["clips_count"] or 0),
                    "clips_ready": int(r["clips_ready"] if "clips_ready" in r.keys() and r["clips_ready"] is not None else 0),
                    "is_live": bool(r["is_live"] if "is_live" in r.keys() and r["is_live"] else 0),
                    "first_clip_ready_ms": float(r["first_clip_ready_ms"] if "first_clip_ready_ms" in r.keys() and r["first_clip_ready_ms"] is not None else 0.0),
                    "perf_summary": (json.loads(r["perf_summary_json"]) if "perf_summary_json" in r.keys() and r["perf_summary_json"] else {}),
                    "credit_charged": int(r["credit_charged"] or 0),
                    "transcript": json.loads(r["transcript_json"]) if r["transcript_json"] else None,
                    **(json.loads(r["submission_json"]) if r["submission_json"] else {}),
                    "created_at": _from_iso(r["created_at"]) or datetime.now(),
                    "updated_at": _from_iso(r["updated_at"]),
                }
                videos[v["id"]] = v

            for r in conn.execute("SELECT * FROM clips").fetchall():
                c = {
                    "id": r["id"],
                    "project_id": r["project_id"],
                    "user_id": r["user_id"] or "",
                    "title": r["title"],
                    "description": r["description"] or "",
                    "category": r["category"],
                    "start_time": float(r["start_time"]),
                    "end_time": float(r["end_time"]),
                    "duration": float(r["duration"]),
                    "engagement_score": float(r["engagement_score"]),
                    "hook_strength": float(r["hook_strength"] or 0.0),
                    "emotional_intensity": float(r["emotional_intensity"] or 0.0),
                    "curiosity": float(r["curiosity"] or 0.0),
                    "story_completeness": float(r["story_completeness"] or 0.0),
                    "visual_engagement": float(r["visual_engagement"] or 0.0),
                    "shareability": float(r["shareability"] or 0.0),
                    "surprise_factor": float(r["surprise_factor"] or 0.0),
                    "information_value": float(r["information_value"] or 0.0),
                    "reasoning": r["reasoning"] or "",
                    "quality_report": json.loads(r["quality_report_json"]) if r["quality_report_json"] else None,
                    "editorial": json.loads(r["editorial_json"]) if r["editorial_json"] else None,
                    "preset": r["preset"] or "podcast",
                    "aspect_ratio": r["aspect_ratio"] or "9:16",
                    "caption_template": r["caption_template"] or "karaoke",
                    "subtitle_font_size": int(r["subtitle_font_size"] if "subtitle_font_size" in r.keys() and r["subtitle_font_size"] else 44),
                    "subtitle_font": (r["subtitle_font"] if "subtitle_font" in r.keys() and r["subtitle_font"] else "auto"),
                    "subtitle_text_color": (r["subtitle_text_color"] if "subtitle_text_color" in r.keys() and r["subtitle_text_color"] else None),
                    "subtitle_highlight_color": (r["subtitle_highlight_color"] if "subtitle_highlight_color" in r.keys() and r["subtitle_highlight_color"] else None),
                    "subtitle_bg_color": (r["subtitle_bg_color"] if "subtitle_bg_color" in r.keys() and r["subtitle_bg_color"] else None),
                    "subtitle_outline": (r["subtitle_outline"] if "subtitle_outline" in r.keys() and r["subtitle_outline"] else "auto"),
                    "subtitle_position": (r["subtitle_position"] if "subtitle_position" in r.keys() and r["subtitle_position"] else "bottom"),
                    "subtitle_animation": (r["subtitle_animation"] if "subtitle_animation" in r.keys() and r["subtitle_animation"] else "auto"),
                    "subtitle_word_highlight": (bool(r["subtitle_word_highlight"]) if "subtitle_word_highlight" in r.keys() and r["subtitle_word_highlight"] is not None else True),
                    "subtitle_language": (r["subtitle_language"] if "subtitle_language" in r.keys() and r["subtitle_language"] else "en"),
                    "has_captions": bool(r["has_captions"]),
                    "add_zoom": bool(r["add_zoom"]),
                    "remove_silence": bool(r["remove_silence"]),
                    "normalize_audio": bool(r["normalize_audio"]),
                    "speaker_x_norm": float(r["speaker_x_norm"] if r["speaker_x_norm"] is not None else 0.5),
                    "crop_y_norm": float(r["crop_y_norm"] if "crop_y_norm" in r.keys() and r["crop_y_norm"] is not None else 0.38),
                    "crop_zoom": float(r["crop_zoom"] if "crop_zoom" in r.keys() and r["crop_zoom"] is not None else 1.0),
                    "crop_mode": (r["crop_mode"] if "crop_mode" in r.keys() and r["crop_mode"] else "auto"),
                    "crop_keyframes": (json.loads(r["crop_keyframes_json"]) if "crop_keyframes_json" in r.keys() and r["crop_keyframes_json"] else None),
                    "transcript_excerpt": r["transcript_excerpt"] or "",
                    "video_url": r["video_url"] or "",
                    "thumbnail_url": r["thumbnail_url"] or "",
                    "status": r["status"] or "completed",
                    "created_at": _from_iso(r["created_at"]) or datetime.now(),
                }
                clips[c["id"]] = c

    return users_by_email, sessions, videos, clips


def record_pipeline_metric(metric: Dict[str, Any]) -> None:
    """Persist real measured per-job stage timings and resource snapshots."""
    row_id = metric.get("id") or str(uuid.uuid4())
    now_iso = _utc_now().isoformat()
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO pipeline_metrics (
                    id, project_id, user_id, job_type, source_duration_sec, clips_generated,
                    encoder_used, worker_count, queue_wait_ms, ingestion_ms, audio_extract_ms,
                    transcription_ms, analysis_ms, render_ms, upload_ms, first_clip_ready_ms,
                    total_ms, cpu_percent, gpu_percent, ram_used_mb, ram_percent, status, created_at, details_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    clips_generated=excluded.clips_generated,
                    encoder_used=excluded.encoder_used,
                    worker_count=excluded.worker_count,
                    queue_wait_ms=excluded.queue_wait_ms,
                    ingestion_ms=excluded.ingestion_ms,
                    audio_extract_ms=excluded.audio_extract_ms,
                    transcription_ms=excluded.transcription_ms,
                    analysis_ms=excluded.analysis_ms,
                    render_ms=excluded.render_ms,
                    upload_ms=excluded.upload_ms,
                    first_clip_ready_ms=excluded.first_clip_ready_ms,
                    total_ms=excluded.total_ms,
                    cpu_percent=excluded.cpu_percent,
                    gpu_percent=excluded.gpu_percent,
                    ram_used_mb=excluded.ram_used_mb,
                    ram_percent=excluded.ram_percent,
                    status=excluded.status,
                    details_json=excluded.details_json
                """,
                (
                    row_id,
                    metric["project_id"],
                    metric.get("user_id") or "",
                    metric.get("job_type") or "vod",
                    float(metric.get("source_duration_sec") or 0.0),
                    int(metric.get("clips_generated") or 0),
                    metric.get("encoder_used") or "libx264",
                    int(metric.get("worker_count") or 1),
                    float(metric.get("queue_wait_ms") or 0.0),
                    float(metric.get("ingestion_ms") or 0.0),
                    float(metric.get("audio_extract_ms") or 0.0),
                    float(metric.get("transcription_ms") or 0.0),
                    float(metric.get("analysis_ms") or 0.0),
                    float(metric.get("render_ms") or 0.0),
                    float(metric.get("upload_ms") or 0.0),
                    float(metric.get("first_clip_ready_ms") or 0.0),
                    float(metric.get("total_ms") or 0.0),
                    float(metric.get("cpu_percent") or 0.0),
                    float(metric.get("gpu_percent") or 0.0),
                    float(metric.get("ram_used_mb") or 0.0),
                    float(metric.get("ram_percent") or 0.0),
                    metric.get("status") or "completed",
                    metric.get("created_at") or now_iso,
                    json.dumps(metric.get("details")) if metric.get("details") else None,
                ),
            )


def get_pipeline_metrics(limit: int = 50) -> List[Dict[str, Any]]:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            rows = conn.execute(
                """
                SELECT m.*, v.title AS project_title
                FROM pipeline_metrics m
                LEFT JOIN videos v ON v.id = m.project_id
                ORDER BY m.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]


def upsert_queue_job(job: Dict[str, Any]) -> None:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO queue_jobs (
                    id, project_id, job_type, priority, status, attempts, max_retries,
                    payload_json, enqueued_at, started_at, completed_at, last_error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status=excluded.status,
                    attempts=excluded.attempts,
                    started_at=excluded.started_at,
                    completed_at=excluded.completed_at,
                    last_error=excluded.last_error
                """,
                (
                    job["id"],
                    job["project_id"],
                    job.get("job_type", "vod"),
                    int(job.get("priority", 2)),
                    job.get("status", "queued"),
                    int(job.get("attempts", 0)),
                    int(job.get("max_retries", 2)),
                    json.dumps(job.get("payload") or {}),
                    job.get("enqueued_at") or _utc_now().isoformat(),
                    job.get("started_at"),
                    job.get("completed_at"),
                    (job.get("last_error") or "")[:500],
                ),
            )


def get_queue_jobs(limit: int = 50) -> List[Dict[str, Any]]:
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            rows = conn.execute(
                "SELECT * FROM queue_jobs ORDER BY enqueued_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["payload"] = json.loads(d.pop("payload_json") or "{}")
                except Exception:
                    d["payload"] = {}
                out.append(d)
            return out


def mark_stale_queue_jobs_interrupted() -> int:
    now_iso = _utc_now().isoformat()
    with _db_lock:
        init_db()
        with closing(_connect()) as conn, conn:
            cur = conn.execute(
                """
                UPDATE queue_jobs
                SET status = 'failed', completed_at = ?, last_error = 'Interrupted by server restart'
                WHERE status IN ('queued', 'running')
                """,
                (now_iso,),
            )
            return int(cur.rowcount or 0)
