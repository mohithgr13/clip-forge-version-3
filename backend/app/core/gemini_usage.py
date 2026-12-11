"""Count accepted Gemini requests made by this ClipForge installation."""
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.core.config import settings
from app.core.database import _connect

logger = logging.getLogger(__name__)


def _quota_window(now):
    pacific = ZoneInfo("America/Los_Angeles")
    day = now.astimezone(pacific).date()
    next_reset = datetime.combine(day + timedelta(days=1), time.min, tzinfo=pacific)
    return day.isoformat(), next_reset.astimezone(timezone.utc)


def record_gemini_request(model, requested_at):
    day, _ = _quota_window(requested_at)
    try:
        with closing(_connect()) as conn, conn:
            conn.execute(
                """INSERT INTO gemini_daily_usage (model, pacific_day, requests_used)
                   VALUES (?, ?, 1)
                   ON CONFLICT (model, pacific_day)
                   DO UPDATE SET requests_used = requests_used + 1""",
                (model.removeprefix("models/"), day),
            )
    except (sqlite3.Error, ZoneInfoNotFoundError):
        logger.warning("Could not record Gemini request usage", exc_info=True)


def gemini_usage():
    if settings.LLM_PROVIDER.lower() != "gemini" or not settings.GOOGLE_API_KEY.strip():
        return None
    day, next_reset = _quota_window(datetime.now(timezone.utc))
    model = settings.LLM_MODEL.strip().removeprefix("models/")
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT requests_used FROM gemini_daily_usage WHERE model = ? AND pacific_day = ?",
            (model, day),
        ).fetchone()
    used = row[0] if row else 0
    limit = settings.GEMINI_DAILY_REQUEST_LIMIT
    return {
        "model": model,
        "used": used,
        "limit": limit if limit is not None and limit >= 0 else None,
        "percent": round(used * 100 / limit, 1) if limit is not None and limit > 0 else None,
        "resets_at": next_reset.isoformat(),
    }
