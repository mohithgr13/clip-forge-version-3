from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from app.core import gemini_usage
from app.core.config import settings
from app.core.database import init_db


class GeminiUsageTests(TestCase):
    def test_quota_resets_at_pacific_midnight_in_winter_and_summer(self):
        for month, reset_hour in ((12, 8), (7, 7)):
            reset = datetime(2026, month, 10, reset_hour, tzinfo=timezone.utc)
            with self.subTest(month=month):
                before = reset.replace(hour=reset_hour - 1)
                self.assertEqual(gemini_usage._quota_window(before), (f"2026-{month:02}-09", reset))
                self.assertEqual(gemini_usage._quota_window(reset)[0], f"2026-{month:02}-10")

    def test_persisted_count_percentage_and_configured_model(self):
        with TemporaryDirectory() as temporary, patch.object(settings, "SQLITE_DB_PATH", str(Path(temporary) / "app.db")), patch.multiple(
            settings, LLM_PROVIDER="gemini", GOOGLE_API_KEY="fixture", LLM_MODEL="gemini-test",
            GEMINI_DAILY_REQUEST_LIMIT=20,
        ):
            init_db()
            now = datetime.now(timezone.utc)
            for model in ("gemini-test", "models/gemini-test", "different-model"):
                gemini_usage.record_gemini_request(model, now)
            usage = gemini_usage.gemini_usage()
            self.assertEqual((usage["used"], usage["limit"], usage["percent"]), (2, 20, 10.0))
            with patch.object(settings, "GEMINI_DAILY_REQUEST_LIMIT", None):
                self.assertIsNone(gemini_usage.gemini_usage()["percent"])
