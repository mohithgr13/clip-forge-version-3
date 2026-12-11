import asyncio
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from app.services.clipping import clip_generator


class RenderSchedulerTests(unittest.IsolatedAsyncioTestCase):
    async def test_replaces_failure_while_the_other_clip_is_still_rendering(self):
        reserve_started = asyncio.Event()
        delivered = []

        async def render(**kwargs):
            start = kwargs["start_time"]
            if start == 0:
                await asyncio.wait_for(reserve_started.wait(), timeout=2)
            elif start == 20:
                raise RuntimeError("fixture render failed")
            elif start == 40:
                reserve_started.set()
            return {"output_path": f"/outputs/test/{start}.mp4"}

        candidates = [{"start_time": start, "end_time": start + 15} for start in (0, 20, 40, 60)]
        renderer = AsyncMock(side_effect=render)
        with tempfile.TemporaryDirectory() as output, patch.object(
            clip_generator.settings, "OUTPUT_DIR", output
        ), patch.object(clip_generator, "_probe_source_meta", return_value={}), patch.object(
            clip_generator, "detect_hardware_profile", return_value={"render_workers": 2}
        ), patch.object(clip_generator, "render_single_clip", renderer):
            results = await clip_generator.generate_clip_files(
                "source.mp4", candidates, "test", target_count=2, on_clip_ready=delivered.append
            )
        self.assertEqual([clip["start_time"] for clip in results], [0, 40])
        self.assertCountEqual([clip["start_time"] for clip in delivered], [0, 40])
        self.assertEqual(renderer.await_count, 3)
