import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from app.services.analysis import clip_first


def proposal(start, end, score=8):
    return {
        "start_time": start, "end_time": end, "title": "Complete explanation",
        "category": "informative", "context_complete": True, "interest": score,
        "hook": score, "payoff": score, "reasoning": "The answer stands alone.",
    }


class ClipFirstTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.record_usage = self.enterContext(patch.object(clip_first, "record_gemini_request"))

    def test_prefers_filling_the_requested_count_to_one_overlapping_high_score(self):
        rows = [proposal(0, 50, 10), proposal(0, 20), proposal(25, 50)]
        valid = list(clip_first._validated_candidates(rows, (0, 70, 0, 70), 15, 60, 0, 0))
        result = clip_first._choose_nonoverlapping(valid, 2, [])
        self.assertEqual(sorted((c["start_time"], c["end_time"]) for c in result), [(0, 20), (25, 50)])

    def test_disallows_wrong_chapter_partial_context_and_invalid_times(self):
        chapter = (580, 650, 600, 650)
        rows = [proposal(25, 50), proposal(0, 18), {**proposal(25, 50), "context_complete": False},
                proposal(float("nan"), 50), proposal(35, 100)]
        valid = list(clip_first._validated_candidates(rows, chapter, 15, 60, 0.2, 0.35))
        self.assertEqual([(c["start_time"], c["end_time"]) for c in valid], [(604.8, 630.35)])

    async def test_gemini_gets_audio_and_returns_structured_ranges(self):
        rows = [proposal(10, 31)]
        def respond(request):
            payload = json.loads(request.content)
            self.assertEqual(request.url.host, "generativelanguage.googleapis.com")
            self.assertNotIn("key=", str(request.url))
            self.assertEqual(payload["contents"][0]["parts"][1]["inlineData"],
                             {"mimeType": "audio/mpeg", "data": "YXVkaW8="})
            self.assertEqual(payload["generationConfig"]["responseSchema"]["type"], "ARRAY")
            return httpx.Response(200, json={"candidates": [
                {"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(rows)}]}}
            ]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            result = await clip_first._request_candidates(client, b"audio", (0, 70, 0, 70), 10, 15, 60, [])
        self.assertEqual(result, rows)

    async def test_retries_a_timeout_and_service_unavailability(self):
        rows = [proposal(10, 31)]
        requests = []

        def respond(request):
            requests.append(request.content)
            if len(requests) == 1:
                raise httpx.ReadTimeout("test timeout", request=request)
            if len(requests) == 2:
                return httpx.Response(503)
            return httpx.Response(200, json={"candidates": [
                {"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(rows)}]}}
            ]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with patch.object(clip_first.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                result = await clip_first._request_candidates(client, b"audio", (0, 70, 0, 70), 10, 15, 60, [])
        self.assertEqual(result, rows)
        self.record_usage.assert_called_once()
        self.assertEqual(requests, [requests[0]] * 3)
        self.assertEqual([call.args for call in sleep.await_args_list], [(1.0,), (2.0,)])

    async def test_stops_after_bounded_connection_retries(self):
        requests = []

        def respond(request):
            requests.append(request)
            raise httpx.ConnectError("test disconnect", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with patch.object(clip_first.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                with self.assertRaisesRegex(RuntimeError, "after automatic retries"):
                    await clip_first._request_candidates(client, b"audio", (0, 70, 0, 70), 10, 15, 60, [])
        self.assertEqual(len(requests), 3)
        self.assertEqual(sleep.await_count, 2)

    async def test_does_not_retry_key_rejection(self):
        for status in (401, 403):
            with self.subTest(status=status):
                requests = []

                def respond(request):
                    requests.append(request)
                    return httpx.Response(status)

                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                    with patch.object(clip_first.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                        with self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                            await clip_first._request_candidates(client, b"audio", (0, 70, 0, 70), 10, 15, 60, [])
                self.assertEqual(len(requests), 1)
                sleep.assert_not_awaited()

    async def test_rate_limit_retries_using_google_delay(self):
        rate_limits = (
            httpx.Response(429, headers={"Retry-After": "4"}),
            httpx.Response(429, json={"error": {"details": [
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "4s"}
            ]}}),
        )
        for rate_limit in rate_limits:
            with self.subTest(body=rate_limit.text):
                responses = iter([rate_limit, httpx.Response(200)])
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: next(responses))) as client:
                    with patch.object(clip_first.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                        result = await clip_first._post_audio_selection(client, "https://example.test", {})
                self.assertEqual(result.status_code, 200)
                sleep.assert_awaited_once_with(4.0)

    async def test_rate_limit_stops_for_daily_or_zero_quota(self):
        for quota_id, quota_value in (("GenerateRequestsPerDayPerProject", "10"), ("GenerateRequestsPerMinute", "0")):
            with self.subTest(quota_id=quota_id):
                response = httpx.Response(429, headers={"Retry-After": "5"}, json={"error": {"details": [
                    {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                     "violations": [{"quotaId": quota_id, "quotaValue": quota_value}]}
                ]}})
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response)) as client:
                    with patch.object(clip_first.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                        with self.assertRaisesRegex(RuntimeError, "Google AI Studio"):
                            await clip_first._post_audio_selection(client, "https://example.test", {})
                sleep.assert_not_awaited()

    async def test_rate_limit_without_hint_stops_after_two_retries(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(429))) as client:
            with patch.object(clip_first.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                    await clip_first._post_audio_selection(client, "https://example.test", {})
        self.assertEqual([call.args for call in sleep.await_args_list], [(15.0,), (30.0,)])

    async def test_analyzes_all_chapters_before_returning_fixed_ranges(self):
        progress = []
        async def respond(client, audio, chapter, count, minimum, maximum, categories):
            offset, _, core_start, _ = chapter
            return [proposal(core_start - offset + 4, core_start - offset + 20)]
        listener = AsyncMock(side_effect=respond)
        extract = AsyncMock(return_value=b"source audio")
        with patch.object(clip_first.settings, "GOOGLE_API_KEY", "fixture"), patch.object(
            clip_first.settings, "LLM_PROVIDER", "gemini"
        ), patch.object(clip_first, "_request_candidates", listener), patch.object(
            clip_first, "_ffmpeg_audio", extract
        ):
            chosen, reserves = await clip_first.select_from_audio(
                "source.mp4", 3050, 5, 15, 50, [], 0, 0, lambda done, total: progress.append((done, total))
            )
        self.assertEqual(listener.await_count, 6)
        self.assertEqual(len(chosen), 5)
        self.assertEqual(len(reserves), 1)
        self.assertEqual(max(row.args[1] + row.args[2] for row in extract.await_args_list), 3050)
        self.assertEqual(progress, [(i, 6) for i in range(7)])

    async def test_transcribes_only_five_selected_audio_slices_with_absolute_timestamps(self):
        candidates = [{"start_time": start, "end_time": start + 20} for start in (10, 80, 160, 250, 300)]
        def transcript(*args, **kwargs):
            self.assertEqual(extractor.await_count, 5)
            return {"language": "en", "segments": [
                {"start": 1.5, "end": 17.0, "text": "It works.",
                 "words": [{"word": "It", "start": 1.5, "end": 2.5},
                           {"word": "works.", "start": 16.5, "end": 17.0}]}
            ]}
        whisper = AsyncMock(side_effect=transcript)
        extractor = AsyncMock()
        with patch.object(clip_first, "_ffmpeg_audio", extractor), patch.object(
            clip_first, "transcribe_audio_progressive", whisper
        ):
            result = await clip_first.transcribe_selected("source.mp4", candidates, "en", lambda *_: None)
        self.assertEqual(whisper.await_count, 5)
        self.assertEqual(sorted((call.args[1], call.args[2]) for call in extractor.await_args_list),
                         [(start, 20) for start in (10, 80, 160, 250, 300)])
        self.assertEqual([segment["words"][0]["start"] for segment in result["segments"]],
                         [11.5, 81.5, 161.5, 251.5, 301.5])
        self.assertFalse(result["complete_for_analysis"])
        self.assertEqual(len(result["clip_caption_ranges"]), 5)

    async def test_replaces_only_the_failed_cut_with_a_separate_audio_slice(self):
        candidates = [{"start_time": start, "end_time": start + 20} for start in (10, 35, 60, 85, 110)]
        backups = [
            {**proposal(start, start + 20, score), "engagement_score": score * 10}
            for start, score in ((35, 10), (15, 9), (145, 8), (170, 7))
        ]

        def transcribe(path, **kwargs):
            truncated = path.endswith("clip-1.wav")
            end = 20.0 if truncated else 16.0
            return {"language": "en", "segments": [
                {"start": 1.0, "end": end, "text": "The explanation is complete.",
                 "words": [{"word": "complete.", "start": 14.0, "end": end}]}
            ]}

        whisper = AsyncMock(side_effect=transcribe)
        with patch.object(clip_first, "_ffmpeg_audio", AsyncMock()), patch.object(
            clip_first, "transcribe_audio_progressive", whisper
        ):
            result = await clip_first.transcribe_selected(
                "source.mp4", candidates, "en", lambda *_: None, reserves=backups
            )

        self.assertEqual([item["start_time"] for item in candidates], [10, 60, 85, 110, 145])
        self.assertEqual(whisper.await_count, 6)
        self.assertEqual(len({call.args[0] for call in whisper.await_args_list}), 6)
        self.assertEqual(result["segments"][-1]["end"], 161.0)
        self.assertEqual(result["transcribed_audio_seconds"], 120.0)

    async def test_keeps_verified_cuts_when_no_eligible_backup_remains(self):
        candidates = [{"start_time": start, "end_time": start + 20} for start in (10, 40)]
        good = {"language": "en", "segments": [
            {"start": 2.0, "end": 15.0, "text": "A complete thought.",
             "words": [{"word": "thought.", "start": 14.0, "end": 15.0}]}
        ]}
        with patch.object(clip_first, "_ffmpeg_audio", AsyncMock()), patch.object(
            clip_first, "transcribe_audio_progressive", AsyncMock(side_effect=[good, {"segments": []}])
        ):
            result = await clip_first.transcribe_selected("source.mp4", candidates, "en", lambda *_: None)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(result["clip_caption_ranges"], [{"start": 10, "end": 30, "language": "en"}])

    async def test_repairs_a_cut_through_the_last_word_with_neighboring_audio(self):
        candidates = [{"start_time": 10.0, "end_time": 25.0}]
        transcript = {"language": "en", "segments": [
            {"text": "The explanation is complete.", "start": 4.5, "end": 20.2,
             "words": [
                {"word": "The", "start": 4.5, "end": 5.2},
                {"word": "explanation", "start": 7.0, "end": 10.0},
                {"word": "is", "start": 13.0, "end": 14.0},
                {"word": "complete.", "start": 18.4, "end": 20.2},
            ]}
        ]}
        extraction = AsyncMock()
        with patch.object(clip_first, "_ffmpeg_audio", extraction), patch.object(
            clip_first, "transcribe_audio_progressive", AsyncMock(return_value=transcript)
        ):
            result = await clip_first.transcribe_selected(
                "source.mp4", candidates, "en", lambda *_: None, duration=60.0, minimum=15
            )

        self.assertEqual(extraction.await_args.args[1:3], (6.0, 23.0))
        self.assertAlmostEqual(candidates[0]["end_time"], 26.55)
        self.assertEqual(result["segments"][0]["words"][-1]["end"], 26.2)
        self.assertEqual(len(candidates), 1)

    def test_boundary_window_stops_between_adjacent_clips(self):
        window = clip_first._boundary_window(
            {"start_time": 10, "end_time": 30}, [(0, 9), (31, 50)], 60
        )
        self.assertEqual(window, (9.5, 30.5))

    async def test_rejects_a_cut_through_speech(self):
        transcript = {"language": "en", "segments": [
            {"text": "Full sentence.", "start": 1.0, "end": 20.0,
             "words": [{"word": "sentence.", "start": 18.0, "end": 20.0}]}
        ]}
        with patch.object(clip_first, "_ffmpeg_audio", AsyncMock()), patch.object(
            clip_first, "transcribe_audio_progressive", AsyncMock(return_value=transcript)
        ):
            with self.assertRaisesRegex(RuntimeError, "speech boundary"):
                await clip_first.transcribe_selected(
                    "source.mp4", [{"start_time": 10, "end_time": 30}], "en", lambda *_: None
                )
