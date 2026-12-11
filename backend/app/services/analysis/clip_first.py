"""Audio-first VOD selection and clip-only transcription."""
import asyncio
import base64
from bisect import bisect_right
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from app.core.config import settings
from app.core.gemini_usage import record_gemini_request
from app.schemas.schemas import ClipCategory
from app.services.analysis.retention import apply_retention_rubric
from app.services.clipping.quality_checker import _needs_followup, validate_and_repair_candidates
from app.services.transcription.whisper_service import transcribe_audio_progressive


logger = logging.getLogger(__name__)

_RETRY_DELAYS = (1.0, 2.0, None)
_MAX_RATE_LIMIT_WAIT_SECONDS = 60.0
_RETRYABLE_STATUS = {408, 500, 502, 503, 504}
_CHAPTER_SECONDS = 600
_BOUNDARY_CONTEXT_SECONDS = 4.0
_MODEL_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/"
_CATEGORIES = {category.value for category in ClipCategory}
_PROPERTIES = {
    "start_time": {"type": "NUMBER"},
    "end_time": {"type": "NUMBER"},
    "title": {"type": "STRING"},
    "category": {"type": "STRING", "enum": sorted(_CATEGORIES)},
    "context_complete": {"type": "BOOLEAN"},
    "interest": {"type": "NUMBER"},
    "hook": {"type": "NUMBER"},
    "payoff": {"type": "NUMBER"},
    "reasoning": {"type": "STRING"},
}
_SCHEMA = {
    "type": "ARRAY",
    "items": {"type": "OBJECT", "properties": _PROPERTIES, "required": list(_PROPERTIES)},
}


async def _ffmpeg_audio(source_path, start, duration, *output):
    process = await asyncio.create_subprocess_exec(
        "ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-i", source_path,
        "-t", f"{duration:.3f}", "-vn", "-ac", "1", "-ar", "16000", *output,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        audio, _ = await process.communicate()
    except asyncio.CancelledError:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.communicate()
        raise
    if process.returncode:
        raise RuntimeError("Clip-first processing could not read the source audio.") from None
    return audio


def _chapter_ranges(duration, overlap):
    for index in range(ceil(duration / _CHAPTER_SECONDS)):
        core_start = index * _CHAPTER_SECONDS
        core_end = min(duration, core_start + _CHAPTER_SECONDS)
        yield max(0, core_start - overlap), min(duration, core_end + overlap), core_start, core_end


def _gemini_rate_limit_delay(response, delay, wait_budget):
    """Use Google's retry hint unless the project cannot recover in a short wait."""
    try:
        details = response.json()["error"]["details"]
    except (KeyError, TypeError, ValueError):
        details = []
    if not isinstance(details, list):
        details = []

    suggested_delays = []
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            suggested_delays.append(float(retry_after))
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
                if retry_at.tzinfo is not None:
                    suggested_delays.append((retry_at - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass

    for detail in details:
        if not isinstance(detail, dict):
            continue
        kind = str(detail.get("@type", "")).rsplit("/", 1)[-1]
        if kind == "google.rpc.QuotaFailure":
            violations = detail.get("violations")
            for violation in violations if isinstance(violations, list) else []:
                if not isinstance(violation, dict):
                    continue
                quota = f"{violation.get('quotaId', '')} {violation.get('quotaMetric', '')}".lower()
                if str(violation.get("quotaValue")) == "0":
                    raise RuntimeError("Gemini's quota for this model is zero. Check the project's model quota in Google AI Studio.")
                if any(period in quota for period in ("perday", "daily", "permonth", "monthly")):
                    raise RuntimeError("Gemini's project quota is exhausted. Check Google AI Studio and retry after the quota resets.")
        elif kind == "google.rpc.RetryInfo":
            retry_delay = str(detail.get("retryDelay", ""))
            if retry_delay.endswith("s"):
                try:
                    suggested_delays.append(float(retry_delay[:-1]))
                except ValueError:
                    pass

    if delay is not None:
        backoff = 15.0 if delay == 1.0 else 30.0
        hint = max((seconds for seconds in suggested_delays if isfinite(seconds)), default=backoff)
        wait = max(delay, hint)
        if wait <= wait_budget:
            return wait
    raise RuntimeError(
        "Gemini is rate limiting audio analysis (HTTP 429). Check your project's limits in Google AI Studio and retry later."
    )


async def _post_audio_selection(client, url, payload, *, model=None):
    rate_limit_wait_budget = _MAX_RATE_LIMIT_WAIT_SECONDS
    for delay in _RETRY_DELAYS:
        try:
            requested_at = datetime.now(timezone.utc)
            response = await client.post(url, json=payload)
            response.raise_for_status()
            if model:
                await asyncio.to_thread(record_gemini_request, model, requested_at)
            return response
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status == 429:
                delay = _gemini_rate_limit_delay(error.response, delay, rate_limit_wait_budget)
                rate_limit_wait_budget -= delay
            elif status not in _RETRYABLE_STATUS:
                raise RuntimeError(f"Gemini audio selection was rejected (HTTP {status}).") from None
            if delay is None:
                raise RuntimeError(
                    f"Gemini audio selection still returned HTTP {status} after automatic retries. Retry the job."
                ) from None
            logger.warning("Gemini audio selection returned HTTP %s. Retrying in %s seconds.", status, delay)
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as error:
            if delay is None:
                raise RuntimeError(
                    "Gemini audio selection could not complete the connection after automatic retries. Retry the job."
                ) from None
            logger.warning("Gemini audio selection hit %s. Retrying in %s seconds.", type(error).__name__, delay)
        except httpx.RequestError:
            raise RuntimeError("Gemini audio selection could not reach the API. Retry the job.") from None
        await asyncio.sleep(delay)


async def _request_candidates(client, audio, chapter, target, minimum, maximum, categories):
    start, _, core_start, core_end = chapter
    prompt = (
        f"Listen to this audio and propose up to {target} separate, interesting short clips. "
        f"Each clip must be {minimum:.2f} to {maximum:.2f} seconds long, with a complete setup and ending. "
        "Find natural pauses immediately before and after complete thoughts. Keep questions with their answers "
        "and setups with their payoff. Reject weak moments, partial sentences, and claims that need omitted context. "
        f"The midpoint of each clip must fall between {core_start - start:.2f} and {core_end - start:.2f} seconds. "
        "Give start_time and end_time in seconds measured from the start of the attached audio. "
        "Use interest, hook and payoff scores from 0 to 10. Adapt to the spoken language. "
        f"Prefer these categories when available: {', '.join(categories) or 'any'}. "
        "Give a short title and reasoning. Do not output a transcript."
    )
    model = settings.LLM_MODEL.strip().removeprefix("models/")
    try:
        response = await _post_audio_selection(
            client,
            f"{_MODEL_ENDPOINT}{model}:generateContent",
            {
                "contents": [{"parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": "audio/mpeg", "data": base64.b64encode(audio).decode("ascii")}},
                ]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "maxOutputTokens": 8192,
                    "responseMimeType": "application/json",
                    "responseSchema": _SCHEMA,
                },
            },
            model=model,
        )
        candidate = response.json()["candidates"][0]
        if candidate.get("finishReason") not in (None, "STOP"):
            raise ValueError("Incomplete selection response")
        result = json.loads("".join(
            part.get("text", "") for part in candidate["content"]["parts"] if not part.get("thought")
        ))
        if isinstance(result, list):
            return result
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    raise RuntimeError("Gemini did not return a complete list of audio highlights.")


def _validated_candidates(rows, chapter, minimum, maximum, pre_roll, post_roll):
    offset, limit, core_start, core_end = chapter
    for row in rows:
        if not isinstance(row, dict) or row.get("context_complete") is not True:
            continue
        try:
            start = float(row["start_time"]) + offset
            end = float(row["end_time"]) + offset
            ratings = [float(row[key]) for key in ("interest", "hook", "payoff")]
        except (KeyError, ValueError, TypeError):
            continue
        if (
            not all(isfinite(value) for value in (start, end, *ratings))
            or start < offset or end > limit or end <= start
            or not minimum - 0.001 <= end - start <= maximum + 0.001
            or not core_start <= (start + end) / 2 < core_end
            or not all(0 <= score <= 10 for score in ratings)
        ):
            continue
        pad_budget = max(0.0, maximum - (end - start))
        lead = min(pre_roll, start - offset, pad_budget)
        tail = min(post_roll, limit - end, pad_budget - lead)
        interest, hook, payoff = ratings
        reasoning = str(row.get("reasoning") or "Selected from the source audio.")[:600]
        category = row.get("category")
        yield {
            "start_time": round(start - lead, 3),
            "end_time": round(end + tail, 3),
            "title": str(row.get("title") or "Featured Moment")[:120],
            "category": category if isinstance(category, str) and category in _CATEGORIES else "informative",
            "reasoning": reasoning,
            "description": reasoning,
            "engagement_score": 10 * (0.4 * interest + 0.35 * hook + 0.25 * payoff),
            "editorial_ratings": {
                "audience_interest": interest,
                "phases": {"first_3_seconds": hook, "ending": payoff},
            },
        }


def _choose_nonoverlapping(candidates, count, categories):
    """Select the highest-ranked compatible set of up to the requested size."""
    ordered = sorted(candidates, key=lambda item: item["end_time"])
    ends = [item["end_time"] for item in ordered]
    predecessors = [bisect_right(ends, item["start_time"], hi=index) for index, item in enumerate(ordered)]
    category_bonus = 100 * (count + 1)
    weights = [
        item["engagement_score"] + (category_bonus if item["category"] in categories else 0)
        for item in ordered
    ]
    previous = [(0.0, ())] * (len(ordered) + 1)
    chosen = ()
    for _ in range(count):
        current = [None]
        for index, predecessor in enumerate(predecessors):
            skip = current[-1]
            earlier = previous[predecessor]
            take = None if earlier is None else (earlier[0] + weights[index], (*earlier[1], index))
            current.append(take if take is not None and (skip is None or take[0] > skip[0]) else skip)
        if current[-1] is None:
            break
        chosen = current[-1][1]
        previous = current
    return sorted(
        (ordered[index] for index in chosen),
        key=lambda item: (item["category"] in categories, item["engagement_score"]),
        reverse=True,
    )


def _overlaps(candidate, ranges):
    return any(candidate["start_time"] < end and start < candidate["end_time"] for start, end in ranges)


async def select_from_audio(
    source_path, duration, count, minimum, maximum, categories, pre_roll, post_roll, progress, *, occupied=()
):
    if settings.LLM_PROVIDER.lower() != "gemini" or not settings.GOOGLE_API_KEY.strip():
        raise RuntimeError("Clip-first processing requires the configured Gemini API.")
    if not isfinite(duration) or duration <= 0:
        raise RuntimeError("Clip-first processing requires a video with a known duration.")
    maximum = min(maximum, duration)
    minimum = min(minimum, maximum)
    category_values = [
        value for category in (categories or ())
        if (value := getattr(category, "value", category)) in _CATEGORIES
    ]
    chapters = list(_chapter_ranges(duration, maximum + 5))
    progress(0, len(chapters))
    pending = iter(chapters)
    finished = 0
    proposals = []
    async with httpx.AsyncClient(
        headers={"x-goog-api-key": settings.GOOGLE_API_KEY.strip()},
        timeout=httpx.Timeout(settings.CLIP_AI_REQUEST_TIMEOUT_SECONDS, connect=10.0),
    ) as client:
        async def listen():
            nonlocal finished
            for chapter in pending:
                start, end, _, _ = chapter
                audio = await _ffmpeg_audio(source_path, start, end - start, "-b:a", "48k", "-f", "mp3", "pipe:1")
                if not audio:
                    raise RuntimeError("The source did not provide audio for a selection window.")
                rows = await _request_candidates(client, audio, chapter, min(2 * count, 16), minimum, maximum, category_values)
                proposals.extend(_validated_candidates(rows, chapter, minimum, maximum, pre_roll, post_roll))
                finished += 1
                progress(finished, len(chapters))
        tasks = [asyncio.create_task(listen()) for _ in range(min(2, len(chapters)))]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    proposals = [item for item in proposals if not _overlaps(item, occupied)]
    chosen = _choose_nonoverlapping(proposals, count, category_values)
    if not chosen:
        raise RuntimeError("Gemini found no additional complete highlights that fit the clip settings.")
    selected = {id(item) for item in chosen}
    return chosen, [item for item in proposals if id(item) not in selected]


def _source_timestamps(segment, offset):
    def shift(row):
        return {**row, "start": round(offset + row["start"], 3), "end": round(offset + row["end"], 3)}
    return {**shift(segment), "words": [shift(word) for word in segment.get("words", [])]}


async def _cut_audio(source_path, start, end, path):
    await _ffmpeg_audio(source_path, start, end - start, "-c:a", "pcm_s16le", "-y", str(path))


async def _transcribe_cut(path, source_start, target_language):
    transcript = await transcribe_audio_progressive(str(path), target_language=target_language)
    transcript["segments"] = [
        _source_timestamps(segment, source_start) for segment in transcript.get("segments", [])
    ]
    return transcript


async def _gather_cuts(coroutines):
    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
    for item in results:
        if isinstance(item, BaseException):
            raise item
    return results


async def transcribe_clip_range(source_path, start, end, target_language):
    """Generate captions for an edited clip range without scanning the original video."""
    with TemporaryDirectory(prefix="clipforge-caption-edit-") as directory:
        path = Path(directory) / "clip.wav"
        await _cut_audio(source_path, start, end, path)
        return await _transcribe_cut(path, start, target_language)


def _repair_bounds(candidate, transcript, window, minimum, maximum, pre_roll, post_roll):
    from app.services.analysis.interest_detector import _merge_to_sentences

    left, right = window
    segments = transcript.get("segments") or []
    words = [word for segment in segments for word in segment.get("words", [])]
    sentences = _merge_to_sentences(segments)
    if not words or not sentences:
        return None
    repaired = validate_and_repair_candidates(
        [candidate], sentences, minimum, maximum, media_duration=right, pre_roll=pre_roll, post_roll=post_roll,
    )
    if not repaired:
        return None
    start, end = repaired[0]["start_time"], repaired[0]["end_time"]
    original_start, original_end = candidate["start_time"], candidate["end_time"]
    # Keep the requested lead and tail when the extra span contains no speech.
    if left <= original_start < start and not any(w["start"] < start - 0.015 and w["end"] > original_start for w in words):
        start = original_start
    if end < original_end <= right and not any(w["start"] < original_end and w["end"] > end + 0.015 for w in words):
        end = original_end
    if (
        start < left or end > right or not minimum - 0.01 <= end - start <= maximum + 0.001
        or any(word["start"] + 0.015 < boundary < word["end"] - 0.015 for word in words for boundary in (start, end))
        or (words[0]["start"] <= left + 0.035 and start <= words[0]["start"] + 0.015)
        or (words[-1]["end"] >= right - 0.035 and end >= words[-1]["end"] - 0.015)
    ):
        return None

    retained = []
    for segment in segments:
        kept = [word for word in segment.get("words", [])
                if word["start"] >= start - 0.015 and word["end"] <= end + 0.015]
        if kept:
            retained.append({
                **segment, "start": max(start, kept[0]["start"]), "end": min(end, kept[-1]["end"]),
                "text": " ".join(word["word"] for word in kept), "words": kept,
            })
        elif not segment.get("words") and start <= segment["start"] < segment["end"] <= end:
            retained.append(segment)
    if not retained:
        return None
    candidate.update(start_time=start, end_time=end)
    return retained


def _boundary_window(candidate, ranges, duration):
    start, end = candidate["start_time"], candidate["end_time"]
    if duration is None:
        return start, end
    left = max((b for _, b in ranges if b <= start), default=0)
    right = min((a for a, _ in ranges if a >= end), default=duration)
    return (
        max(0.0, start - _BOUNDARY_CONTEXT_SECONDS, (left + start) / 2 if left else 0),
        min(duration, end + _BOUNDARY_CONTEXT_SECONDS, (right + end) / 2 if right < duration else duration),
    )


async def transcribe_selected(
    source_path, candidates, target_language, progress, *, reserves=(), categories=(), occupied=(),
    duration=None, minimum=15, maximum=60, pre_roll=0.2, post_roll=0.35,
):
    """Check the chosen cuts and use compatible backups for rejected boundaries."""
    requested = len(candidates)
    backup_budget = requested
    attempted_seconds = 0.0
    approved = []
    pending = list(candidates)
    remaining = list(reserves)
    attempted_ranges = set()
    cut_index = 0
    category_values = {getattr(category, "value", category) for category in (categories or ())}
    slots = asyncio.Semaphore(2)

    async def prepare(window, path):
        async with slots:
            await _cut_audio(source_path, *window, path)

    async def transcribe(candidate, path, window):
        nonlocal attempted_seconds
        start, end = candidate["start_time"], candidate["end_time"]
        async with slots:
            transcript = await _transcribe_cut(path, window[0], target_language)
            attempted_seconds += window[1] - window[0]
            if duration is not None:
                segments = _repair_bounds(
                    candidate, transcript, window, min(minimum, duration), maximum, pre_roll, post_roll
                )
                if segments is None:
                    return None
                transcript["segments"] = segments
                start, end = candidate["start_time"], candidate["end_time"]
            else:
                segments = transcript.get("segments") or []
            words = [word for segment in segments for word in segment.get("words", [])]
            text = " ".join(segment["text"] for segment in segments).strip()
            if (
                not text or not words
                or (duration is None and (words[0]["start"] <= start + 0.035 or words[-1]["end"] >= end - 0.035))
                or (transcript.get("language") == "en" and _needs_followup(segments[-1]["text"]))
            ):
                return None
            candidate["transcript_excerpt"] = text
            candidate["subtitle_language"] = transcript.get("language") or target_language
            candidate["pre_quality_checks"] = {"complete_sentences": True, "context_preservation": True}
            apply_retention_rubric(candidate, scene_cuts=())
            approved.append(candidate)
            progress(len(approved), requested)
            return transcript

    transcripts = []
    with TemporaryDirectory(prefix="clipforge-selected-") as directory:
        while pending:
            paths = [Path(directory) / f"clip-{cut_index + index}.wav" for index in range(len(pending))]
            cut_index += len(pending)
            attempted_ranges.update((item["start_time"], item["end_time"]) for item in pending)
            blocked = [*occupied, *((item["start_time"], item["end_time"]) for item in [*approved, *pending])]
            windows = [_boundary_window(item, blocked, duration) for item in pending]
            await _gather_cuts(prepare(window, path) for window, path in zip(windows, paths))
            batch = await _gather_cuts(
                transcribe(item, path, window) for item, path, window in zip(pending, paths, windows)
            )
            transcripts.extend(item for item in batch if item is not None)

            missing = min(requested - len(approved), backup_budget)
            if not missing:
                break
            remaining = [
                item for item in remaining
                if (item["start_time"], item["end_time"]) not in attempted_ranges
                and not _overlaps(item, [*occupied, *((good["start_time"], good["end_time"]) for good in approved)])
            ]
            pending = _choose_nonoverlapping(remaining, missing, category_values)
            backup_budget -= len(pending)

    if not approved:
        raise RuntimeError("No selected clips passed the speech boundary check. Try shorter clips or a different video.")
    approved_ids = {id(item) for item in approved}
    candidates[:] = [item for item in [*candidates, *reserves] if id(item) in approved_ids]
    segments = sorted((segment for item in transcripts for segment in item["segments"]), key=lambda row: row["start"])
    languages = list(dict.fromkeys(
        lang for item in transcripts
        for lang in [item.get("detected_language"), *(item.get("detected_languages") or [])] if lang
    ))
    return {
        "segments": segments,
        "full_text": " ".join(segment["text"] for segment in segments),
        "language": transcripts[0].get("language") or target_language,
        "detected_language": languages[0] if languages else target_language,
        "detected_languages": languages,
        "complete_for_analysis": False,
        "transcription_provider": "clip_first",
        "transcribed_audio_seconds": round(attempted_seconds, 3),
        "requested_language": target_language,
        "clip_caption_ranges": [
            {"start": item["start_time"], "end": item["end_time"], "language": item["subtitle_language"]}
            for item in candidates
        ],
    }
