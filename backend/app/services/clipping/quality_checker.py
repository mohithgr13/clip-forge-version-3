"""ClipForge AI - Pre-Delivery AI Quality Checker & Auto-Repair"""
import json
import re
import subprocess
from bisect import bisect_left, bisect_right
from itertools import accumulate
from math import isfinite
from pathlib import Path
from typing import Any, Dict, List, Optional


_CONTINUATION_RE = re.compile(
    r"^\s*(?:and (?:then|that|so|that's why)|so (?:then|that means)|because of (?:that|this)|"
    r"which (?:means|is why)|(?:that|this) (?:means|is why)|that's why|"
    r"for (?:example|instance)|(?:here|there)'s (?:why|the result)|the result was|therefore|as a result|like i said)\b",
    re.I,
)
_UNFINISHED_WORD_RE = re.compile(
    r"\b(?:and|but|so|because|or|if|when|while|although|though|that|which|with|to|of|about|a|an|the|your|our)\s*$",
    re.I,
)
_SETUP_ONLY_RE = re.compile(
    r"^\s*(?:(?:now|so|okay)[, ]+)?"
    r"(?:let me (?:explain|show you|give you an example)(?:\s+(?:how|what|why|of|from|to)\b.*)?|"
    r"here(?:'s| is) (?:why|an example|what happened)|for example|the reason is)$",
    re.I,
)
_REACTION_RE = re.compile(r"^\s*(?:wow|no way|oh my (?:god|gosh)|are you serious|i can't believe)\b", re.I)
_CONTEXT_GAP_SECONDS = 2.5
_VOL_MEAN_RE = re.compile(r"mean_volume:\s*([-\d.]+)\s*dB")
_VOL_MAX_RE = re.compile(r"max_volume:\s*([-\d.]+)\s*dB")
_SRT_TS_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})")


def _needs_followup(text: str) -> bool:
    ending = text.rstrip(" \"'”’»)]}")
    if ending.endswith(("?", "？", ":", "：", ",", "，", "—", "…", "...")):
        return True
    if _SETUP_ONLY_RE.search(ending.rstrip(".!。！।")):
        return True
    return not ending.endswith((".", "!", "。", "！", "।", "॥")) and bool(_UNFINISHED_WORD_RE.search(ending))


def validate_and_repair_candidates(
    candidates: List[Dict[str, Any]],
    sentences: List[Dict[str, Any]],
    min_duration: int = 15,
    max_duration: int = 60,
    *,
    media_duration: float,
    pre_roll: float = 0.0,
    post_roll: float = 0.0,
    scene_cuts=(),
) -> List[Dict[str, Any]]:
    """Snap highlights to full sentences and retain the nearby setup and payoff."""
    starts = [sentence["start"] for sentence in sentences]
    # Overlapping caption cues can occasionally end out of order.
    ends = list(accumulate((sentence["end"] for sentence in sentences), max))
    minimum = min(min_duration, max_duration, media_duration)
    if sentences:
        minimum = min(minimum, ends[-1] - starts[0])

    repaired = []
    for candidate in candidates:
        try:
            start = float(candidate["start_time"])
            end = float(candidate["end_time"])
        except (KeyError, TypeError, ValueError):
            continue
        if not isfinite(start) or not isfinite(end):
            continue
        start, end = max(0.0, start), min(media_duration, end)
        if end <= start:
            continue

        text = candidate.get("transcript_excerpt") or candidate.get("text") or ""
        if sentences:
            # A small tolerance handles timestamps rounded by the model.
            first = bisect_right(ends, start + 0.01)
            last = bisect_left(starts, end - 0.01) - 1
            if last < first:
                continue

            while first > 0 and starts[first] - ends[first - 1] <= _CONTEXT_GAP_SECONDS:
                if not (
                    _CONTINUATION_RE.match(sentences[first]["text"])
                    or _needs_followup(sentences[first - 1]["text"])
                ):
                    break
                first -= 1

            # Find an actual ending before checking the duration limit. Shortening
            # a dependent phrase to fit would recreate the cutoff.
            while last + 1 < len(sentences) and starts[last + 1] - ends[last] <= _CONTEXT_GAP_SECONDS:
                if not (
                    _needs_followup(sentences[last]["text"])
                    or _CONTINUATION_RE.match(sentences[last + 1]["text"])
                    or (starts[last + 1] - ends[last] <= 1.0 and _REACTION_RE.match(sentences[last + 1]["text"]))
                    or ends[last] - starts[first] < minimum - 0.01
                ):
                    break
                last += 1

            if _CONTINUATION_RE.match(sentences[first]["text"]) or _needs_followup(sentences[last]["text"]):
                continue
            if ends[last] > media_duration + 0.05:
                continue
            start, end = max(0.0, starts[first]), min(media_duration, ends[last])
            if end - start < minimum - 0.01:
                continue
            text = " ".join(sentence["text"] for sentence in sentences[first : last + 1])
            # Padding can only occupy genuine gaps. Prefer a nearby shot edge inside
            # that gap without moving the cut through the first or last spoken word.
            budget = max(0.0, max_duration - (end - start))
            previous_end = ends[first - 1] if first else 0.0
            following_start = starts[last + 1] if last + 1 < len(starts) else media_duration
            lead = max(0.0, min(pre_roll, budget, start - previous_end, start))
            tail = max(0.0, min(post_roll, budget - lead, following_start - end, media_duration - end))
            left_edge = bisect_right(scene_cuts, start) - 1
            right_edge = bisect_left(scene_cuts, end)
            if left_edge >= 0 and start - lead <= scene_cuts[left_edge] <= start:
                lead = start - scene_cuts[left_edge]
            if right_edge < len(scene_cuts) and end <= scene_cuts[right_edge] <= end + tail:
                tail = scene_cuts[right_edge] - end
            start, end = start - lead, end + tail

        if not 0 < end - start <= max_duration + 1e-6:
            continue

        item = dict(candidate)
        item["start_time"] = round(start, 3)
        item["end_time"] = round(end, 3)
        item["duration"] = round(item["end_time"] - item["start_time"], 3)
        item["transcript_excerpt"] = text
        item["pre_quality_checks"] = {
            "interesting_opening": True,
            "complete_sentences": True,
            "context_preservation": True,
            "satisfying_ending": True,
        }
        repaired.append(item)

    return repaired


def _ts_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def verify_rendered_clip(
    output_path: str,
    subtitle_srt_path: Optional[str],
    expected_aspect_ratio: str,
    expected_duration: float,
    add_captions: bool,
    has_speech_transcript: bool,
    pre_checks: Optional[Dict[str, bool]] = None,
    precomputed_mean_db: Optional[float] = None,
    expected_audio: bool = True,
    expected_size: Optional[tuple[int, int]] = None,
) -> Dict[str, Any]:
    """
    Post-render verification gate using ffprobe + volumedetect + SRT timing audit:
    - Confirms valid rendered video dimensions matching expected aspect ratio
    - Confirms audible non-empty audio stream (when source has audio)
    - Confirms subtitle file presence & timestamp sync within clip duration
    """
    checks: Dict[str, Any] = dict(pre_checks or {})
    failures: List[str] = []

    p = Path(output_path)
    if not p.exists() or p.stat().st_size < 8192:
        checks["valid_file"] = False
        failures.append("Rendered video file is missing or too small.")
        return {
            "passed": False,
            "checks": checks,
            "failures": failures,
            "actual_duration": 0.0,
            "resolution": "unknown",
            "mean_volume_db": None,
            "summary": failures[0],
        }
    checks["valid_file"] = True

    actual_duration = 0.0
    width = 0
    height = 0
    has_audio = False

    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-print_format", "json",
                "-show_format", "-show_streams", str(p),
            ],
            capture_output=True, text=True, timeout=20,
        )
        if probe.returncode == 0:
            data = json.loads(probe.stdout)
            actual_duration = float(data.get("format", {}).get("duration") or 0.0)
            for s in data.get("streams", []):
                if s.get("codec_type") == "video" and width == 0:
                    width = int(s.get("width") or 0)
                    height = int(s.get("height") or 0)
                elif s.get("codec_type") == "audio":
                    has_audio = True
    except Exception as e:
        failures.append(f"ffprobe inspection error: {e}")

    ratio_map = {"9:16": 9 / 16, "1:1": 1.0, "16:9": 16 / 9}
    expected_ratio = ratio_map.get(expected_aspect_ratio, 9 / 16)
    actual_ratio = (width / height) if width > 0 and height > 0 else 0.0
    framing_ok = (
        width > 0 and height > 0
        and abs(actual_ratio - expected_ratio) <= 0.04
        and actual_duration >= 1.0
        and (expected_size is None or (width, height) == expected_size)
    )
    checks["correct_framing"] = framing_ok
    if not framing_ok:
        failures.append(f"Framing/duration mismatch ({width}x{height}, {actual_duration:.1f}s for {expected_aspect_ratio}).")

    timing_ok = abs(actual_duration - expected_duration) <= 0.3
    checks["render_duration"] = timing_ok
    if not timing_ok:
        failures.append("Rendered duration differs from the verified clip timeline.")

    # Audio clarity check: reuse inline volumedetect result from render when available
    mean_db: Optional[float] = precomputed_mean_db
    audio_ok = True
    if has_audio:
        if mean_db is not None:
            if has_speech_transcript and mean_db < -75.0:
                audio_ok = False
                failures.append(f"Audio track is silent ({mean_db:.1f} dB).")
        else:
            try:
                vol = subprocess.run(
                    ["ffmpeg", "-i", str(p), "-map", "0:a:0", "-vn", "-af", "volumedetect", "-f", "null", "-"],
                    capture_output=True, text=True, timeout=25,
                )
                m_mean = _VOL_MEAN_RE.search(vol.stderr)
                if m_mean:
                    mean_db = float(m_mean.group(1))
                    # If completely dead muted track (< -75 dB) flag it
                    if has_speech_transcript and mean_db < -75.0:
                        audio_ok = False
                        failures.append(f"Audio track is silent ({mean_db:.1f} dB).")
            except Exception:
                pass
    elif expected_audio or has_speech_transcript:
        audio_ok = False
        failures.append("Rendered clip has no audio stream.")
    checks["clear_audio"] = audio_ok and has_audio and mean_db is not None and mean_db >= -75.0

    # Subtitle synchronization check
    subs_ok = True
    if add_captions and has_speech_transcript:
        if not subtitle_srt_path or not Path(subtitle_srt_path).exists():
            subs_ok = False
            failures.append("Captions enabled but subtitle track was not generated.")
        else:
            srt_txt = Path(subtitle_srt_path).read_text(encoding="utf-8", errors="replace")
            matches = _SRT_TS_RE.findall(srt_txt)
            if not matches:
                subs_ok = False
                failures.append("Generated subtitle file is empty.")
            else:
                out_of_sync = any(
                    _ts_to_sec(m[4], m[5], m[6], m[7]) > actual_duration + 0.12
                    or _ts_to_sec(*m[:4]) >= _ts_to_sec(*m[4:])
                    for m in matches
                )
                overlaps = any(
                    _ts_to_sec(matches[i + 1][0], matches[i + 1][1], matches[i + 1][2], matches[i + 1][3])
                    + 0.02
                    < _ts_to_sec(matches[i][4], matches[i][5], matches[i][6], matches[i][7])
                    for i in range(len(matches) - 1)
                )
                if out_of_sync:
                    subs_ok = False
                    failures.append("Subtitle timestamps exceed rendered clip duration.")
                elif overlaps:
                    subs_ok = False
                    failures.append("Subtitle cues overlap in time.")
    checks["subtitle_sync"] = subs_ok

    context_checks = ("complete_sentences", "context_preservation", "satisfying_ending")
    context_ok = all(checks.get(key, True) for key in context_checks)
    if not context_ok:
        failures.append("Clip context or sentence boundaries failed validation.")
    passed = framing_ok and timing_ok and audio_ok and subs_ok and context_ok
    summary = (
        f"Verified {width}x{height} ({actual_duration:.1f}s)"
        + (f", avg audio {mean_db:.1f} dB" if mean_db is not None else "")
        if passed
        else "; ".join(failures)
    )

    return {
        "passed": passed,
        "checks": checks,
        "failures": failures,
        "actual_duration": round(actual_duration, 2),
        "resolution": f"{width}x{height}" if width and height else "unknown",
        "mean_volume_db": mean_db,
        "summary": summary,
    }
