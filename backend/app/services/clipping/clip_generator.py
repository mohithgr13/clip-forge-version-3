"""ClipForge AI - Smart Video Editing & Rendering Service

Features:
- Smart speaker-focused cropping (OpenCV face-center tracking per clip)
- Aspect ratios: 9:16 vertical, 1:1 square, 16:9 horizontal
- Resolution tiers: 720p (Free) & 1080p (Pro/Business) + optional watermark
- True dynamic motion zoom (frame-evaluated scale+crop)
- Word-by-word ASS karaoke highlighting & 4 caption templates
- Synchronized silence tightening (silencedetect + video/audio/caption timestamp remap)
- EBU R128 loudness normalization (loudnorm)
- Automated post-render quality check & bounded retry/repair loop
"""
import asyncio
import inspect
import logging
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import WeakKeyDictionary
from typing import Any, Callable, Dict, List, Optional, Tuple
from app.core.config import settings
from app.services.clipping.face_tracker import analyze_clip_framing, detect_speaker_center
from app.services.clipping.quality_checker import verify_rendered_clip
from app.services.rendering.ffmpeg_optimizer import (
    build_decode_prefix,
    build_encode_args,
    check_keyframe_copy_eligible,
    detect_hardware_profile,
)


logger = logging.getLogger(__name__)

_SILENCE_START_RE = re.compile(r"silence_start:\s*([\d.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([\d.]+)")
_VOL_MEAN_OUT_RE = re.compile(r"mean_volume:\s*([-\d.]+)\s*dB")


_render_slots = WeakKeyDictionary()


def _render_budget(workers: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    if loop not in _render_slots:
        _render_slots[loop] = asyncio.Semaphore(workers)
    return _render_slots[loop]


def _escape_ffmpeg_filter_path(path_str: str) -> str:
    """Escape a filesystem path for FFmpeg subtitles/ass filter on Windows & POSIX."""
    resolved = str(Path(path_str).resolve()).replace("\\", "/")
    resolved = resolved.replace(":", "\\:").replace("'", "\\'")
    return resolved


def _ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int((seconds % 1) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _srt_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _probe_source_meta(source_path: str) -> Dict[str, Any]:
    """Single-call ffprobe metadata lookup (dimensions, fps, codec, audio stream)."""
    meta = {
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "codec": "h264",
        "has_audio": True,
    }
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate",
                "-of", "json", source_path,
            ],
            capture_output=True, text=True, timeout=15,
        )
        if res.returncode == 0:
            streams = json.loads(res.stdout).get("streams", [])
            has_audio = False
            found_v = False
            for s in streams:
                ctype = s.get("codec_type")
                if ctype == "video" and not found_v:
                    found_v = True
                    meta["width"] = int(s.get("width") or 1280)
                    meta["height"] = int(s.get("height") or 720)
                    meta["codec"] = str(s.get("codec_name") or "h264")
                    rate_str = s.get("avg_frame_rate") or s.get("r_frame_rate") or "30/1"
                    if "/" in str(rate_str):
                        num, den = rate_str.split("/", 1)
                        if float(den) > 0:
                            fps_v = float(num) / float(den)
                            if 5.0 <= fps_v <= 120.0:
                                meta["fps"] = round(fps_v, 3)
                elif ctype == "audio":
                    has_audio = True
            meta["has_audio"] = has_audio
    except Exception:
        pass
    return meta


def _probe_video_dimensions(source_path: str) -> Tuple[int, int]:
    m = _probe_source_meta(source_path)
    return int(m["width"]), int(m["height"])


def _target_dimensions(aspect_ratio: str, max_resolution: str) -> Tuple[int, int]:
    is_hd_1080 = (max_resolution or "720p").lower() in ("1080p", "4k")
    if aspect_ratio == "9:16":
        return (1080, 1920) if is_hd_1080 else (720, 1280)
    if aspect_ratio == "1:1":
        return (1080, 1080) if is_hd_1080 else (720, 720)
    return (1920, 1080) if is_hd_1080 else (1280, 720)


_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_NON_LATIN_RE = re.compile(r"[^\u0000-\u024F\s\d.,!?'\"():;\-–—/+%&@#$*]")


def _clean_caption_str(txt: str) -> str:
    txt = _ZERO_WIDTH_RE.sub("", txt or "").replace("\ufffd", "").replace(">>", "").strip()
    txt = re.sub(r"\s+([.,!?;:])", r"\1", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _css_color_to_ass(color_str: Optional[str], fallback_ass: str) -> str:
    """Convert #RRGGBB, #RRGGBBAA, or rgba(r,g,b,a) into ASS &HAABBGGRR."""
    if not color_str:
        return fallback_ass
    s = color_str.strip().lower()
    if s in ("auto", "default"):
        return fallback_ass
    if s in ("none", "transparent"):
        return "&HFF000000"
    if s.startswith("#"):
        hex_v = s[1:]
        if len(hex_v) == 3:
            hex_v = "".join(c * 2 for c in hex_v)
        if len(hex_v) == 6:
            rr, gg, bb = hex_v[0:2], hex_v[2:4], hex_v[4:6]
            return f"&H00{bb.upper()}{gg.upper()}{rr.upper()}"
        if len(hex_v) == 8:
            rr, gg, bb, aa = hex_v[0:2], hex_v[2:4], hex_v[4:6], hex_v[6:8]
            ass_a = f"{255 - int(aa, 16):02X}"
            return f"&H{ass_a}{bb.upper()}{gg.upper()}{rr.upper()}"
    m = re.match(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([\d.]+))?\s*\)", s)
    if m:
        r = max(0, min(255, int(m.group(1))))
        g = max(0, min(255, int(m.group(2))))
        b = max(0, min(255, int(m.group(3))))
        alpha = float(m.group(4)) if m.group(4) is not None else 1.0
        alpha = max(0.0, min(1.0, alpha))
        ass_a = max(0, min(255, int(round((1.0 - alpha) * 255))))
        return f"&H{ass_a:02X}{b:02X}{g:02X}{r:02X}"
    return fallback_ass


def _split_text_to_word_timed_chunks(
    text: str,
    start_rel: float,
    end_rel: float,
    group_size: int = 4,
    max_chars: int = 28,
) -> List[Dict[str, Any]]:
    """Synthesize clean word-timed chunks when only segment-level timestamps exist."""
    cleaned = _clean_caption_str(text)
    tokens = cleaned.split()
    if not tokens:
        return []
    dur = max(0.35, end_rel - start_rel)
    total_chars = max(1, sum(len(t) for t in tokens))

    word_events: List[Dict[str, Any]] = []
    cursor = start_rel
    for idx, tok in enumerate(tokens):
        w_end = (
            (start_rel + dur)
            if idx == len(tokens) - 1
            else min(start_rel + dur, cursor + max(0.06, dur * (max(1, len(tok)) / total_chars)))
        )
        word_events.append({
            "word": tok,
            "start": round(cursor, 3),
            "end": round(max(cursor + 0.05, w_end), 3),
            "speaker": "Speaker 1",
        })
        cursor = w_end

    return _group_words_into_cues(word_events, clip_dur=max(end_rel, start_rel + dur), group_size=group_size, max_chars=max_chars)


def _group_words_into_cues(
    words: List[Dict[str, Any]],
    clip_dur: float,
    group_size: int = 4,
    max_chars: int = 28,
) -> List[Dict[str, Any]]:
    """
    Group word-level tokens into readable, strictly non-overlapping subtitle cues:
    - Splits on spoken pauses (>= 0.45s), sentence boundaries (.!?), speaker turns, and mobile width caps
    - Locks karaoke durations strictly to actual word onset intervals
    - Extends brief trailing cues into following silence gaps without ever overlapping the next cue
    """
    if not words:
        return []

    raw_groups: List[List[Dict[str, Any]]] = []
    buf: List[Dict[str, Any]] = []
    buf_chars = 0

    for w in words:
        tok = _clean_caption_str(w.get("word", ""))
        if not tok:
            continue
        w_item = {
            "word": tok,
            "start": float(w["start"]),
            "end": max(float(w["start"]) + 0.04, float(w["end"])),
            "speaker": w.get("speaker") or "Speaker 1",
        }
        if buf:
            prev = buf[-1]
            # Deduplicate accidental segment-seam word stutters
            prev_clean = prev["word"].strip(".,!?;:\"'").lower()
            tok_clean = tok.strip(".,!?;:\"'").lower()
            if prev_clean and tok_clean == prev_clean and (w_item["start"] - prev["end"]) < 0.10:
                prev["end"] = max(prev["end"], w_item["end"])
                if tok.endswith((".", "!", "?", ",")) and not prev["word"].endswith((".", "!", "?", ",")):
                    prev["word"] = tok
                continue

            gap = w_item["start"] - prev["end"]
            speaker_changed = w_item["speaker"] != prev["speaker"]
            sentence_ended = prev["word"].endswith((".", "!", "?"))
            clause_break = len(buf) >= 2 and prev["word"].endswith((",", ";", ":", "—")) and (buf_chars + len(tok) > int(max_chars * 0.72))
            too_long = len(buf) >= group_size or (buf_chars + 1 + len(tok) > max_chars)
            if gap >= 0.45 or speaker_changed or sentence_ended or clause_break or too_long:
                raw_groups.append(buf)
                buf = []
                buf_chars = 0

        buf.append(w_item)
        buf_chars += (1 if buf_chars > 0 else 0) + len(tok)

    if buf:
        raw_groups.append(buf)

    if not raw_groups:
        return []

    # Merge tiny trailing micro-groups (<0.55s) into previous group when same speaker & natural pause
    merged_groups: List[List[Dict[str, Any]]] = []
    for grp in raw_groups:
        grp_dur = max(0.05, grp[-1]["end"] - grp[0]["start"])
        if (
            merged_groups
            and (grp_dur < 0.52 or (len(grp) <= 2 and grp_dur < 0.68))
            and grp[0]["speaker"] == merged_groups[-1][-1]["speaker"]
            and (grp[0]["start"] - merged_groups[-1][-1]["end"]) < 0.35
        ):
            combined_chars = sum(len(x["word"]) + 1 for x in merged_groups[-1]) + sum(len(x["word"]) + 1 for x in grp)
            if combined_chars <= max_chars + 20:
                merged_groups[-1].extend(grp)
                continue
        merged_groups.append(grp)
    raw_groups = merged_groups

    cues: List[Dict[str, Any]] = []
    for idx, grp in enumerate(raw_groups):
        s_rel = max(0.0, grp[0]["start"])
        e_rel = min(clip_dur, max(s_rel + 0.18, grp[-1]["end"]))
        next_start = raw_groups[idx + 1][0]["start"] if idx + 1 < len(raw_groups) else clip_dur

        # Give brief cues comfortable reading hold (>= 0.85s when gap allows, without overlapping next cue)
        if e_rel - s_rel < 0.85 and next_start > e_rel + 0.04:
            e_rel = min(clip_dur, next_start - 0.02, max(e_rel, min(e_rel + 0.45, s_rel + 0.90)))

        # Strictly enforce monotonic non-overlapping cue timeline
        if cues and s_rel < cues[-1]["end"] + 0.01:
            if cues[-1]["end"] - cues[-1]["start"] > 0.35 and s_rel > cues[-1]["start"] + 0.20:
                cues[-1]["end"] = round(max(cues[-1]["start"] + 0.18, s_rel - 0.01), 3)
            else:
                s_rel = round(cues[-1]["end"] + 0.01, 3)
                e_rel = max(s_rel + 0.14, e_rel)

        if s_rel >= clip_dur - 0.04 or e_rel <= s_rel + 0.08:
            continue

        # Normalize per-word start/end and lock ASS \k durations to word onsets
        word_items: List[Dict[str, Any]] = []
        w_cursor = s_rel
        for wi, w in enumerate(grp):
            ws = min(max(w_cursor, w["start"]), max(w_cursor, e_rel - 0.04 * (len(grp) - wi)))
            we = min(e_rel, max(ws + 0.04, w["end"]))
            word_items.append({
                "word": w["word"],
                "start": round(ws, 3),
                "end": round(we, 3),
                "dur": 0.1,
            })
            w_cursor = we

        for wi in range(len(word_items)):
            next_ws = word_items[wi + 1]["start"] if wi + 1 < len(word_items) else e_rel
            word_items[wi]["dur"] = round(max(0.04, next_ws - word_items[wi]["start"]), 3)

        cues.append({
            "start": round(s_rel, 3),
            "end": round(e_rel, 3),
            "text": " ".join(x["word"] for x in word_items),
            "speaker": grp[0]["speaker"],
            "words": word_items,
        })

    # Post-pass: eliminate any remaining sub-0.45s micro-cues via clean gap extension or neighbor merge
    smoothed: List[Dict[str, Any]] = []
    for idx, c in enumerate(cues):
        dur_c = c["end"] - c["start"]
        next_s = cues[idx + 1]["start"] if idx + 1 < len(cues) else clip_dur
        if dur_c < 0.50 and next_s > c["end"] + 0.02:
            c["end"] = round(min(clip_dur, next_s - 0.015, c["start"] + 0.65), 3)
            dur_c = c["end"] - c["start"]
        if dur_c < 0.45 and smoothed and (c["start"] - smoothed[-1]["end"]) < 0.40:
            prev_c = smoothed[-1]
            if len(prev_c["text"]) + 1 + len(c["text"]) <= max_chars + 24:
                prev_c["end"] = round(max(prev_c["end"], c["end"]), 3)
                prev_c["words"].extend(c["words"])
                prev_c["text"] = " ".join(x["word"] for x in prev_c["words"])
                continue
        smoothed.append(c)
    cues = smoothed

    # Re-sync previous cue word dur if its end was trimmed or merged cleanly above
    for ci in range(len(cues)):
        c = cues[ci]
        if c["words"]:
            for wi in range(len(c["words"])):
                nxt_s = c["words"][wi + 1]["start"] if wi + 1 < len(c["words"]) else c["end"]
                c["words"][wi]["end"] = round(max(c["words"][wi]["start"] + 0.04, min(c["words"][wi]["end"], c["end"])), 3)
                c["words"][wi]["dur"] = round(max(0.04, nxt_s - c["words"][wi]["start"]), 3)

    return cues


def _build_caption_chunks(
    transcript: Optional[Dict],
    clip_start: float,
    clip_end: float,
    fallback_text: str = "",
    aspect_ratio: str = "9:16",
) -> List[Dict[str, Any]]:
    """Build synchronized, mobile-readable word-timed caption cues inside [0, clip_end - clip_start]."""
    segments = (transcript or {}).get("segments", [])
    clip_dur = max(1.0, float(clip_end) - float(clip_start))
    group_size = 4 if aspect_ratio != "16:9" else 7
    max_chars = 26 if aspect_ratio != "16:9" else 44

    timed_words: List[Dict[str, Any]] = []
    for seg in segments:
        seg_s = float(seg.get("start", 0.0))
        seg_e = float(seg.get("end", 0.0))
        if seg_e <= clip_start + 0.02 or seg_s >= clip_end - 0.02:
            continue

        seg_speaker = seg.get("speaker") or "Speaker 1"
        raw_words = seg.get("words") or []
        if raw_words:
            for w in raw_words:
                tok = _clean_caption_str(w.get("word") or "")
                if not tok:
                    continue
                ws_abs = float(w.get("start", seg_s))
                we_abs = float(w.get("end", ws_abs + 0.12))
                if we_abs <= clip_start + 0.02 or ws_abs >= clip_end - 0.02:
                    continue
                ws_rel = max(0.0, ws_abs - clip_start)
                we_rel = min(clip_dur, max(ws_rel + 0.05, we_abs - clip_start))
                timed_words.append({
                    "word": tok,
                    "start": ws_rel,
                    "end": we_rel,
                    "speaker": w.get("speaker") or seg_speaker,
                })
        else:
            s_rel = max(0.0, seg_s - clip_start)
            e_rel = min(clip_dur, seg_e - clip_start)
            seg_text = _clean_caption_str(seg.get("text") or "")
            if e_rel > s_rel + 0.05 and seg_text:
                tokens = seg_text.split()
                total_chars = max(1, sum(len(t) for t in tokens))
                cursor = s_rel
                dur = e_rel - s_rel
                for idx, tok in enumerate(tokens):
                    we = e_rel if idx == len(tokens) - 1 else min(e_rel, cursor + max(0.05, dur * (max(1, len(tok)) / total_chars)))
                    timed_words.append({
                        "word": tok,
                        "start": cursor,
                        "end": max(cursor + 0.04, we),
                        "speaker": seg_speaker,
                    })
                    cursor = we

    if timed_words:
        # Ensure strictly non-decreasing timestamps across segment boundaries
        prev_e = 0.0
        for w in timed_words:
            w["start"] = max(prev_e, w["start"])
            w["end"] = min(clip_dur, max(w["start"] + 0.04, w["end"]))
            prev_e = w["end"]
        return _group_words_into_cues(timed_words, clip_dur=clip_dur, group_size=group_size, max_chars=max_chars)

    if fallback_text and fallback_text.strip():
        return _split_text_to_word_timed_chunks(
            fallback_text.strip()[:160], 0.0, clip_dur, group_size=group_size, max_chars=max_chars
        )

    return []


def _apply_caption_edits(chunks, edits):
    if not edits:
        return chunks
    for chunk in chunks:
        key = f"{chunk['start']:.3f}:{chunk['end']:.3f}"
        edited = edits.get(key)
        if edited:
            chunk["text"] = edited
            tokens = edited.split()
            if len(tokens) == len(chunk.get("words", [])):
                chunk["words"] = [
                    {**word, "word": token} for word, token in zip(chunk["words"], tokens)
                ]
            else:
                # Preserve cue timing when the edit cannot align each replacement word.
                chunk["words"] = []
    return chunks


def build_preview_caption_cues(
    transcript: Optional[Dict],
    clip_start: float,
    clip_end: float,
    aspect_ratio: str = "9:16",
    fallback_text: str = "",
    caption_edits: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Return exact subtitle cues (same logic as ASS/SRT renderer) for frontend preview parity."""
    return _apply_caption_edits(_build_caption_chunks(
        transcript=transcript,
        clip_start=clip_start,
        clip_end=clip_end,
        fallback_text=fallback_text,
        aspect_ratio=aspect_ratio,
    ), caption_edits)


def _detect_keep_spans(
    source_path: str,
    start_time: float,
    duration: float,
    speech_spans: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Trim long detected pauses, keeping any low-volume speech in the transcript."""
    try:
        cmd = [
            "ffmpeg", "-ss", f"{start_time:.3f}", "-i", source_path,
            "-t", f"{duration:.3f}", "-vn",
            "-af", "silencedetect=noise=-32dB:d=0.65", "-f", "null", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        silences: List[Tuple[float, float]] = []
        cur_start: Optional[float] = None
        for line in res.stderr.splitlines():
            m_s = _SILENCE_START_RE.search(line)
            if m_s:
                cur_start = float(m_s.group(1))
            m_e = _SILENCE_END_RE.search(line)
            if m_e and cur_start is not None:
                s_end = float(m_e.group(1))
                # Leave 0.15s natural breathing room around cuts
                trim_s = cur_start + 0.15
                trim_e = s_end - 0.15
                trim_s = max(0.0, trim_s)
                trim_e = min(duration, trim_e)
                if trim_e - trim_s >= 0.35 and not any(
                    start < trim_e and end > trim_s for start, end in speech_spans
                ):
                    silences.append((trim_s, trim_e))
                cur_start = None

        if not silences:
            return [(0.0, duration)]

        keep: List[Tuple[float, float]] = []
        cursor = 0.0
        for ss, se in silences:
            if ss > cursor:
                keep.append((cursor, ss))
            cursor = se
        if duration > cursor:
            keep.append((cursor, duration))

        kept_dur = sum(b - a for a, b in keep)
        # Safety check: only apply silence removal if meaningful (>= 0.8s saved) without gutting clip
        if len(keep) >= 2 and kept_dur >= max(2.0, duration * 0.45) and (duration - kept_dur) >= 0.8:
            return keep
    except Exception:
        pass
    return [(0.0, duration)]


def _remap_time_across_spans(t: float, spans: List[Tuple[float, float]]) -> Optional[float]:
    """Map an original clip-relative timestamp t onto shortened keep_spans timeline."""
    offset = 0.0
    for a, b in spans:
        if t < a:
            return offset
        if a <= t <= b:
            return offset + (t - a)
        offset += (b - a)
    return None


def _remap_chunks_to_spans(chunks: List[Dict[str, Any]], spans: List[Tuple[float, float]]) -> List[Dict[str, Any]]:
    if len(spans) <= 1 and spans == [(0.0, spans[0][1])]:
        return chunks
    total_new = sum(b - a for a, b in spans)
    remapped: List[Dict[str, Any]] = []
    for c in chunks:
        ns = _remap_time_across_spans(c["start"], spans)
        ne = _remap_time_across_spans(c["end"], spans)
        if ns is None:
            continue
        if ne is None or ne <= ns:
            ne = min(total_new, ns + max(0.35, c["end"] - c["start"]))
        if remapped and ns < remapped[-1]["end"] + 0.01:
            ns = remapped[-1]["end"] + 0.01
        if ne - ns < 0.14 or ns >= total_new - 0.04:
            continue

        word_items = []
        orig_words = c.get("words") or []
        if orig_words:
            scale = max(0.2, (ne - ns) / max(0.2, c["end"] - c["start"]))
            w_cur = ns
            for w in orig_words:
                orig_ws = float(w.get("start", c["start"]))
                mapped_ws = _remap_time_across_spans(orig_ws, spans)
                ws = max(w_cur, mapped_ws if mapped_ws is not None else w_cur)
                ws = min(ws, max(w_cur, ne - 0.04))
                dur_w = max(0.05, float(w.get("dur", 0.15)) * scale)
                we = min(ne, max(ws + 0.04, ws + dur_w))
                word_items.append({"word": w["word"], "start": round(ws, 3), "end": round(we, 3), "dur": round(dur_w, 3)})
                w_cur = we
            for wi in range(len(word_items)):
                nxt_s = word_items[wi + 1]["start"] if wi + 1 < len(word_items) else ne
                word_items[wi]["dur"] = round(max(0.04, nxt_s - word_items[wi]["start"]), 3)

        remapped.append({
            "start": round(ns, 3),
            "end": round(ne, 3),
            "text": c["text"],
            "speaker": c.get("speaker", "Speaker 1"),
            "words": word_items,
        })
    return remapped


_SUBTITLE_STYLE_PRESETS: Dict[str, Dict[str, Any]] = {
    "karaoke": {
        "font": "Arial",
        "primary": "&H0000D7FF",
        "secondary": "&H00FFFFFF",
        "outline_color": "&H00000000",
        "back_color": "&H80000000",
        "bold": -1,
        "italic": 0,
        "spacing": 0,
        "border_style": 1,
        "outline": 3,
        "shadow": 2,
        "uppercase": False,
        "margin_v_vert": 180,
        "margin_v_land": 68,
    },
    "bold_pop": {
        "font": "Impact",
        "primary": "&H00FF80FF",
        "secondary": "&H00FFFFFF",
        "outline_color": "&H00000000",
        "back_color": "&H80000000",
        "bold": -1,
        "italic": 0,
        "spacing": 1,
        "border_style": 1,
        "outline": 4,
        "shadow": 2,
        "uppercase": True,
        "margin_v_vert": 190,
        "margin_v_land": 72,
    },
    "hormozi": {
        "font": "Impact",
        "primary": "&H0000E5FF",
        "secondary": "&H00FFFFFF",
        "outline_color": "&H00000000",
        "back_color": "&HA0000000",
        "bold": -1,
        "italic": 0,
        "spacing": 1,
        "border_style": 1,
        "outline": 5,
        "shadow": 3,
        "uppercase": True,
        "margin_v_vert": 200,
        "margin_v_land": 76,
    },
    "neon_glow": {
        "font": "Trebuchet MS",
        "primary": "&H00FFFF00",
        "secondary": "&H00FFFFFF",
        "outline_color": "&H00994400",
        "back_color": "&H70FF6600",
        "bold": -1,
        "italic": 0,
        "spacing": 0.5,
        "border_style": 1,
        "outline": 4,
        "shadow": 3,
        "uppercase": False,
        "margin_v_vert": 180,
        "margin_v_land": 68,
    },
    "cinematic_serif": {
        "font": "Georgia",
        "primary": "&H00D8F4FF",
        "secondary": "&H00F2F2F2",
        "outline_color": "&H00121212",
        "back_color": "&H80000000",
        "bold": 0,
        "italic": -1,
        "spacing": 1,
        "border_style": 1,
        "outline": 2,
        "shadow": 2,
        "uppercase": False,
        "margin_v_vert": 155,
        "margin_v_land": 60,
    },
    "minimal": {
        "font": "Segoe UI",
        "primary": "&H00FFFFFF",
        "secondary": "&H00DCDCDC",
        "outline_color": "&H80000000",
        "back_color": "&H90000000",
        "bold": 0,
        "italic": 0,
        "spacing": 0,
        "border_style": 3,
        "outline": 5,
        "shadow": 0,
        "uppercase": False,
        "margin_v_vert": 145,
        "margin_v_land": 56,
    },
    "boxed": {
        "font": "Arial",
        "primary": "&H0000D7FF",
        "secondary": "&H00FFFFFF",
        "outline_color": "&H00000000",
        "back_color": "&HC8000000",
        "bold": -1,
        "italic": 0,
        "spacing": 0,
        "border_style": 3,
        "outline": 8,
        "shadow": 0,
        "uppercase": False,
        "margin_v_vert": 175,
        "margin_v_land": 68,
    },
    "typewriter": {
        "font": "Consolas",
        "primary": "&H0078FF96",
        "secondary": "&H00F0F0F0",
        "outline_color": "&H00000000",
        "back_color": "&HB008100C",
        "bold": -1,
        "italic": 0,
        "spacing": 1,
        "border_style": 3,
        "outline": 6,
        "shadow": 0,
        "uppercase": False,
        "margin_v_vert": 165,
        "margin_v_land": 64,
    },
}

_ALLOWED_SUBTITLE_FONTS = {
    f.lower(): f
    for f in ("Arial", "Impact", "Segoe UI", "Verdana", "Trebuchet MS", "Georgia", "Consolas")
}


def _resolve_subtitle_font(font_family: str, default_font: str, has_non_latin: bool = False) -> str:
    key = (font_family or "").strip().lower()
    chosen = _ALLOWED_SUBTITLE_FONTS[key] if (key and key != "auto" and key in _ALLOWED_SUBTITLE_FONTS) else default_font
    # Guard against missing Devanagari/Kannada/non-Latin glyphs in stylized display fonts
    if has_non_latin and chosen in ("Impact", "Consolas", "Georgia"):
        return "Nirmala UI"
    return chosen


def _resolve_animation_tag(template: str, animation: Optional[str]) -> str:
    anim = (animation or "auto").strip().lower()
    if anim == "auto":
        if template in ("bold_pop", "hormozi"):
            anim = "pop"
        elif template in ("cinematic_serif", "minimal"):
            anim = "fade"
        else:
            anim = "none"
    if anim == "pop":
        return r"{\fscx88\fscy88\t(0,95,\fscx104\fscy104)\t(95,170,\fscx100\fscy100)}"
    if anim == "fade":
        return r"{\fad(95,65)}"
    if anim == "slide":
        return r"{\fad(75,45)\fscy90\t(0,115,\fscy100)}"
    return ""


def _template_style_line(
    template: str,
    tw: int,
    th: int,
    font_size: int = 44,
    font_family: str = "auto",
    text_color: Optional[str] = None,
    highlight_color: Optional[str] = None,
    bg_color: Optional[str] = None,
    outline_style: Optional[str] = None,
    position: str = "bottom",
    word_highlight: bool = True,
    has_non_latin: bool = False,
    export_preset: str = "custom",
) -> str:
    """Return ASS [V4+ Styles] line matched to template + full user customization."""
    spec = _SUBTITLE_STYLE_PRESETS.get(template, _SUBTITLE_STYLE_PRESETS["karaoke"])
    is_vertical = tw < th
    clamped_fs = max(20, min(84, int(font_size or 44)))
    ref_h = 1280.0 if tw <= th else 800.0
    fs = max(16, int(round(clamped_fs * (th / ref_h))))

    font_name = _resolve_subtitle_font(font_family, spec["font"], has_non_latin=has_non_latin)

    base_text_ass = _css_color_to_ass(text_color, spec["secondary"])
    active_ass = _css_color_to_ass(highlight_color, spec["primary"]) if word_highlight else base_text_ass

    border_style = spec["border_style"]
    outline_col = spec["outline_color"]
    back_col = spec["back_color"]
    outline_w = float(spec["outline"])
    shadow_d = float(spec["shadow"])

    if bg_color is not None and bg_color.strip().lower() not in ("", "auto", "default"):
        bg_low = bg_color.strip().lower()
        if bg_low in ("none", "transparent"):
            border_style = 1
            outline_col = "&H00000000"
            back_col = "&H80000000"
            if outline_w > 5:
                outline_w = 3
            if shadow_d == 0:
                shadow_d = 2
        else:
            box_ass = _css_color_to_ass(bg_color, "&HC0000000")
            border_style = 3
            outline_col = box_ass
            back_col = box_ass
            outline_w = max(6.0, round(fs * 0.14))
            shadow_d = 0

    out_mode = (outline_style or "auto").strip().lower()
    if border_style == 1 and out_mode != "auto":
        if out_mode == "none":
            outline_w, shadow_d = 0, 0
        elif out_mode == "thin":
            outline_w, shadow_d = 2, 1
        elif out_mode == "thick":
            outline_w, shadow_d = 4.5, 2
        elif out_mode == "shadow":
            outline_w, shadow_d = 1, 4

    pos = (position or "bottom").strip().lower()
    if pos == "top":
        alignment = 8
        mv = max(32, int(round(135 * (th / 1280.0))))
    elif pos == "middle":
        alignment = 5
        mv = 0
    else:
        alignment = 2
        mv_base = spec["margin_v_vert"] if is_vertical else spec["margin_v_land"]
        mv = max(24, int(round(mv_base * (th / 1280.0))))

    if is_vertical and export_preset == "instagram_reels" and pos == "bottom":
        mv = max(mv, round(th * 0.24))
    elif is_vertical and export_preset == "youtube_shorts" and pos == "bottom":
        mv = max(mv, round(th * 0.18))
    margin_lr = max(40, round(tw * (0.12 if export_preset == "instagram_reels" else 0.06)))

    return (
        f"Style: Default,{font_name},{fs},"
        f"{active_ass},{base_text_ass},{outline_col},{back_col},"
        f"{spec['bold']},{spec['italic']},0,0,100,100,{spec['spacing']},0,"
        f"{border_style},{outline_w},{shadow_d},{alignment},{margin_lr},{margin_lr},{mv},1"
    )


def _generate_subtitles(
    transcript: Optional[Dict],
    clip_start: float,
    clip_end: float,
    output_dir: Path,
    stem: str,
    tw: int,
    th: int,
    aspect_ratio: str = "9:16",
    caption_template: str = "karaoke",
    subtitle_font_size: int = 44,
    subtitle_font: str = "auto",
    subtitle_text_color: Optional[str] = None,
    subtitle_highlight_color: Optional[str] = None,
    subtitle_bg_color: Optional[str] = None,
    subtitle_outline: Optional[str] = None,
    subtitle_position: str = "bottom",
    subtitle_animation: str = "auto",
    subtitle_word_highlight: bool = True,
    add_captions: bool = True,
    watermark: bool = False,
    keep_spans: Optional[List[Tuple[float, float]]] = None,
    fallback_text: str = "",
    export_preset: str = "custom",
    caption_edits: Optional[Dict[str, str]] = None,
    keywords: Optional[List[str]] = None,
) -> Dict[str, Optional[str]]:
    """Generate SRT + word-by-word ASS subtitles (and watermark layer when plan requires)."""
    srt_path = output_dir / f"{stem}.srt"
    ass_path = output_dir / f"{stem}.ass"

    chunks = (
        _build_caption_chunks(
            transcript, clip_start, clip_end, fallback_text=fallback_text, aspect_ratio=aspect_ratio
        )
        if add_captions
        else []
    )
    chunks = _apply_caption_edits(chunks, caption_edits)
    if chunks and keep_spans and len(keep_spans) > 1:
        chunks = _remap_chunks_to_spans(chunks, keep_spans)

    srt_path_str: Optional[str] = None
    if chunks:
        srt_lines = []
        for idx, c in enumerate(chunks, start=1):
            srt_lines.append(str(idx))
            srt_lines.append(f"{_srt_timestamp(c['start'])} --> {_srt_timestamp(c['end'])}")
            srt_lines.append(c["text"])
            srt_lines.append("")
        srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
        srt_path_str = str(srt_path)
    else:
        srt_path.unlink(missing_ok=True)

    if not chunks and not watermark:
        ass_path.unlink(missing_ok=True)
        return {"srt_path": None, "ass_path": None}

    spec = _SUBTITLE_STYLE_PRESETS.get(caption_template, _SUBTITLE_STYLE_PRESETS["karaoke"])
    use_upper = bool(spec.get("uppercase"))
    has_non_latin = any(bool(_NON_LATIN_RE.search(c["text"])) for c in chunks)
    style_line = _template_style_line(
        caption_template,
        tw,
        th,
        font_size=subtitle_font_size,
        font_family=subtitle_font,
        text_color=subtitle_text_color,
        highlight_color=subtitle_highlight_color,
        bg_color=subtitle_bg_color,
        outline_style=subtitle_outline,
        position=subtitle_position,
        word_highlight=subtitle_word_highlight,
        has_non_latin=has_non_latin,
        export_preset=export_preset,
    )
    anim_tag = _resolve_animation_tag(caption_template, subtitle_animation)
    wm_fs = max(18, int(round(24 * (th / 1280.0))))
    ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {tw}
PlayResY: {th}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{style_line}
Style: Watermark,Arial,{wm_fs},&H80FFFFFF,&H80FFFFFF,&H60000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,9,24,24,24,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: List[str] = []
    emphasized = set(keywords or [])
    for c in chunks:
        words = c.get("words") or []
        if subtitle_word_highlight and words:
            k_parts = []
            for w in words:
                txt = w["word"].replace("\n", " ").replace("{", "(").replace("}", ")")
                if use_upper:
                    txt = txt.upper()
                cs = max(4, int(round(w["dur"] * 100)))
                key = re.sub(r"[^\w]", "", w["word"].casefold())
                if key in emphasized:
                    txt = f"{{\\b700}}{txt}{{\\b{spec['bold']}}}"
                k_parts.append(f"{{\\k{cs}}}{txt}")
            line_txt = " ".join(k_parts)
        else:
            line_txt = c["text"].replace("\n", " ").replace("{", "(").replace("}", ")")
            if use_upper:
                line_txt = line_txt.upper()
        events.append(
            f"Dialogue: 0,{_ass_timestamp(c['start'])},{_ass_timestamp(c['end'])},Default,,0,0,0,,{anim_tag}{line_txt}"
        )

    if watermark:
        total_t = sum(b - a for a, b in keep_spans) if keep_spans else max(1.0, clip_end - clip_start)
        events.append(
            f"Dialogue: 1,{_ass_timestamp(0.0)},{_ass_timestamp(total_t + 1.0)},Watermark,,0,0,0,,ClipForge AI"
        )

    ass_path.write_text(ass_header + "\n".join(events), encoding="utf-8")
    return {"srt_path": srt_path_str, "ass_path": str(ass_path)}


def _eval_keyframes_at(keyframes: List[Dict[str, Any]], t: float) -> Tuple[float, float]:
    """Sample (cx, cy) at timestamp t respecting hard cut boundaries."""
    if not keyframes:
        return 0.5, 0.38
    if t <= keyframes[0]["t"] or len(keyframes) == 1:
        return float(keyframes[0]["cx"]), float(keyframes[0]["cy"])
    for i in range(1, len(keyframes)):
        k0, k1 = keyframes[i - 1], keyframes[i]
        if t < k1["t"]:
            if k1.get("cut") or (k1["t"] - k0["t"]) < 1e-4:
                return float(k0["cx"]), float(k0["cy"])
            u = max(0.0, min(1.0, (t - k0["t"]) / (k1["t"] - k0["t"])))
            return (
                float(k0["cx"]) + u * (float(k1["cx"]) - float(k0["cx"])),
                float(k0["cy"]) + u * (float(k1["cy"]) - float(k0["cy"])),
            )
    return float(keyframes[-1]["cx"]), float(keyframes[-1]["cy"])


def _remap_keyframes_to_spans(
    keyframes: List[Dict[str, Any]], spans: List[Tuple[float, float]]
) -> List[Dict[str, Any]]:
    """Remap tracked framing keyframes across non-silent kept intervals."""
    if not keyframes:
        return [{"t": 0.0, "cx": 0.5, "cy": 0.38, "z": 1.0, "cut": False}]
    if len(spans) <= 1 and spans == [(0.0, spans[0][1])]:
        return keyframes

    remapped: List[Dict[str, Any]] = []
    out_offset = 0.0
    prev_end: Optional[float] = None
    for idx, (sa, sb) in enumerate(spans):
        dur = max(0.0, sb - sa)
        if dur <= 1e-4:
            continue
        cx0, cy0 = _eval_keyframes_at(keyframes, sa)
        is_cut = idx > 0 and (prev_end is None or abs(sa - prev_end) > 0.05)
        remapped.append({"t": round(out_offset, 3), "cx": round(cx0, 4), "cy": round(cy0, 4), "z": 1.0, "cut": is_cut})
        for kf in keyframes:
            if sa + 0.02 < kf["t"] < sb - 0.02:
                remapped.append({
                    "t": round(out_offset + (kf["t"] - sa), 3),
                    "cx": round(float(kf["cx"]), 4),
                    "cy": round(float(kf["cy"]), 4),
                    "z": float(kf.get("z", 1.0)),
                    "cut": bool(kf.get("cut", False)),
                })
        cx1, cy1 = _eval_keyframes_at(keyframes, sb)
        remapped.append({"t": round(out_offset + dur, 3), "cx": round(cx1, 4), "cy": round(cy1, 4), "z": 1.0, "cut": False})
        out_offset += dur
        prev_end = sb
    return remapped or keyframes


def _build_piecewise_expr(keyframes: List[Dict[str, Any]], key: str, default_val: float) -> str:
    """
    Build a shallow balanced-tree FFmpeg expression evaluating piecewise-linear
    camera tracks with instant snaps across cut boundaries (cut=True).
    """
    if not keyframes:
        return f"{default_val:.4f}"
    if len(keyframes) == 1:
        return f"{float(keyframes[0].get(key, default_val)):.4f}"

    vals = [float(kf.get(key, default_val)) for kf in keyframes]
    if max(vals) - min(vals) < 0.0015:
        return f"{vals[0]:.4f}"

    # Build (t_end, expr) intervals: interval i covers t in [t_i, t_{i+1})
    segments: List[Tuple[float, str]] = []
    for i in range(len(keyframes) - 1):
        k0, k1 = keyframes[i], keyframes[i + 1]
        t0, t1 = float(k0["t"]), float(k1["t"])
        v0, v1 = float(k0.get(key, default_val)), float(k1.get(key, default_val))
        if t1 <= t0 + 0.002:
            continue
        if k1.get("cut") or abs(v1 - v0) < 0.0008:
            seg_expr = f"{v0:.4f}"
        else:
            dt = t1 - t0
            dv = v1 - v0
            seg_expr = f"({v0:.4f}+({dv:+.4f})*clip((t-{t0:.3f})/{dt:.3f},0,1))"
        segments.append((t1, seg_expr))

    if not segments:
        return f"{vals[-1]:.4f}"

    # Final hold segment for t >= last_t
    last_val = f"{float(keyframes[-1].get(key, default_val)):.4f}"
    segments.append((1e9, last_val))

    def _tree(lo: int, hi: int) -> str:
        if lo == hi:
            return segments[lo][1]
        mid = (lo + hi) // 2
        t_split = segments[mid][0]
        return f"if(lt(t,{t_split:.3f}),{_tree(lo, mid)},{_tree(mid + 1, hi)})"

    return _tree(0, len(segments) - 1)


def _clamp_expr(raw_expr: str, lo_expr: str, hi_expr: str) -> str:
    """Safe FFmpeg clamp immune to rounding inversions (guarantees hi >= lo)."""
    return f"clip({raw_expr},{lo_expr},max({lo_expr},{hi_expr}))"


def _build_visual_chain(
    src_w: int,
    src_h: int,
    tw: int,
    th: int,
    aspect_ratio: str,
    preset: str,
    speaker_x_norm: float,
    out_duration: float,
    add_zoom: bool,
    ass_path: Optional[str],
    crop_y_norm: float = 0.38,
    crop_zoom: float = 1.0,
    crop_mode: str = "auto",
    keyframes: Optional[List[Dict[str, Any]]] = None,
    content_bounds: Optional[Dict[str, float]] = None,
    avoid_extra_zoom: bool = False,
    target_pix_fmt: str = "yuv420p",
) -> List[str]:
    """
    Build hardware-friendly crop-before-scale visual filter graph:
    - Crops target window in native source resolution BEFORE scaling (cuts pixel count up to 10x)
    - Avoids expensive yuv444p conversions while keeping chroma-aligned even coordinates
    - Renders ASS subtitles at crisp target output resolution (tw x th)
    """
    filters: List[str] = []
    safe_src_w = max(16, int(src_w) - (int(src_w) % 2))
    safe_src_h = max(16, int(src_h) - (int(src_h) % 2))
    src_ar = safe_src_w / float(safe_src_h)
    tgt_ar = tw / float(max(1, th))
    z_manual = max(1.0, min(2.5, float(crop_zoom or 1.0)))

    def _append_post_crop_scale_and_zoom(use_dyn_zoom: bool):
        if use_dyn_zoom and out_duration >= 1.5:
            filters.append(
                f"scale=w='trunc({tw}*(1+0.05*min(1,t/{out_duration:.2f}))/2)*2':"
                f"h='trunc({th}*(1+0.05*min(1,t/{out_duration:.2f}))/2)*2':eval=frame:flags=fast_bilinear"
            )
            filters.append(f"crop={tw}:{th}:(iw-{tw})/2:(ih-{th})/2,setsar=1")
        else:
            filters.append(f"scale={tw}:{th}:flags=bilinear,setsar=1")

    if crop_mode == "manual":
        cx_m = max(0.0, min(1.0, float(speaker_x_norm)))
        cy_m = max(0.0, min(1.0, float(crop_y_norm)))

        if aspect_ratio == "16:9" and z_manual <= 1.001 and src_ar <= tgt_ar + 0.03:
            if safe_src_w != tw or safe_src_h != th:
                filters.append(f"scale={tw}:{th}:force_original_aspect_ratio=decrease:flags=bilinear,setsar=1")
                filters.append(f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2")
            else:
                filters.append("setsar=1")
            if add_zoom and out_duration >= 1.5:
                _append_post_crop_scale_and_zoom(True)
        else:
            if tgt_ar <= src_ar:
                crop_src_h = max(16, min(safe_src_h, int(round((safe_src_h / z_manual) / 2) * 2)))
                crop_src_w = max(16, min(safe_src_w, int(round((crop_src_h * tgt_ar) / 2) * 2)))
            else:
                crop_src_w = max(16, min(safe_src_w, int(round((safe_src_w / z_manual) / 2) * 2)))
                crop_src_h = max(16, min(safe_src_h, int(round((crop_src_w / max(0.05, tgt_ar)) / 2) * 2)))
            crop_x = int(max(0, min(safe_src_w - crop_src_w, round((cx_m * safe_src_w - crop_src_w / 2) / 2) * 2)))
            crop_y = int(max(0, min(safe_src_h - crop_src_h, round((cy_m * safe_src_h - crop_src_h / 2) / 2) * 2)))
            if crop_src_w < safe_src_w or crop_src_h < safe_src_h:
                filters.append(f"crop={crop_src_w}:{crop_src_h}:{crop_x}:{crop_y}")
            _append_post_crop_scale_and_zoom(bool(add_zoom))
    elif aspect_ratio in ("9:16", "1:1"):
        bounds = content_bounds or {"left": 0.0, "right": 1.0, "top": 0.0, "bottom": 1.0}
        b_l = max(0.0, min(0.45, float(bounds.get("left", 0.0))))
        b_r = max(b_l + 0.24, min(1.0, float(bounds.get("right", 1.0))))
        b_t = max(0.0, min(0.45, float(bounds.get("top", 0.0))))
        b_b = max(b_t + 0.28, min(1.0, float(bounds.get("bottom", 1.0))))

        avail_w = safe_src_w * (b_r - b_l)
        avail_h = safe_src_h * (b_b - b_t)
        active_ar = avail_w / max(1.0, avail_h)

        if tgt_ar <= active_ar:
            crop_src_h = max(16, min(safe_src_h, int(round(avail_h / 2) * 2)))
            crop_src_w = max(16, min(safe_src_w, int(round((crop_src_h * tgt_ar) / 2) * 2)))
        else:
            crop_src_w = max(16, min(safe_src_w, int(round(avail_w / 2) * 2)))
            crop_src_h = max(16, min(safe_src_h, int(round((crop_src_w / max(0.05, tgt_ar)) / 2) * 2)))

        active_kfs = keyframes if keyframes else [{"t": 0.0, "cx": float(speaker_x_norm), "cy": float(crop_y_norm), "cut": False}]
        cx_expr = _build_piecewise_expr(active_kfs, "cx", float(speaker_x_norm))
        cy_expr = _build_piecewise_expr(active_kfs, "cy", float(crop_y_norm))

        lo_x = f"max(0,{b_l * safe_src_w:.2f})"
        hi_x = f"min({safe_src_w - crop_src_w},{b_r * safe_src_w - crop_src_w:.2f})"
        lo_y = f"max(0,{b_t * safe_src_h:.2f})"
        hi_y = f"min({safe_src_h - crop_src_h},{b_b * safe_src_h - crop_src_h:.2f})"
        x_expr = _clamp_expr(f"({cx_expr})*{safe_src_w}-{crop_src_w}/2", lo_x, hi_x)
        y_expr = _clamp_expr(f"({cy_expr})*{safe_src_h}-{crop_src_h}/2", lo_y, hi_y)

        if len(active_kfs) <= 1 and "if(" not in x_expr and "if(" not in y_expr:
            cx_static = float(active_kfs[0]["cx"])
            cy_static = float(active_kfs[0]["cy"])
            lo_xn = max(0.0, b_l * safe_src_w)
            hi_xn = max(lo_xn, min(safe_src_w - crop_src_w, b_r * safe_src_w - crop_src_w))
            lo_yn = max(0.0, b_t * safe_src_h)
            hi_yn = max(lo_yn, min(safe_src_h - crop_src_h, b_b * safe_src_h - crop_src_h))
            sx = int(round(max(lo_xn, min(hi_xn, cx_static * safe_src_w - crop_src_w / 2)) / 2) * 2)
            sy = int(round(max(lo_yn, min(hi_yn, cy_static * safe_src_h - crop_src_h / 2)) / 2) * 2)
            filters.append(f"crop={crop_src_w}:{crop_src_h}:{sx}:{sy}")
        else:
            filters.append(
                f"crop={crop_src_w}:{crop_src_h}:x='trunc(({x_expr})/2)*2':y='trunc(({y_expr})/2)*2'"
            )

        use_dyn_zoom = bool(add_zoom and out_duration >= 1.5 and not avoid_extra_zoom)
        _append_post_crop_scale_and_zoom(use_dyn_zoom)
    else:
        if safe_src_w != tw or safe_src_h != th:
            filters.append(f"scale={tw}:{th}:force_original_aspect_ratio=decrease:flags=bilinear,setsar=1")
            filters.append(f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2")
        else:
            filters.append("setsar=1")
        if add_zoom and out_duration >= 1.5:
            _append_post_crop_scale_and_zoom(True)

    if preset == "cinematic":
        filters.append("eq=contrast=1.1:brightness=0.02:saturation=1.2")
    elif preset == "motivational":
        filters.append("eq=contrast=1.15:brightness=0.03:saturation=1.1")
    elif preset == "gaming":
        filters.append("eq=contrast=1.18:saturation=1.28")
    elif preset == "funny":
        filters.append("eq=brightness=0.04:saturation=1.12")
    elif preset == "educational":
        filters.append("eq=contrast=1.05:saturation=1.05")

    if ass_path and os.path.exists(ass_path):
        escaped = _escape_ffmpeg_filter_path(ass_path)
        filters.append(f"ass='{escaped}'")

    if target_pix_fmt:
        filters.append(f"format={target_pix_fmt}")

    return filters


def _generate_thumbnail(
    source_path: str,
    timestamp: float,
    output_path: str,
    aspect_ratio: str = "9:16",
    focus_x: float = 0.5,
    focus_y: float = 0.38,
    crop_zoom: float = 1.0,
) -> None:
    try:
        if aspect_ratio == "9:16":
            tw, th = 360, 640
        elif aspect_ratio == "1:1":
            tw, th = 480, 480
        else:
            tw, th = 640, 360
        z = max(1.0, min(2.5, float(crop_zoom or 1.0)))
        if aspect_ratio in ("9:16", "1:1") or z > 1.001:
            vf = (
                f"scale=w='max({tw},trunc(iw*max({tw}/iw,{th}/ih)*{z:.3f}/2)*2)':"
                f"h='max({th},trunc(ih*max({tw}/iw,{th}/ih)*{z:.3f}/2)*2)',"
                f"crop={tw}:{th}:x='clip({focus_x:.4f}*iw-{tw}/2,0,max(0,iw-{tw}))':"
                f"y='clip({focus_y:.4f}*ih-{th}/2,0,max(0,ih-{th}))'"
            )
        else:
            vf = f"scale={tw}:{th}:force_original_aspect_ratio=decrease,pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2"
        subprocess.run(
            [
                "ffmpeg", "-ss", f"{max(0.0, timestamp):.2f}", "-i", source_path,
                "-vframes", "1", "-vf", vf, "-y", output_path,
            ],
            capture_output=True, text=True, timeout=30,
        )
    except Exception:
        pass


def _music_filter(voice, duration):
    fade = min(0.3, duration / 4)
    bed = f"[1:a:0]volume=0.09,afade=t=in:d={fade:.3f},afade=t=out:st={duration - fade:.3f}:d={fade:.3f}"
    if not voice:
        return bed + "[mix]"
    return (
        f"{voice}asplit[dialogue][key];{bed}[bed];"
        "[bed][key]sidechaincompress=threshold=0.035:ratio=8:attack=25:release=300[ducked];"
        "[dialogue][ducked]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[mix]"
    )


def _run_render_process(cmd, timeout, cancel_event):
    if cancel_event is None:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
        deadline = time.monotonic() + timeout
        try:
            while not cancel_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd[0], timeout)
                try:
                    stdout, stderr = child.communicate(timeout=min(0.5, remaining))
                    return subprocess.CompletedProcess(cmd, child.returncode, stdout, stderr)
                except subprocess.TimeoutExpired:
                    continue
            raise InterruptedError("Clip render cancelled.")
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate()


def _render_once(
    source_path: str,
    src_w: int,
    src_h: int,
    tw: int,
    th: int,
    start_time: float,
    duration: float,
    output_path: str,
    preset: str,
    aspect_ratio: str,
    speaker_x_norm: float,
    add_zoom: bool,
    normalize_audio: bool,
    keep_spans: List[Tuple[float, float]],
    ass_path: Optional[str],
    crop_y_norm: float = 0.38,
    crop_zoom: float = 1.0,
    crop_mode: str = "auto",
    keyframes: Optional[List[Dict[str, Any]]] = None,
    content_bounds: Optional[Dict[str, float]] = None,
    avoid_extra_zoom: bool = False,
    use_hardware: bool = True,
    src_fps: float = 30.0,
    src_codec: str = "h264",
    has_audio: bool = True,
    watermark: bool = False,
    precise_trim: bool = False,
    music_path: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[subprocess.CompletedProcess, str, Optional[float]]:
    attempt_timeout = settings.FFMPEG_HARDWARE_ATTEMPT_TIMEOUT_SECONDS if use_hardware else 600.0
    out_dur = sum(b - a for a, b in keep_spans)
    active_kfs = _remap_keyframes_to_spans(keyframes, keep_spans) if keyframes and len(keep_spans) > 1 else keyframes

    # Stream copy can move a cut to a keyframe. Speech needs the selected timestamps.
    if not precise_trim and not music_path and check_keyframe_copy_eligible(
        source_codec=src_codec,
        aspect_ratio=aspect_ratio,
        src_w=src_w,
        src_h=src_h,
        tw=tw,
        th=th,
        add_captions=bool(ass_path),
        watermark=watermark,
        preset=preset,
        add_zoom=add_zoom,
        crop_mode=crop_mode,
        crop_zoom=crop_zoom,
        keep_spans_count=len(keep_spans),
    ) and not normalize_audio:
        copy_cmd = [
            "ffmpeg",
            "-ss", f"{start_time:.3f}",
            "-i", source_path,
            "-t", f"{duration:.3f}",
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart",
            "-y",
            output_path,
        ]
        copy_res = _run_render_process(copy_cmd, 180, cancel_event)
        if copy_res.returncode == 0 and Path(output_path).exists() and Path(output_path).stat().st_size > 8192:
            return copy_res, "stream_copy", None

    enc_args, enc_name = build_encode_args(use_hardware=use_hardware)
    target_pix_fmt = "nv12" if "qsv" in enc_name else "yuv420p"

    visual_filters = _build_visual_chain(
        src_w=src_w, src_h=src_h, tw=tw, th=th,
        aspect_ratio=aspect_ratio, preset=preset,
        speaker_x_norm=speaker_x_norm, out_duration=out_dur,
        add_zoom=add_zoom, ass_path=ass_path,
        crop_y_norm=crop_y_norm, crop_zoom=crop_zoom, crop_mode=crop_mode,
        keyframes=active_kfs, content_bounds=content_bounds,
        avoid_extra_zoom=avoid_extra_zoom,
        target_pix_fmt=target_pix_fmt,
    )
    vf_tail = ",".join(visual_filters)

    # Cap frame rate at 30fps without duplicating lower native frame rates (e.g. 24fps stays 24fps)
    fps_prefix = "fps=30," if (src_fps > 30.5 or src_fps <= 0) else ""

    if has_audio:
        af_tail = "loudnorm=I=-16:TP=-1.5:LRA=11,volumedetect" if normalize_audio else "volumedetect"
    else:
        af_tail = "anull"

    decode_prefix = build_decode_prefix(src_codec, allow_hw=use_hardware)
    profile = detect_hardware_profile()
    filter_threads = str(max(1, profile["cpu_count"] // profile["render_workers"]))
    use_concat = len(keep_spans) > 1
    music_input = ["-stream_loop", "-1", "-i", music_path] if music_path else []
    script_path = Path(output_path).with_suffix(".filter.txt")
    try:
        if not use_concat:
            vf_str = fps_prefix + vf_tail
            cmd = [
                "ffmpeg",
                "-filter_threads", filter_threads,
                "-filter_complex_threads", filter_threads,
                *decode_prefix,
                "-ss", f"{start_time:.3f}",
                "-i", source_path,
                *music_input,
                "-t", f"{duration:.3f}",
            ]
            if len(vf_str) > 16000:
                script_path.write_text(vf_str, encoding="utf-8")
                cmd.extend(["-/vf", str(script_path)])
            else:
                cmd.extend(["-vf", vf_str])
            if music_path:
                voice = f"[0:a]{af_tail}[voice];[voice]" if has_audio else ""
                cmd.extend(["-filter_complex", _music_filter(voice, out_dur), "-map", "0:v:0", "-map", "[mix]", "-c:a", "aac", "-b:a", "128k"])
            elif has_audio:
                cmd.extend(["-af", af_tail, "-c:a", "aac", "-b:a", "128k"])
            else:
                cmd.extend(["-an"])
            cmd.extend([
                *enc_args,
                "-movflags", "+faststart",
                "-y",
                output_path,
            ])
            res = _run_render_process(cmd, attempt_timeout, cancel_event)
        else:
            # Synchronized multi-segment silence removal via filter_complex
            k = len(keep_spans)
            v_splits = "".join(f"[vs{i}]" for i in range(k))
            a_splits = "".join(f"[as{i}]" for i in range(k))
            fc_parts = [
                f"[0:v]{fps_prefix}split={k}{v_splits}" if fps_prefix else f"[0:v]split={k}{v_splits}",
            ]
            if has_audio:
                fc_parts.append(f"[0:a]asplit={k}{a_splits}")
            concat_inputs = []
            for i, (sa, sb) in enumerate(keep_spans):
                fc_parts.append(f"[vs{i}]trim=start={sa:.3f}:end={sb:.3f},setpts=PTS-STARTPTS[vt{i}]")
                if has_audio:
                    fc_parts.append(f"[as{i}]atrim=start={sa:.3f}:end={sb:.3f},asetpts=PTS-STARTPTS[at{i}]")
                    concat_inputs.append(f"[vt{i}][at{i}]")
                else:
                    concat_inputs.append(f"[vt{i}]")
            if has_audio:
                fc_parts.append(f"{''.join(concat_inputs)}concat=n={k}:v=1:a=1[vc][ac]")
                fc_parts.append(f"[vc]{vf_tail}[vout]")
                fc_parts.append(f"[ac]{af_tail}[aout]")
            else:
                fc_parts.append(f"{''.join(concat_inputs)}concat=n={k}:v=1:a=0[vc]")
                fc_parts.append(f"[vc]{vf_tail}[vout]")
            if music_path:
                fc_parts.append(_music_filter("[aout]" if has_audio else "", out_dur))
            fc_str = ";".join(fc_parts)

            cmd = [
                "ffmpeg",
                "-filter_threads", filter_threads,
                "-filter_complex_threads", filter_threads,
                *decode_prefix,
                "-ss", f"{start_time:.3f}",
                "-t", f"{duration:.3f}",
                "-i", source_path,
                *music_input,
                "-t", f"{duration:.3f}",
            ]
            if len(fc_str) > 16000:
                script_path.write_text(fc_str, encoding="utf-8")
                cmd.extend(["-/filter_complex", str(script_path)])
            else:
                cmd.extend(["-filter_complex", fc_str])
            cmd.extend(["-map", "[vout]"])
            if music_path or has_audio:
                cmd.extend(["-map", "[mix]" if music_path else "[aout]", "-c:a", "aac", "-b:a", "128k"])
            cmd.extend([
                *enc_args,
                "-movflags", "+faststart",
                "-y",
                output_path,
            ])
            res = _run_render_process(cmd, attempt_timeout, cancel_event)

        mean_db: Optional[float] = None
        if res.returncode == 0 and has_audio:
            m_mean = _VOL_MEAN_OUT_RE.search(res.stderr or "")
            if m_mean:
                mean_db = float(m_mean.group(1))
        return res, enc_name, mean_db
    finally:
        script_path.unlink(missing_ok=True)


def _render_clip_sync(
    source_path: str,
    start_time: float,
    end_time: float,
    output_path: str,
    thumbnail_path: str,
    output_dir: Path,
    stem: str,
    preset: str = "podcast",
    aspect_ratio: str = "9:16",
    caption_template: str = "karaoke",
    subtitle_font_size: int = 44,
    subtitle_font: str = "auto",
    subtitle_text_color: Optional[str] = None,
    subtitle_highlight_color: Optional[str] = None,
    subtitle_bg_color: Optional[str] = None,
    subtitle_outline: Optional[str] = None,
    subtitle_position: str = "bottom",
    subtitle_animation: str = "auto",
    subtitle_word_highlight: bool = True,
    add_captions: bool = True,
    add_zoom: bool = True,
    remove_silence: bool = False,
    normalize_audio: bool = True,
    max_resolution: str = "720p",
    watermark: bool = False,
    speaker_x_norm: Optional[float] = None,
    crop_y_norm: Optional[float] = None,
    crop_zoom: float = 1.0,
    crop_mode: str = "auto",
    transcript: Optional[Dict] = None,
    fallback_text: str = "",
    pre_checks: Optional[Dict[str, bool]] = None,
    source_meta: Optional[Dict[str, Any]] = None,
    export_preset: str = "custom",
    caption_edits: Optional[Dict[str, str]] = None,
    background_music: bool = False,
    keywords: Optional[List[str]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Render a clip with hardware acceleration, smart framing, QC, and transparent CPU fallback."""
    t_clip_start = time.perf_counter()
    caption_work_ms = 0.0
    duration = max(1.0, float(end_time) - float(start_time))
    meta = source_meta or _probe_source_meta(source_path)
    src_w = int(meta.get("width") or 1280)
    src_h = int(meta.get("height") or 720)
    src_fps = float(meta.get("fps") or 30.0)
    src_codec = str(meta.get("codec") or "h264")
    has_audio = bool(meta.get("has_audio", True))
    tw, th = _target_dimensions(aspect_ratio, max_resolution)

    effective_mode = "manual" if crop_mode == "manual" else "auto"
    keyframes: Optional[List[Dict[str, Any]]] = None
    content_bounds: Optional[Dict[str, float]] = None
    avoid_extra_zoom = False

    if effective_mode == "manual":
        resolved_x = max(0.0, min(1.0, float(speaker_x_norm if speaker_x_norm is not None else 0.5)))
        resolved_y = max(0.0, min(1.0, float(crop_y_norm if crop_y_norm is not None else 0.38)))
        resolved_zoom = max(1.0, min(2.5, float(crop_zoom or 1.0)))
    elif aspect_ratio in ("9:16", "1:1"):
        face_info = analyze_clip_framing(
            video_path=source_path,
            start_time=start_time,
            end_time=end_time,
            aspect_ratio=aspect_ratio,
            src_w=src_w,
            src_h=src_h,
        )
        resolved_x = float(face_info["speaker_x_norm"])
        resolved_y = float(face_info.get("speaker_y_norm", 0.38))
        resolved_zoom = 1.0
        keyframes = face_info.get("keyframes")
        content_bounds = face_info.get("content_bounds")
        avoid_extra_zoom = bool(face_info.get("avoid_extra_zoom", False))
    else:
        resolved_x = float(speaker_x_norm if speaker_x_norm is not None else 0.5)
        resolved_y = float(crop_y_norm if crop_y_norm is not None else 0.38)
        resolved_zoom = 1.0

    segments = (transcript or {}).get("segments") or []
    keep_spans = [(0.0, duration)]
    if remove_silence:
        speech_spans = [
            (segment["start"] - start_time, segment["end"] - start_time)
            for segment in segments
            if segment["end"] > start_time and segment["start"] < end_time
        ]
        keep_spans = _detect_keep_spans(source_path, start_time, duration, speech_spans)

    has_speech = bool(segments) or bool(fallback_text.strip())
    hw_prof = detect_hardware_profile()
    hw_avail = bool(hw_prof.get("hardware_accelerated"))

    music_path = settings.BACKGROUND_MUSIC_PATH.strip() if background_music else None
    if background_music and (not music_path or not Path(music_path).is_file()):
        raise ValueError("The configured background music file is unavailable.")

    # Retry with CPU and simpler visual effects while keeping required captions/audio.
    attempts = [
        {"hw": hw_avail, "zoom": add_zoom, "spans": keep_spans, "use_ass": add_captions or watermark, "norm": normalize_audio, "dynamic_kfs": True},
    ]
    if hw_avail:
        attempts.append({"hw": False, "zoom": add_zoom, "spans": keep_spans, "use_ass": add_captions or watermark, "norm": normalize_audio, "dynamic_kfs": True})
    attempts.extend([
        {"hw": False, "zoom": False, "spans": [(0.0, duration)], "use_ass": add_captions or watermark, "norm": normalize_audio, "dynamic_kfs": False},
        {"hw": False, "zoom": False, "spans": [(0.0, duration)], "use_ass": add_captions or watermark, "norm": False, "dynamic_kfs": False},
    ])

    last_err = ""
    last_report: Dict[str, Any] = {}
    srt_path_out: Optional[str] = None
    encoder_used = hw_prof.get("selected_encoder", "libx264")
    retries_used = 0

    for idx, cfg in enumerate(attempts):
        caption_started = time.perf_counter()
        sub_info = _generate_subtitles(
            transcript=transcript,
            clip_start=start_time,
            clip_end=end_time,
            output_dir=output_dir,
            stem=stem,
            tw=tw,
            th=th,
            aspect_ratio=aspect_ratio,
            caption_template=caption_template,
            subtitle_font_size=subtitle_font_size,
            subtitle_font=subtitle_font,
            subtitle_text_color=subtitle_text_color,
            subtitle_highlight_color=subtitle_highlight_color,
            subtitle_bg_color=subtitle_bg_color,
            subtitle_outline=subtitle_outline,
            subtitle_position=subtitle_position,
            subtitle_animation=subtitle_animation,
            subtitle_word_highlight=subtitle_word_highlight,
            add_captions=add_captions and cfg["use_ass"],
            watermark=watermark and cfg["use_ass"],
            keep_spans=cfg["spans"],
            fallback_text=fallback_text,
            export_preset=export_preset,
            caption_edits=caption_edits,
            keywords=keywords,
        )
        caption_work_ms += (time.perf_counter() - caption_started) * 1000
        srt_path_out = sub_info["srt_path"]

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Clip render cancelled.")
        try:
            res, enc_name, mean_db = _render_once(
                source_path=source_path,
                src_w=src_w, src_h=src_h, tw=tw, th=th,
                start_time=start_time, duration=duration,
                output_path=output_path,
                preset=preset, aspect_ratio=aspect_ratio,
                speaker_x_norm=resolved_x,
                add_zoom=cfg["zoom"],
                normalize_audio=cfg["norm"],
                keep_spans=cfg["spans"],
                ass_path=sub_info["ass_path"] if cfg["use_ass"] else None,
                crop_y_norm=resolved_y,
                crop_zoom=resolved_zoom,
                crop_mode=effective_mode,
                keyframes=keyframes if cfg["dynamic_kfs"] else None,
                content_bounds=content_bounds,
                avoid_extra_zoom=avoid_extra_zoom,
                use_hardware=cfg["hw"],
                src_fps=src_fps,
                src_codec=src_codec,
                has_audio=has_audio,
                watermark=watermark and cfg["use_ass"],
                precise_trim=has_speech,
                music_path=music_path,
                cancel_event=cancel_event,
            )
        except subprocess.TimeoutExpired:
            last_err = "Hardware encoder stalled" if cfg["hw"] else "FFmpeg render timed out"
            retries_used = idx + 1
            logger.warning("%s; retrying with the remaining render presets", last_err)
            continue
        encoder_used = enc_name
        if res.returncode != 0:
            last_err = (res.stderr or "")[-400:]
            retries_used = idx + 1
            continue

        expected_out_dur = sum(b - a for a, b in cfg["spans"])
        qc = verify_rendered_clip(
            output_path=output_path,
            subtitle_srt_path=srt_path_out,
            expected_aspect_ratio=aspect_ratio,
            expected_duration=expected_out_dur,
            add_captions=add_captions and cfg["use_ass"],
            has_speech_transcript=has_speech,
            pre_checks=pre_checks,
            precomputed_mean_db=mean_db,
            expected_audio=has_audio or bool(music_path),
            expected_size=(tw, th) if export_preset != "custom" else None,
        )
        qc["retries_used"] = idx
        qc["encoder_used"] = enc_name
        last_report = qc
        if qc["passed"]:
            break
        last_err = qc.get("summary", "Quality check failed")
        retries_used = idx + 1

    if not last_report.get("passed"):
        raise RuntimeError(f"Clip failed quality validation after {retries_used} attempts: {last_err}")

    thumb_ts = min(start_time + min(1.0, duration * 0.25), max(0.0, end_time - 0.1))
    first_kf = keyframes[0] if keyframes else None
    thumb_x = float(first_kf["cx"]) if (first_kf and effective_mode == "auto") else resolved_x
    thumb_y = float(first_kf["cy"]) if (first_kf and effective_mode == "auto") else resolved_y
    _generate_thumbnail(
        source_path,
        thumb_ts,
        thumbnail_path,
        aspect_ratio=aspect_ratio,
        focus_x=thumb_x,
        focus_y=thumb_y,
        crop_zoom=resolved_zoom if effective_mode == "manual" else 1.0,
    )

    return {
        "srt_path": srt_path_out,
        "caption_work_ms": round(caption_work_ms, 1),
        "speaker_x_norm": resolved_x,
        "crop_y_norm": resolved_y,
        "crop_zoom": resolved_zoom,
        "crop_mode": effective_mode,
        "crop_keyframes": keyframes,
        "quality_report": last_report,
        "encoder_used": encoder_used,
        "render_ms": round((time.perf_counter() - t_clip_start) * 1000.0, 1),
    }


async def render_single_clip(
    source_path: str,
    project_id: str,
    clip_filename: str,
    thumb_filename: str,
    start_time: float,
    end_time: float,
    preset: str = "podcast",
    aspect_ratio: str = "9:16",
    caption_template: str = "karaoke",
    subtitle_font_size: int = 44,
    subtitle_font: str = "auto",
    subtitle_text_color: Optional[str] = None,
    subtitle_highlight_color: Optional[str] = None,
    subtitle_bg_color: Optional[str] = None,
    subtitle_outline: Optional[str] = None,
    subtitle_position: str = "bottom",
    subtitle_animation: str = "auto",
    subtitle_word_highlight: bool = True,
    add_captions: bool = True,
    add_zoom: bool = True,
    remove_silence: bool = False,
    normalize_audio: bool = True,
    max_resolution: str = "720p",
    watermark: bool = False,
    speaker_x_norm: Optional[float] = None,
    crop_y_norm: Optional[float] = None,
    crop_zoom: float = 1.0,
    crop_mode: str = "auto",
    transcript: Optional[Dict] = None,
    fallback_text: str = "",
    pre_checks: Optional[Dict[str, bool]] = None,
    source_meta: Optional[Dict[str, Any]] = None,
    export_preset: str = "custom",
    caption_edits: Optional[Dict[str, str]] = None,
    background_music: bool = False,
    keywords: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Render/re-render one clip asynchronously with smart editing and quality verification."""
    output_dir = settings.output_path / project_id
    output_dir.mkdir(parents=True, exist_ok=True)
    cancel_event = threading.Event()

    def render_and_publish():
        with TemporaryDirectory(dir=output_dir, prefix=".render-") as directory:
            staging = Path(directory)
            output_path = str(staging / clip_filename)
            thumbnail_path = str(staging / thumb_filename)
            stem = Path(clip_filename).stem

            info = _render_clip_sync(
                source_path,
                start_time,
                end_time,
                output_path,
                thumbnail_path,
                staging,
                stem,
                preset,
                aspect_ratio,
                caption_template,
                subtitle_font_size,
                subtitle_font,
                subtitle_text_color,
                subtitle_highlight_color,
                subtitle_bg_color,
                subtitle_outline,
                subtitle_position,
                subtitle_animation,
                subtitle_word_highlight,
                add_captions,
                add_zoom,
                remove_silence,
                normalize_audio,
                max_resolution,
                watermark,
                speaker_x_norm,
                crop_y_norm,
                crop_zoom,
                crop_mode,
                transcript,
                fallback_text,
                pre_checks,
                source_meta,
                export_preset,
                caption_edits,
                background_music,
                keywords,
                cancel_event,
            )
            if cancel_event.is_set():
                raise InterruptedError("Clip render cancelled.")

            # Only publish files from a successful render. A failed edit leaves its prior version intact.
            for artifact in staging.iterdir():
                artifact.replace(output_dir / artifact.name)
            if info.get("srt_path"):
                info["srt_path"] = str(output_dir / Path(info["srt_path"]).name)
            else:
                (output_dir / f"{stem}.srt").unlink(missing_ok=True)

        return info

    profile = await asyncio.to_thread(detect_hardware_profile)
    async with _render_budget(profile["render_workers"]):
        worker = asyncio.create_task(asyncio.to_thread(render_and_publish))
        try:
            info = await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancel_event.set()
            await asyncio.gather(worker, return_exceptions=True)
            raise

    return {
        "output_path": f"/outputs/{project_id}/{clip_filename}",
        "thumbnail_path": f"/outputs/{project_id}/{thumb_filename}",
        "srt_path": info["srt_path"],
        "caption_work_ms": info.get("caption_work_ms"),
        "speaker_x_norm": info["speaker_x_norm"],
        "crop_y_norm": info["crop_y_norm"],
        "crop_zoom": info["crop_zoom"],
        "crop_mode": info["crop_mode"],
        "crop_keyframes": info["crop_keyframes"],
        "quality_report": info["quality_report"],
        "encoder_used": info.get("encoder_used"),
        "render_ms": info.get("render_ms"),
    }


async def generate_clip_files(
    source_path: str,
    candidates: List[Dict],
    project_id: str,
    preset: str = "podcast",
    aspect_ratio: str = "9:16",
    caption_template: str = "karaoke",
    subtitle_font_size: int = 44,
    subtitle_font: str = "auto",
    subtitle_text_color: Optional[str] = None,
    subtitle_highlight_color: Optional[str] = None,
    subtitle_bg_color: Optional[str] = None,
    subtitle_outline: Optional[str] = None,
    subtitle_position: str = "bottom",
    subtitle_animation: str = "auto",
    subtitle_word_highlight: bool = True,
    add_captions: bool = True,
    add_zoom: bool = True,
    remove_silence: bool = False,
    normalize_audio: bool = True,
    max_resolution: str = "720p",
    watermark: bool = False,
    transcript: Optional[Dict] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    on_clip_ready: Optional[Callable[[Dict[str, Any]], Any]] = None,
    max_workers: Optional[int] = None,
    start_index: int = 0,
    export_preset: str = "custom",
    background_music: bool = False,
    filename_prefix: str = "clip",
    target_count: Optional[int] = None,
) -> List[Dict]:
    """
    Generate, quality-verify, and store rendered clip files using a bounded parallel
    worker pool while delivering highest-priority clips progressively as each finishes.
    """
    output_dir = settings.output_path / project_id
    output_dir.mkdir(parents=True, exist_ok=True)
    if not candidates:
        return []

    source_meta, hw_prof = await asyncio.gather(
        asyncio.to_thread(_probe_source_meta, source_path),
        asyncio.to_thread(detect_hardware_profile),
    )
    workers = max(1, int(max_workers or hw_prof.get("render_workers", 2)))

    total = min(len(candidates), target_count) if target_count is not None else len(candidates)
    completed_cnt = 0
    results_by_idx: Dict[int, Dict] = {}

    if progress_callback:
        progress_callback(
            0,
            total,
            f"Rendering {total} clip(s) on {hw_prof.get('selected_encoder', 'cpu')} ({workers} workers)...",
        )

    async def _render_one(idx: int, candidate: Dict) -> Tuple[int, Optional[Dict]]:
        clip_num = start_index + idx + 1
        clip_filename = f"{filename_prefix}_{clip_num}.mp4"
        thumb_prefix = "thumb" if filename_prefix == "clip" else filename_prefix + "_thumb"
        thumb_filename = f"{thumb_prefix}_{clip_num}.jpg"
        rendered = await render_single_clip(
            source_path=source_path,
            project_id=project_id,
            clip_filename=clip_filename,
            thumb_filename=thumb_filename,
            start_time=candidate["start_time"],
            end_time=candidate["end_time"],
            preset=preset,
            aspect_ratio=aspect_ratio,
            caption_template=caption_template,
            subtitle_font_size=subtitle_font_size,
            subtitle_font=subtitle_font,
            subtitle_text_color=subtitle_text_color,
            subtitle_highlight_color=subtitle_highlight_color,
            subtitle_bg_color=subtitle_bg_color,
            subtitle_outline=subtitle_outline,
            subtitle_position=subtitle_position,
            subtitle_animation=subtitle_animation,
            subtitle_word_highlight=subtitle_word_highlight,
            add_captions=add_captions,
            add_zoom=add_zoom,
            remove_silence=remove_silence,
            normalize_audio=normalize_audio,
            max_resolution=max_resolution,
            watermark=watermark,
            transcript=transcript,
            fallback_text=candidate.get("transcript_excerpt", ""),
            pre_checks=candidate.get("pre_quality_checks"),
            source_meta=source_meta,
            export_preset=export_preset,
            background_music=background_music,
            keywords=(candidate.get("editorial") or {}).get("keywords"),
        )
        return idx, {**candidate, **rendered}

    candidates_in_order = iter(enumerate(candidates))
    active = set()
    try:
        while len(results_by_idx) < total:
            # Only start a reserve when a slot won't be filled by an in-flight render.
            capacity = min(workers, total - len(results_by_idx))
            while len(active) < capacity:
                candidate = next(candidates_in_order, None)
                if candidate is None:
                    break
                active.add(asyncio.create_task(_render_one(*candidate)))
            if not active:
                break
            done, active = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                try:
                    idx, item = task.result()
                    if item is None:
                        continue
                    if on_clip_ready is not None:
                        cb_res = on_clip_ready(item)
                        if inspect.isawaitable(cb_res):
                            await cb_res
                    results_by_idx[idx] = item
                    completed_cnt += 1
                    if progress_callback:
                        enc = item.get("encoder_used", "hw")
                        progress_callback(
                            completed_cnt,
                            total,
                            f"Delivered {completed_cnt}/{total} verified clips ({enc}): {item.get('title', 'Clip')[:30]}",
                        )
                except FileNotFoundError:
                    raise RuntimeError(
                        "FFmpeg not found. Install FFmpeg:\n"
                        "  Windows: winget install Gyan.FFmpeg  OR  choco install ffmpeg"
                    )
                except Exception as exc:
                    logger.warning("Clip candidate failed render or delivery: %s", exc)
    finally:
        for task in active:
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)

    return [results_by_idx[i] for i in sorted(results_by_idx.keys())]
