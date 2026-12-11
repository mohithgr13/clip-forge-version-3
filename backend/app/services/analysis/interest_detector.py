"""ClipForge AI - Intelligent AI Context & Engagement Scoring Engine

Analyzes complete transcripts (via overlapping LLM chunks when API keys are
configured, or a narrative-arc + contextual NLP/audio scoring engine locally).

Produces calibrated Engagement Potential Scores (0-100) across 6 dimensions:
- hook_strength (0-10)
- emotional_intensity (0-10)
- curiosity (0-10)
- story_completeness (0-10)
- visual_engagement (0-10)
- shareability (0-10)
"""
import asyncio
import hashlib
import json
import logging
import re
import time
import wave
from math import isfinite
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from app.core.config import settings
from app.services.analysis.media_context import identify_speakers, sample_scene_cuts
from app.services.analysis.retention import apply_retention_rubric

# Bounded chunk analysis cache (keyed by transcript digest + duration/max params) to avoid repeating identical analysis
logger = logging.getLogger(__name__)

_ANALYSIS_CACHE: Dict[str, List[Dict[str, Any]]] = {}


_HOOK_RE = re.compile(
    r"\b(you won'?t believe|here'?s the thing|listen to this|what happened next|"
    r"i never expected|the crazy part|this changed everything|nobody talks about|"
    r"the truth is|the real reason|let me explain|this is insane|biggest mistake|"
    r"most people don'?t|stop doing|don'?t ever|imagine if|why does|how did|"
    r"wait until|secret to)\b",
    re.I,
)
_THRILL_SUSPENSE_RE = re.compile(
    r"\b(suddenly|unexpectedly|seconds left|at the last second|almost lost|"
    r"nearly died|heart (?:was )?pounding|on the edge|couldn'?t escape|danger|"
    r"crisis|disaster|emergency|terrifying|breathless|chilling|intense|countdown|"
    r"before it was too late|everything went wrong|locked in|trapped|broke out)\b",
    re.I,
)
_SURPRISE_RE = re.compile(
    r"\b(plot twist|turns out|revealed|discovered|secretly|never knew|surprised|"
    r"shocked|shocking|jaw[- ]dropping|bombshell|unbelievable|mind[- ]blown|"
    r"weirdly|strangely|twist|myth|wrong about|actually happened|out of nowhere)\b",
    re.I,
)
_FUNNY_RE = re.compile(
    r"\b(lol|lmao|haha|rofl|funny|hilarious|joke|punchline|comedy|laugh|laughing|"
    r"ridiculous|absurd|cringe|awkward|embarrassing|no way|are you kidding|"
    r"you'?re joking|what on earth)\b",
    re.I,
)
_EMOTIONAL_RE = re.compile(
    r"\b(love|hate|heartbreaking|devastating|inspiring|proud|grateful|tears|crying|"
    r"cried|overwhelmed|afraid|scared|struggled|painful|miracle|blessing|"
    r"passionate|desperate|furious|ecstatic|unforgettable|dream come true|forever)\b",
    re.I,
)
_POWERFUL_RE = re.compile(
    r"\b(remember this|the lesson is|you have to|never give up|truth|rule number|"
    r"framework|principle|mindset|changed my life|matters most|non-negotiable|"
    r"key takeaway|the difference between|that'?s why)\b",
    re.I,
)
_INFORMATIVE_RE = re.compile(
    r"\b(research shows|studies show|according to|data suggests|percent|"
    r"step \d|first|second|third|how to|tutorial|guide|strategy|method|reason why|"
    r"because|therefore|specifically|for example)\b",
    re.I,
)
_CONTRAST_RE = re.compile(
    r"\b(but|however|actually|instead|until|yet|although|except|despite|meanwhile)\b",
    re.I,
)
_GREETING_FILLER_RE = re.compile(
    r"^\s*(hey guys|hi everyone|hello everyone|welcome back|good morning|"
    r"what'?s up guys|before we start|subscribe to|hit the bell|like and subscribe)\b",
    re.I,
)
_DANGLING_START_RE = re.compile(
    r"^\s*(and then|so then|because of that|which means|and that'?s why|but anyway|"
    r"yeah so|or maybe)\b",
    re.I,
)
_ABBREVIATION_RE = re.compile(r"(?:\b(?:dr|mr|mrs|ms|prof|sr|jr|vs|e\.g|i\.e)\.|\b[A-Z]\.)$", re.I)
_TRAILING_INCOMPLETE_RE = re.compile(
    r"\b(and|but|so|because|or|if|when|while|although|though|that|which|with|to|of)\s*$",
    re.I,
)


def _load_audio_energy_envelope(audio_path: Optional[str]) -> Tuple[np.ndarray, float]:
    """Compute 0.5-second RMS energy envelope from WAV for emphasis contrast detection."""
    if audio_path:
        try:
            with wave.open(audio_path, "rb") as wav:
                if wav.getsampwidth() == 2:
                    channels = wav.getnchannels()
                    hop = max(1, int(wav.getframerate() * 0.5))
                    rms = []
                    # Whole RMS bins preserve the same samples and reductions at each block boundary.
                    while block := wav.readframes(64 * hop):
                        pcm = np.frombuffer(block, dtype=np.int16).astype(np.float32) / 32768.0
                        if channels > 1:
                            pcm = pcm.reshape(-1, channels).mean(axis=1)
                        n_bins = len(pcm) // hop
                        if n_bins:
                            samples = pcm[: n_bins * hop].reshape(n_bins, hop)
                            rms.append(np.sqrt(np.mean(samples ** 2, axis=1)))
                    if rms:
                        envelope = np.concatenate(rms)
                        if len(envelope) >= 2:
                            return envelope, 0.5
        except (OSError, EOFError, ValueError, wave.Error):
            pass
    return np.array([], dtype=np.float32), 0.5


def _window_energy_dynamics(
    rms: np.ndarray, hop_sec: float, global_med: float, start: float, end: float
) -> float:
    """Score vocal/audio dynamic lift inside [start, end] (clamped 0-2 bonus)."""
    if len(rms) < 4:
        return 1.0
    i0 = max(0, int(start / hop_sec))
    i1 = min(len(rms), int(end / hop_sec) + 1)
    seg_rms = rms[i0:i1]
    if len(seg_rms) < 3:
        return 1.0
    peak_ratio = float(np.percentile(seg_rms, 90)) / global_med
    contrast = float(np.std(seg_rms)) / (float(np.mean(seg_rms)) + 1e-5)
    return min(2.0, max(0.2, 0.6 * min(peak_ratio, 2.5) + 1.2 * min(contrast, 1.0)))


def _ends_sentence(text: str) -> bool:
    ending = text.rstrip(" \"'”’»)]}")
    return (
        ending.endswith((".", "!", "?", "。", "！", "？", "।", "॥"))
        and not ending.endswith("...")
        and not _ABBREVIATION_RE.search(ending)
    )


def _merge_to_sentences(segments: List[Dict]) -> List[Dict]:
    """Build timed sentences from speech fragments, using word times when available."""
    fragments: List[Dict] = []
    for segment in segments:
        text = " ".join((segment.get("text") or "").split())
        if not text:
            continue
        words = segment.get("words") or []
        tokens = [str(word.get("word") or "").strip() for word in words]
        if not words or " ".join(tokens) != text:
            fragments.append({
                "start": segment["start"], "end": segment["end"], "text": text,
                "speaker": segment.get("speaker"), "speaker_turn": segment.get("speaker_turn"),
            })
            continue

        first = 0
        for index, token in enumerate(tokens):
            speaker = words[first].get("speaker") or segment.get("speaker")
            next_speaker = words[index + 1].get("speaker") if index + 1 < len(words) else None
            turn = bool(speaker and next_speaker and speaker != next_speaker)
            if index == len(tokens) - 1 or _ends_sentence(token) or turn:
                fragments.append({
                    "start": segment["start"] if first == 0 else words[first]["start"],
                    "end": segment["end"] if index == len(tokens) - 1 else words[index]["end"],
                    "text": " ".join(tokens[first : index + 1]),
                    "speaker": speaker,
                    "speaker_turn": segment.get("speaker_turn") if first == 0 else None,
                })
                first = index + 1

    fragments.sort(key=lambda fragment: fragment["start"])
    sentences: List[Dict] = []
    parts: List[str] = []
    start = end = 0.0
    speaker = None
    for index, fragment in enumerate(fragments):
        text = fragment["text"]
        if not parts:
            start, end = fragment["start"], fragment["end"]
            speaker = fragment.get("speaker")
        else:
            end = max(end, fragment["end"])
        parts.append(text)

        last = index + 1 == len(fragments)
        following = fragments[index + 1] if not last else {}
        pause = not last and following["start"] - end >= 1.1
        turn = following.get("speaker_turn") or (
            speaker and following.get("speaker") and following["speaker"] != speaker
        )
        dangling = _TRAILING_INCOMPLETE_RE.search(text.rstrip(".,!?"))
        if last or _ends_sentence(text) or ((pause or turn) and not dangling):
            sentences.append({"start": start, "end": end, "text": " ".join(parts), "speaker": speaker})
            parts = []

    return sentences


def _score_window(
    sentences: List[Dict],
    duration: float,
    rms_env: np.ndarray,
    hop_sec: float,
    global_med: float,
) -> Dict[str, Any]:
    """Score a context window across all 6 engagement criteria (0-10) -> 0-100 score."""
    text = " ".join(s["text"] for s in sentences).strip()
    opening = sentences[0]["text"]
    ending = sentences[-1]["text"]
    mid_idx = max(1, len(sentences) // 2)
    setup_text = " ".join(s["text"] for s in sentences[:mid_idx])
    payoff_text = " ".join(s["text"] for s in sentences[mid_idx:]) if len(sentences) > 1 else opening

    words = text.split()
    word_count = len(words)
    wps = word_count / max(duration, 1.0)

    # Signal counts via whole-word/phrase regexes
    hook_open_hits = len(_HOOK_RE.findall(opening)) + opening.count("?") + opening.count("!")
    hook_body_hits = len(_HOOK_RE.findall(text))
    thrill_hits = len(_THRILL_SUSPENSE_RE.findall(text))
    surprise_hits = len(_SURPRISE_RE.findall(text))
    funny_hits = len(_FUNNY_RE.findall(text))
    emotional_hits = len(_EMOTIONAL_RE.findall(text))
    powerful_hits = len(_POWERFUL_RE.findall(text))
    info_hits = len(_INFORMATIVE_RE.findall(text)) + len(re.findall(r"\b\d+(?:\.\d+)?%?\b", text))
    contrast_hits = len(_CONTRAST_RE.findall(text))
    payoff_surprise = len(_SURPRISE_RE.findall(payoff_text)) + len(_CONTRAST_RE.findall(payoff_text))

    is_greeting_start = bool(_GREETING_FILLER_RE.match(opening))
    is_dangling_start = bool(_DANGLING_START_RE.match(opening))
    is_dangling_end = bool(_TRAILING_INCOMPLETE_RE.search(ending.rstrip(".,!?")))
    ends_punct = ending.rstrip().endswith((".", "!", "?", "\"", "”"))

    # 1. Hook Strength (0-10)
    hook = 3.2 + hook_open_hits * 2.2 + min(2.0, hook_body_hits * 0.8) + min(1.5, text.count("?") * 0.8)
    if is_greeting_start:
        hook -= 2.4
    if is_dangling_start:
        hook -= 1.8
    hook = max(1.0, min(10.0, hook))

    # 2. Emotional Intensity (0-10)
    energy_lift = _window_energy_dynamics(rms_env, hop_sec, global_med, sentences[0]["start"], sentences[-1]["end"])
    emotional = 2.8 + emotional_hits * 2.0 + thrill_hits * 1.4 + min(2.0, text.count("!") * 1.0) + (energy_lift - 0.8)
    emotional = max(1.0, min(10.0, emotional))

    # 3. Curiosity & Suspense Arc (0-10)
    has_arc = len(sentences) >= 2 and (contrast_hits >= 1 or payoff_surprise >= 1 or setup_text.count("?") >= 1)
    curiosity = 2.6 + thrill_hits * 1.8 + surprise_hits * 1.7 + contrast_hits * 0.9 + (1.6 if has_arc else 0.0)
    curiosity = max(1.0, min(10.0, curiosity))

    # 4. Story Completeness & Context Preservation (0-10)
    completeness = 4.5
    if ends_punct:
        completeness += 2.2
    if not is_dangling_start:
        completeness += 1.4
    if not is_dangling_end:
        completeness += 1.2
    if len(sentences) >= 2 and 12.0 <= duration <= 58.0:
        completeness += 0.7
    completeness = max(1.0, min(10.0, completeness))

    # 5. Visual / Delivery Engagement (0-10) (vocal pace + dynamic energy lift)
    pace_score = 7.8 if 1.8 <= wps <= 3.4 else (6.0 if 1.0 <= wps <= 4.0 else 4.2)
    visual_engagement = max(2.0, min(10.0, pace_score + (energy_lift - 1.0) * 1.6))

    # 6. Shareability Potential (0-10)
    shareability = 3.0 + funny_hits * 2.2 + powerful_hits * 2.0 + surprise_hits * 1.5 + info_hits * 1.1 + (1.0 if has_arc else 0.0)
    shareability = max(1.0, min(10.0, shareability))

    # Local ranking signal. This is not calibrated to real viewer behavior.
    weighted_10 = (
        hook * 0.22
        + emotional * 0.18
        + curiosity * 0.18
        + completeness * 0.18
        + visual_engagement * 0.10
        + shareability * 0.14
    )
    engagement = max(25.0, min(97.0, round(weighted_10 * 9.8 + 4.0, 1)))

    # Dominant category
    category_weights = {
        "hook": hook_open_hits * 3.0 + (1.2 if "?" in opening else 0.0),
        "thrilling": thrill_hits * 3.2 + (energy_lift if energy_lift > 1.3 else 0.0),
        "surprising": surprise_hits * 3.2 + payoff_surprise * 1.2,
        "funny": funny_hits * 3.6,
        "emotional": emotional_hits * 3.0,
        "powerful": powerful_hits * 3.0,
        "informative": info_hits * 2.2 + 0.6,
    }
    category = max(category_weights, key=category_weights.get)

    # Human-readable selection reasoning
    reasons: List[str] = []
    if hook >= 6.5:
        reasons.append("attention-grabbing opener")
    if thrill_hits >= 1 or curiosity >= 6.5:
        reasons.append("strong suspense/curiosity progression")
    if payoff_surprise >= 1 and len(sentences) >= 2:
        reasons.append("clear setup-to-payoff contrast")
    if funny_hits >= 1:
        reasons.append("humorous contrast/punchline")
    if emotional_hits >= 1:
        reasons.append("high emotional stakes")
    if powerful_hits >= 1:
        reasons.append("memorable conviction statement")
    if info_hits >= 2:
        reasons.append("concrete, actionable takeaway")
    if ends_punct and not is_dangling_end:
        reasons.append("clean self-contained ending")
    if not reasons:
        reasons.append("well-paced conversational segment with complete context")

    reasoning = (
        f"Selected for {'; '.join(reasons[:3])}. "
        "(Local editorial estimate.)"
    )

    return {
        "engagement_score": engagement,
        "hook_strength": round(hook, 1),
        "emotional_intensity": round(emotional, 1),
        "curiosity": round(curiosity, 1),
        "story_completeness": round(completeness, 1),
        "visual_engagement": round(visual_engagement, 1),
        "shareability": round(shareability, 1),
        "surprise_factor": round(min(10.0, 2.0 + surprise_hits * 2.5 + payoff_surprise * 0.9), 1),
        "information_value": round(min(10.0, 2.5 + info_hits * 1.8), 1),
        "category": category,
        "reasoning": reasoning,
    }


def _build_clip_windows(
    sentences: List[Dict],
    min_duration: int,
    max_duration: int,
    audio_path: Optional[str] = None,
) -> List[Dict]:
    """Build context-preserving candidate windows using narrative sentence units."""
    if not sentences:
        return []

    rms_env, hop_sec = _load_audio_energy_envelope(audio_path)
    global_med = float(np.median(rms_env)) + 1e-5 if len(rms_env) else 1e-5
    total_span = sentences[-1]["end"] - sentences[0]["start"]
    effective_min = (
        min(min_duration, max(4, int(total_span * 0.75)))
        if total_span < min_duration
        else min_duration
    )

    candidates: List[Dict] = []
    for index, sentence in enumerate(sentences):
        if _GREETING_FILLER_RE.match(sentence["text"]) and index + 1 < len(sentences):
            continue
        first = index - 1 if index and _DANGLING_START_RE.match(sentence["text"]) else index
        start = sentences[first]["start"]
        next_length = effective_min
        stride = max(3.0, (max_duration - effective_min) / 3.0)
        for last in range(index, len(sentences)):
            end = sentences[last]["end"]
            length = end - start
            if length > max_duration:
                break
            if length < 3 or (length < next_length and last + 1 < len(sentences)):
                continue
            window = sentences[first : last + 1]
            candidates.append({
                "start_time": start, "end_time": end, "duration": length,
                "text": " ".join(part["text"] for part in window),
                "hook_quote": window[0]["text"],
                **_score_window(window, length, rms_env, hop_sec, global_med),
            })
            next_length = length + stride

    return candidates


def _build_duration_fallback_windows(duration, min_duration, max_duration, max_clips, scene_cuts):
    """Keep visual-only support. Prefer complete detected shots when available."""
    scene_edges = [0.0, *scene_cuts, duration]
    min_length = min(duration, min_duration)
    windows = []
    start = 0.0
    for edge in scene_edges[1:]:
        if min_length <= edge - start <= max_duration:
            windows.append((start, edge))
            start = edge
        elif edge - start > max_duration:
            start = edge
        if len(windows) >= max_clips:
            break

    if not windows:
        length = min(duration, max_duration, max(min_duration, 30))
        step = max(length, duration / max(1, max_clips))
        for index in range(max_clips):
            start = index * step
            if duration - start >= min_length:
                windows.append((start, min(duration, start + length)))

    return [
        {
            "start_time": start, "end_time": end, "title": f"Visual Highlight #{index}",
            "description": "Visual candidate from a source without timed speech.",
            "category": "informative", "engagement_score": 0.0,
            "reasoning": "Video-only selection. No spoken hook or retention estimate.",
        }
        for index, (start, end) in enumerate(windows, 1)
    ]


async def analyze_with_llm(
    segments: List[Dict],
    max_clips: int,
    min_duration: int,
    max_duration: int,
    *,
    scene_cuts=(),
) -> List[Dict]:
    """Use LLM (Gemini or OpenAI) across overlapping transcript chunks so no part of long videos is dropped."""
    if not (
        (settings.LLM_PROVIDER == "gemini" and settings.GOOGLE_API_KEY)
        or settings.OPENAI_API_KEY
    ):
        return []

    # Cover the complete recording. Include shared setup/payoff between chunks.
    chunks = []
    lines = []
    size = 0
    for index, sentence in enumerate(segments):
        speaker = f" [{sentence['speaker']}]" if sentence.get("speaker") else ""
        gap = sentence["start"] - segments[index - 1]["end"] if index else 0
        pause = f" [pause {gap:.1f}s]" if gap >= 0.65 else ""
        line = f"[{sentence['start']:.3f}s - {sentence['end']:.3f}s]{speaker}{pause} {sentence['text']}"
        lines.append((sentence["start"], sentence["end"], line))
        size += len(line) + 1
        if size >= 14000:
            chunks.append(lines)
            cutoff = sentence["end"] - max_duration
            overlap = []
            size = 0
            for entry in reversed(lines[-35:]):
                added = len(entry[2]) + 1
                if entry[1] < cutoff or size + added > 4000:
                    break
                overlap.append(entry)
                size += added
            lines = list(reversed(overlap))
    if lines and (not chunks or lines[-1] != chunks[-1][-1]):
        chunks.append(lines)

    per_chunk_max = max(2, max_clips)
    all_llm: List[Dict] = []

    async def _analyze_chunk(chunk: list) -> Optional[List[Dict]]:
        chunk_text = "\n".join(line for _, _, line in chunk)
        relevant_scenes = [time for time in scene_cuts if chunk[0][0] <= time <= chunk[-1][1]]
        prompt = f"""You are a senior short-form story editor and engagement analyst.
Analyze the ENTIRE conversation transcript below and find up to {per_chunk_max} genuinely compelling, self-contained moments for TikTok, Reels, and Shorts.

TRANSCRIPT (timestamps in seconds):
{chunk_text}

STRICT SELECTION RULES:
- Duration MUST be between {min_duration} and {max_duration} seconds.
- Use the start of the first transcript line and the end of the last transcript line. Do not invent a timestamp inside a line.
- Include the full question and answer, explanation and example, or setup and payoff. Start early enough to establish who or what is being discussed. Keep a follow-up sentence when it finishes the speaker's point.
- A line like "let me give you an example" is setup. Include the actual example and what it demonstrates.
- Read the lines on both sides of a proposed cut. Reject a moment if the needed setup or conclusion is outside this excerpt or cannot fit within the duration limit.
- Look for surprise, humor, emotional reactions, debatable opinions, unusual facts, twists, strong storytelling, education, compelling answers, dramatic moments, and relatable experiences. Judge the meaning in context.
- Describe why the original opening catches attention by 3 seconds, creates curiosity by 5 seconds, sustains interest in the middle, and delivers a payoff. Consider why people might discuss or share it.
- Mark a dependent opener, missing context, or unfinished ending with "context_complete": false.
- Suggest a brief hook overlay only if supported by the excerpt. Quote the strongest spoken line verbatim, even if it occurs later. Do not invent dialogue or claim the quote was spoken first. Original dialogue stays in chronological order.
- Skip filler, greetings, and clips that stop before an answer, reveal, or conclusion. Ratings are editorial estimates, not audience statistics.

Respond ONLY with a valid JSON array:
[
  {{
    "start_time": <float seconds>,
    "end_time": <float seconds>,
    "title": "<concise catchy headline>",
    "category": "<thrilling|funny|emotional|surprising|informative|powerful|hook>",
    "context_complete": <true or false>,
    "hook_quote": "<verbatim line already in the selected transcript, or empty>",
    "hook_suggestion": "<optional short verbatim overlay, without quotation marks>",
    "keywords": ["<up to five important individual words spoken in this exact range>"],
    "editorial_ratings": {{
      "audience_interest": <0-10>, "context": <0-10>, "entertainment": <0-10>,
      "phases": {{"first_3_seconds": <0-10>, "first_5_seconds": <0-10>, "middle": <0-10>, "ending": <0-10>}}
    }},
    "hook_strength": <0-10>,
    "emotional_intensity": <0-10>,
    "curiosity": <0-10>,
    "story_completeness": <0-10>,
    "visual_engagement": <0-10>,
    "shareability": <0-10>,
    "reasoning": "<1-2 sentences explaining why the opener, context arc, and ending work>"
  }}
]"""
        provider = _call_gemini if settings.LLM_PROVIDER == "gemini" and settings.GOOGLE_API_KEY else _call_openai
        try:
            return await asyncio.wait_for(provider(prompt), timeout=settings.CLIP_AI_REQUEST_TIMEOUT_SECONDS)
        except Exception as error:
            response = getattr(error, "response", None)
            status = f" (HTTP {response.status_code})" if response is not None else ""
            logger.warning("LLM chunk analysis failed: %s%s", type(error).__name__, status)
            return None

    # Schedule the next chapter as soon as a worker is free.
    pending = iter(enumerate(chunks))
    results_by_chapter = {}
    failed = False

    async def worker():
        nonlocal failed
        while not failed:
            item = next(pending, None)
            if item is None:
                return
            index, chapter = item
            results = await _analyze_chunk(chapter)
            if results is None:
                failed = True
                return
            results_by_chapter[index] = results

    await asyncio.gather(*(worker() for _ in range(min(4, len(chunks)))))
    if failed:
        return []
    for index in sorted(results_by_chapter):
        all_llm.extend(results_by_chapter[index])

    return all_llm


def _parse_candidate_response(text):
    """Read a JSON array even when the provider wraps it in a Markdown fence."""
    decoder = json.JSONDecoder()
    for marker in re.finditer(r"\[", text or ""):
        try:
            result, _ = decoder.raw_decode(text, marker.start())
        except json.JSONDecodeError:
            continue
        if isinstance(result, list) and all(isinstance(item, dict) and "start_time" in item for item in result):
            return result
    return []


async def _call_gemini(prompt: str) -> List[Dict]:
    from datetime import datetime, timezone
    import httpx
    from app.core.gemini_usage import record_gemini_request
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.LLM_MODEL}:generateContent"
    async with httpx.AsyncClient(timeout=120) as client:
        requested_at = datetime.now(timezone.utc)
        resp = await client.post(
            url,
            params={"key": settings.GOOGLE_API_KEY},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.25, "maxOutputTokens": 4096},
            },
        )
        resp.raise_for_status()
        await asyncio.to_thread(record_gemini_request, settings.LLM_MODEL, requested_at)
        parts = resp.json()["candidates"][0]["content"]["parts"]
        text = "\n".join(part.get("text", "") for part in parts if not part.get("thought"))
        return _parse_candidate_response(text)


async def _call_openai(prompt: str) -> List[Dict]:
    import httpx
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
            json={
                "model": settings.LLM_MODEL if settings.LLM_PROVIDER == "openai" else "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.25,
                "max_tokens": 4096,
            },
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return _parse_candidate_response(text)


def _text_similarity(a: str, b: str) -> float:
    tok_a = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tok_b = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    if not tok_a or not tok_b:
        return 0.0
    return len(tok_a & tok_b) / len(tok_a | tok_b)


def _generate_title(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    words = cleaned.split()[:8]
    title = " ".join(words).rstrip(".,;:")
    if len(title) > 55:
        title = title[:52] + "..."
    return title or "Featured Moment"


def _deduplicate_candidates(candidates: List[Dict], min_gap: float = 2.0) -> List[Dict]:
    """Remove overlapping time ranges and semantically duplicate clips."""
    if not candidates:
        return []
    sorted_candidates = sorted(
        candidates, key=lambda x: x.get("engagement_score", 0), reverse=True
    )
    result: List[Dict] = []
    for c in sorted_candidates:
        overlaps_time = any(
            c["start_time"] < ex["end_time"] + min_gap
            and c["end_time"] > ex["start_time"] - min_gap
            for ex in result
        )
        if overlaps_time:
            continue
        similar_text = any(
            _text_similarity(c.get("transcript_excerpt", ""), ex.get("transcript_excerpt", "")) >= 0.55
            for ex in result
        )
        if similar_text:
            continue
        result.append(c)
    return result


async def analyze_transcript(
    transcript: Dict[str, Any],
    duration: float,
    min_duration: int = 15,
    max_duration: int = 60,
    max_clips: int = 5,
    categories: Optional[List[str]] = None,
    audio_path: Optional[str] = None,
    video_path: Optional[str] = None,
    *,
    pre_roll: float = 0.0,
    post_roll: float = 0.0,
    persist_analysis: bool = False,
    timing: Optional[Dict[str, Any]] = None,
    scene_task: Optional[asyncio.Task] = None,
) -> List[Dict]:
    """
    Identify, score (0-100 across 6 dimensions), and quality-filter top clip candidates.
    Also runs Step 5 pre-render candidate quality checks (openings, endings, completeness),
    with deterministic digest caching to prevent duplicate segment analysis.
    """
    segments = transcript.get("segments", [])
    sentences = _merge_to_sentences(segments)
    effective_duration = float(duration or max((sentence["end"] for sentence in sentences), default=0))

    sig_payload = json.dumps(
        {
            "version": 2,
            "sentences": sentences,
            "provider": settings.LLM_PROVIDER,
            "model": settings.LLM_MODEL,
            "enabled": bool(settings.GOOGLE_API_KEY or settings.OPENAI_API_KEY),
            "padding": [pre_roll, post_roll],
            "video": video_path or "",
            "dur": effective_duration,
            "min": min_duration,
            "max": max_duration,
            "n": max_clips,
            "cats": [getattr(c, "value", c) for c in (categories or [])],
            "audio": audio_path or "",
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    cache_key = hashlib.sha1(sig_payload.encode("utf-8", errors="ignore")).hexdigest()
    stored = transcript.setdefault("clip_analysis_cache", {}) if persist_analysis else {}
    cached = stored.get(cache_key, _ANALYSIS_CACHE.get(cache_key))
    if cached is not None:
        if timing is not None:
            timing.update(analysis_cache_hit=True, clip_selection_ms=0.0, boundary_validation_ms=0.0)
        return [dict(item) for item in cached]

    from app.services.clipping.quality_checker import validate_and_repair_candidates

    (speaker_segments, speaker_basis), scene_cuts = await asyncio.gather(
        asyncio.to_thread(identify_speakers, segments, audio_path),
        scene_task if scene_task is not None else asyncio.to_thread(sample_scene_cuts, video_path, effective_duration),
    )
    if speaker_basis:
        sentences = _merge_to_sentences(speaker_segments)
    boundary_options = dict(
        media_duration=effective_duration, pre_roll=pre_roll, post_roll=post_roll, scene_cuts=scene_cuts
    )
    boundary_ms = 0.0

    def repair(proposals):
        nonlocal boundary_ms
        started = time.perf_counter()
        try:
            return validate_and_repair_candidates(proposals, sentences, min_duration, max_duration, **boundary_options)
        finally:
            boundary_ms += (time.perf_counter() - started) * 1000

    llm_candidates = await analyze_with_llm(
        sentences, max_clips, min_duration, max_duration, scene_cuts=scene_cuts
    ) if sentences else []
    all_candidates: List[Dict] = []

    valid_cats = {"thrilling", "funny", "emotional", "surprising", "informative", "powerful", "hook"}

    if llm_candidates:
        for candidate in llm_candidates:
            if not isinstance(candidate, dict) or candidate.get("context_complete") is False:
                continue
            c = dict(candidate)
            try:
                start = float(c["start_time"])
                end = float(c["end_time"])
            except (KeyError, TypeError, ValueError):
                continue
            if not isfinite(start) or not isfinite(end) or end <= start:
                continue
            cat = str(c.get("category", "informative")).lower()
            if cat not in valid_cats:
                cat = "informative"
            c["start_time"] = start
            c["end_time"] = end
            c["category"] = cat
            c.setdefault("curiosity", 7.0)
            c.setdefault("story_completeness", 7.5)
            c.setdefault("visual_engagement", 6.5)
            c.setdefault("shareability", 7.0)
            c.setdefault("surprise_factor", c.get("curiosity", 6.5))
            c.setdefault("information_value", 6.5)
            c["description"] = c.get("reasoning") or "Contextual narrative pick analyzed across full transcript."
            c["reasoning"] = c.get("reasoning") or c["description"]
            all_candidates.append(c)

    all_candidates = repair(all_candidates)

    if len(all_candidates) < max_clips and sentences:
        heuristic_candidates = _build_clip_windows(
            sentences, min_duration, max_duration, audio_path=audio_path
        )
        reserves = repair(heuristic_candidates)
        for c in reserves:
            c["title"] = _generate_title(c["transcript_excerpt"])
            c["description"] = (
                f"{c.get('category', 'highlight').capitalize()} moment • "
                f"{round(c['duration'])}s complete arc • Engagement potential {c['engagement_score']}/100"
            )

        all_candidates.extend(reserves)

    if not sentences and effective_duration > 0:
        all_candidates = repair(
            _build_duration_fallback_windows(effective_duration, min_duration, max_duration, max_clips, scene_cuts)
        )

    selection_started = time.perf_counter()
    for candidate in all_candidates:
        if not isinstance(candidate.get("title"), str) or not candidate["title"].strip():
            candidate["title"] = _generate_title(candidate["transcript_excerpt"])
        if not isinstance(candidate.get("reasoning"), str):
            candidate["reasoning"] = ""
        if not isinstance(candidate.get("description"), str):
            candidate["description"] = candidate["reasoning"]
        apply_retention_rubric(candidate, scene_cuts=scene_cuts)
        candidate["editorial"]["speaker_evidence"] = speaker_basis
        if not sentences:
            candidate["editorial"].update(score_basis="visual_only", retention_phases={})
    all_candidates = _deduplicate_candidates(all_candidates)

    if categories:
        cat_values = [getattr(c, "value", c) for c in categories]
        filtered = [c for c in all_candidates if c.get("category") in cat_values]
        if filtered:
            all_candidates = filtered

    all_candidates.sort(key=lambda x: x.get("engagement_score", 0), reverse=True)
    top_results = all_candidates[:max_clips]
    if timing is not None:
        timing.update(
            analysis_cache_hit=False,
            boundary_validation_ms=round(boundary_ms, 1),
            clip_selection_ms=round((time.perf_counter() - selection_started) * 1000, 1),
        )
    if len(_ANALYSIS_CACHE) > 64:
        _ANALYSIS_CACHE.clear()
    # Local fallback during an API outage should not hide a recovered provider on retry.
    if not sentences or not (settings.GOOGLE_API_KEY or settings.OPENAI_API_KEY) or any(
        item["editorial"]["score_basis"] == "model_estimate" for item in top_results
    ):
        _ANALYSIS_CACHE[cache_key] = [dict(item) for item in top_results]
        if persist_analysis and top_results:
            stored[cache_key] = _ANALYSIS_CACHE[cache_key]
            if len(stored) > 4:
                del stored[next(iter(stored))]
    return top_results
