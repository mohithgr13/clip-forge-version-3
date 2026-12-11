"""Chunk-parallel Whisper transcription with word timing and language routing.

VOD jobs merge all chunks for full-context analysis. Live callers can consume
partial transcripts. Both use a shared native inference pool and chunk checkpoints.
"""
import asyncio
import concurrent.futures
import json
import logging
import os
import re
import threading
import unicodedata
import urllib.parse
import urllib.request
import wave
from functools import lru_cache
from math import gcd
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
import numpy as np
from app.core.config import settings

# Avoid hf-xet CDN reconstruction errors and Windows symlink warnings on HF Hub
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

logger = logging.getLogger("clipforge.whisper")

_models: Dict[Tuple[str, int, int, str, str], Any] = {}
_pool_lock = threading.Lock()
_executor_lock = threading.Lock()
_decode_executors: Dict[int, concurrent.futures.ThreadPoolExecutor] = {}


def _decode_executor(workers: int) -> concurrent.futures.ThreadPoolExecutor:
    """Share the native decode budget between uploads, live windows, and the editor."""
    with _executor_lock:
        if workers not in _decode_executors:
            _decode_executors[workers] = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="clipforge-whisper"
            )
        return _decode_executors[workers]


_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


@lru_cache(maxsize=1)
def _windows_physical_cores() -> Optional[int]:
    from ctypes import byref, create_string_buffer, windll
    from ctypes.wintypes import DWORD
    from struct import unpack_from

    query = windll.kernel32.GetLogicalProcessorInformationEx
    length = DWORD()
    relation_processor_core = 0
    query(relation_processor_core, None, byref(length))
    if not length.value:
        return None
    buffer = create_string_buffer(length.value)
    if not query(relation_processor_core, buffer, byref(length)):
        return None

    offset = cores = 0
    while offset + 8 <= length.value:
        relation, size = unpack_from("<II", buffer, offset)
        if relation != relation_processor_core or size < 8 or offset + size > length.value:
            return None
        offset += size
        cores += 1
    return cores if offset == length.value and cores else None


def _resolve_worker_topology() -> Tuple[int, int]:
    """Return (num_workers, threads_per_worker) tuned safely to host CPU cores."""
    cpu_count = os.cpu_count() or 2
    cfg_w = int(getattr(settings, "TRANSCRIPTION_WORKERS", 0) or 0)
    if cfg_w > 0:
        workers = min(4, max(1, cfg_w))
    elif cpu_count >= 8:
        workers = min(4, max(2, cpu_count // 3))
    elif cpu_count >= 4:
        workers = 2
    else:
        workers = 1
    thread_budget = cpu_count
    if os.name == "nt" and settings.WHISPER_DEVICE == "cpu" and cfg_w == 0 and cpu_count == 4:
        # Two physical cores handled two single-threaded decoders faster than using
        # the sibling hardware threads. Keep other CPU and explicit settings intact.
        try:
            if _windows_physical_cores() == 2:
                thread_budget = 2
        except (AttributeError, OSError):
            pass
    return workers, max(1, thread_budget // workers)


def _acquire_whisper_model(model_size: Optional[str] = None, threads_per_worker: int = 2, workers: int = 1):
    """Share weights across native Whisper workers without changing the decode settings."""
    size = model_size or settings.WHISPER_MODEL_SIZE
    device, compute = settings.WHISPER_DEVICE, settings.WHISPER_COMPUTE_TYPE
    key = (size, threads_per_worker, workers, device, compute)
    existing = _models.get(key)
    if existing is not None:
        return existing
    with _pool_lock:
        if key not in _models:
            from faster_whisper import WhisperModel
            kwargs = dict(device=device, compute_type=compute, cpu_threads=threads_per_worker, num_workers=workers)
            try:
                model = WhisperModel(size, **kwargs, local_files_only=True)
            except Exception:
                model = WhisperModel(size, **kwargs)
            _models[key] = model
        return _models[key]


def _acquire_scout_model(threads_per_worker: int, workers: int):
    """Fast acoustic language scout model (base by default, falling back to primary model)."""
    size = settings.WHISPER_SCOUT_MODEL
    if not size or size == "auto":
        size = "base"
    try:
        return _acquire_whisper_model(size, threads_per_worker, workers)
    except Exception:
        return _acquire_whisper_model(None, threads_per_worker, workers)


def _normalize_chunk_rms(slice_arr: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    """Apply sliding 2s RMS loudness leveling before VAD/ASR so quiet and loud speakers are both heard."""
    if len(slice_arr) < 160:
        return slice_arr
    win = 32000  # 2.0s @ 16kHz
    out = slice_arr.astype(np.float32, copy=True)
    for start in range(0, len(out), win):
        seg = out[start : start + win]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.004:
            continue
        if rms < target_rms:
            gain = min(6.0, target_rms / rms)
        elif rms > 0.22:
            gain = 0.16 / rms
        else:
            gain = 1.0
        if abs(gain - 1.0) > 0.05:
            pk = float(np.max(np.abs(seg)))
            if pk * gain > 0.90:
                gain = 0.90 / max(pk, 1e-6)
            out[start : start + win] = seg * gain
    return out


def _load_wav_float32(wav_path: str) -> np.ndarray:
    """Read PCM in blocks so long inputs do not allocate a second full WAVE buffer."""
    with wave.open(wav_path, "rb") as reader:
        rate = reader.getframerate()
        channels = reader.getnchannels()
        if reader.getsampwidth() != 2:
            raise RuntimeError(f"Unsupported WAV sample width: {reader.getsampwidth() * 8}-bit")
        audio = np.empty(reader.getnframes(), dtype=np.float32)
        offset = 0
        while block := reader.readframes(16000 * 20):
            pcm = np.frombuffer(block, dtype="<i2")
            count = len(pcm) // channels
            if not count:
                break
            normalized = pcm[:count * channels].astype(np.float32) / 32768.0
            audio[offset : offset + count] = normalized.reshape(count, channels).mean(axis=1) if channels > 1 else normalized
            offset += count
    audio = audio[:offset]
    if rate != 16000 and len(audio) > 0:
        from scipy.signal import resample_poly
        divisor = gcd(16000, rate)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
    return audio


_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0370-\u03ff\u0400-\u052f\u0590-\u08ff\u0900-\u1fff\u2e80-\ua4cf\uac00-\ud7af\uf900-\ufaff]+"
)
_LANG_NAME_ALIASES = {
    "english": "en",
    "eng": "en",
    "hindi": "hi",
    "hin": "hi",
    "kannada": "kn",
    "kan": "kn",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "portuguese": "pt",
    "japanese": "ja",
    "korean": "ko",
    "arabic": "ar",
    "tamil": "ta",
    "telugu": "te",
    "malayalam": "ml",
    "marathi": "mr",
    "urdu": "ur",
}


def normalize_subtitle_language(lang: Optional[str]) -> str:
    """Normalize user/config subtitle language cleanly, defaulting strictly to English ('en')."""
    raw = str(lang or "").strip().lower()
    if not raw or raw in ("auto", "default", "english", "eng", "en-orig", "en_us", "en-us", "en-gb"):
        return "en"
    if raw in ("original", "source", "spoken"):
        return "original"
    base = raw.replace("_", "-").split("-")[0]
    if base in _LANG_NAME_ALIASES:
        return _LANG_NAME_ALIASES[base]
    if 2 <= len(base) <= 3 and base.isalpha():
        return base
    return "en"


def _strip_mixed_script_for_english(text: str) -> str:
    """Keep pure Latin/English tokens so an English track never mixes Arabic/CJK/Indic hallucinations."""
    if not text:
        return ""
    cleaned = _NON_LATIN_SCRIPT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _clean_transcript_token(text: str, target_language: str = "en") -> str:
    text = _ZERO_WIDTH_RE.sub("", text or "").replace("\ufffd", "")
    if normalize_subtitle_language(target_language) == "en":
        text = _strip_mixed_script_for_english(text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"([,;?!:])(?=[A-Za-z])", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def _has_speech_chars(text: str, target_language: str = "en") -> bool:
    is_en = normalize_subtitle_language(target_language) == "en"
    for ch in text:
        if is_en:
            if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9") or ("\u00c0" <= ch <= "\u024f"):
                return True
        else:
            cat = unicodedata.category(ch)
            if cat and cat[0] in ("L", "N"):
                return True
    return False


def _normalize_word_timings(
    raw_words: Optional[List[Any]],
    seg_start: float,
    seg_end: float,
    offset_sec: float = 0.0,
    target_language: str = "en",
) -> List[Dict[str, Any]]:
    if not raw_words:
        return []
    cleaned: List[Dict[str, Any]] = []
    cursor = float(seg_start)
    for w in raw_words:
        token = _clean_transcript_token(getattr(w, "word", "") or "", target_language=target_language)
        if not token:
            continue
        if not _has_speech_chars(token, target_language=target_language):
            if cleaned and token in (".", ",", "!", "?", ";", ":"):
                cleaned[-1]["word"] = f"{cleaned[-1]['word']}{token}"
            continue
        ws = max(cursor, float(getattr(w, "start", 0.0)) + offset_sec)
        we = max(ws + 0.05, float(getattr(w, "end", 0.0)) + offset_sec)
        prob = round(float(getattr(w, "probability", 1.0) or 1.0), 3)
        cleaned.append({
            "word": token,
            "start": round(ws, 3),
            "end": round(we, 3),
            "probability": prob,
        })
        cursor = we

    if cleaned and cleaned[-1]["end"] > seg_end + 0.35:
        w0 = cleaned[0]["start"]
        raw_span = max(0.25, cleaned[-1]["end"] - w0)
        cap_span = max(0.25, (seg_end + 0.20) - w0)
        scale = min(1.0, cap_span / raw_span)
        cur = w0
        for item in cleaned:
            ws = max(cur, w0 + (item["start"] - w0) * scale)
            we = max(ws + 0.04, w0 + (item["end"] - w0) * scale)
            item["start"] = round(ws, 3)
            item["end"] = round(we, 3)
            cur = we
    return cleaned


def _polish_english_sentence(text: str) -> str:
    """Ensure natural English sentence capitalization and spacing without altering acronyms/proper nouns."""
    t = re.sub(r"\s+([.,!?;:])", r"\1", text or "")
    t = re.sub(r"([,;?!:])(?=[A-Za-z])", r"\1 ", t)
    t = re.sub(r"\.{2,}", "...", t)
    t = re.sub(r",,+", ",", t)
    t = re.sub(r"\s+", " ", t).strip()
    if t and t[0].islower() and (len(t) == 1 or not t[1].isupper()):
        t = t[0].upper() + t[1:]
    return t


def _collect_chunk_segments(
    segments_gen,
    offset_sec: float = 0.0,
    target_language: str = "en",
    source_language: Optional[str] = None,
) -> List[Dict[str, Any]]:
    segments: List[Dict[str, Any]] = []
    prev_end = offset_sec
    is_en_target = normalize_subtitle_language(target_language) == "en"

    for seg in segments_gen:
        text_clean = _clean_transcript_token(getattr(seg, "text", "") or "", target_language=target_language)
        if not text_clean or not _has_speech_chars(text_clean, target_language=target_language):
            continue

        avg_lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        if no_speech > 0.84 and avg_lp < -1.75:
            continue

        s_raw = max(offset_sec, float(seg.start) + offset_sec)
        e_raw = max(s_raw + 0.15, float(seg.end) + offset_sec)
        words = _normalize_word_timings(
            getattr(seg, "words", None),
            s_raw,
            e_raw,
            offset_sec=offset_sec,
            target_language=target_language,
        )
        if len(words) >= 6 and len({w["word"].strip(".,!?;:\"'").lower() for w in words}) <= 2 and avg_lp < -0.5:
            continue

        if words:
            s_t = max(prev_end, words[0]["start"])
            e_t = max(s_t + 0.15, words[-1]["end"])
            for wi, wd in enumerate(words):
                ws = max(prev_end if wi == 0 else words[wi - 1]["end"], wd["start"])
                we = max(ws + 0.04, wd["end"])
                wd["start"] = round(ws, 3)
                wd["end"] = round(we, 3)
            if is_en_target and words[0]["word"] and words[0]["word"][0].islower():
                w0 = words[0]["word"]
                if len(w0) == 1 or not w0[1].isupper():
                    words[0]["word"] = w0[0].upper() + w0[1:]
            text_clean = " ".join(w["word"] for w in words).strip() or text_clean
        else:
            s_t = max(prev_end, s_raw)
            e_t = max(s_t + 0.15, e_raw)

        if is_en_target:
            text_clean = _polish_english_sentence(text_clean)

        if segments and text_clean.lower() == segments[-1]["text"].lower() and (s_t - segments[-1]["end"]) < 0.6:
            continue

        segments.append({
            "start": round(s_t, 3),
            "end": round(e_t, 3),
            "text": text_clean,
            "source_language": source_language or target_language,
            "confidence": round(avg_lp, 3),
            "words": words,
        })
        prev_end = round(e_t, 3)

    return segments


def _detect_slice_language_safe(scout_model: Any, slice_arr: np.ndarray) -> Tuple[str, float, float]:
    """Return (lang_code, top_prob, english_prob) on RMS-normalized voiced speech slice."""
    norm = _normalize_chunk_rms(slice_arr)
    if len(norm) < 1600 or float(np.max(np.abs(norm))) < 1e-4:
        return "en", 0.0, 1.0
    lang_code, lang_prob, all_probs = scout_model.detect_language(norm)
    raw_code = str(lang_code or "en").strip().lower().split("-")[0]
    code = raw_code if (raw_code and raw_code.isalpha() and 2 <= len(raw_code) <= 3) else "en"
    en_prob = 0.0
    for c, p in (all_probs or []):
        if str(c).strip().lower().split("-")[0] == "en":
            en_prob = float(p or 0.0)
            break
    return code, float(lang_prob or 0.0), en_prob


def detect_spoken_language(
    model: Any,
    audio_data: np.ndarray,
    total_duration: float,
) -> Tuple[str, float]:
    """Detect the primary spoken language across active voiced speech windows (never uses OS locale)."""
    sr = 16000
    if len(audio_data) < sr:
        return "en", 1.0

    win_sec = total_duration if total_duration <= 18.0 else min(15.0, max(6.0, total_duration * 0.5))
    win_samples = int(win_sec * sr)
    n_samples = len(audio_data)

    candidates: List[Tuple[float, int]] = []
    n_secs = max(1, int(total_duration))
    skip_start = 2 if total_duration > 25.0 else 0
    step = max(12, int(total_duration // 6))
    # Language selection only scores these anchor windows. Their RMS is identical
    # without computing a separate per-second envelope for the rest of the file.
    for anchor in range(skip_start, max(skip_start + 1, n_secs - int(win_sec) + 1), step):
        end_sec = min(n_secs, anchor + int(win_sec))
        energies = []
        for sec in range(anchor, end_sec):
            samples = audio_data[sec * sr : (sec + 1) * sr]
            energies.append(float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0)
        avg_r = sum(energies) / max(1, end_sec - anchor)
        if avg_r > 1e-4:
            candidates.append((avg_r, anchor * sr))

    if not candidates:
        candidates = [(1.0, 0)]

    selected_starts: List[int] = []
    for _, s_idx in sorted(candidates, key=lambda x: x[0], reverse=True):
        if all(abs(s_idx - prev) >= int(win_samples * 1.1) for prev in selected_starts):
            selected_starts.append(s_idx)
        if len(selected_starts) >= 3:
            break
    if not selected_starts:
        selected_starts = [0]

    votes: Dict[str, float] = {}
    for idx, s_idx in enumerate(selected_starts):
        e_idx = min(n_samples, s_idx + win_samples)
        slice_arr = audio_data[s_idx:e_idx]
        if len(slice_arr) < 1600 or float(np.max(np.abs(slice_arr))) < 1e-4:
            continue
        try:
            code, prob, _ = _detect_slice_language_safe(model, slice_arr)
            if prob <= 0.0:
                continue
            votes[code] = votes.get(code, 0.0) + max(0.05, prob)
            if idx == 0 and prob >= 0.90:
                logger.info("Detected primary spoken audio language=%s (prob=%.2f, fast lock)", code, prob)
                return code, prob
        except Exception:
            continue

    if not votes:
        return "en", 0.5
    best_lang, best_score = max(votes.items(), key=lambda kv: kv[1])
    total_score = sum(votes.values()) or 1.0
    conf = round(min(1.0, best_score / total_score), 3)
    logger.info("Detected primary spoken audio language=%s (consensus=%.2f, votes=%s)", best_lang, conf, votes)
    return best_lang, conf


def _detect_language(model_size, threads, workers, audio_data, duration):
    model = _acquire_whisper_model(model_size, threads, workers)
    return detect_spoken_language(model, audio_data, duration)


def detect_audio_language_from_file(audio_path: str) -> Tuple[str, float]:
    """Accurately detect primary spoken language directly from a WAV audio file using primary Whisper model."""
    try:
        audio_data = _load_wav_float32(audio_path)
        total_duration = len(audio_data) / 16000.0
        if len(audio_data) < 1600 or max(float(np.max(audio_data)), -float(np.min(audio_data))) < 1e-4:
            return "en", 1.0
        workers, tpw = _resolve_worker_topology()
        return _decode_executor(workers).submit(
            _detect_language, settings.WHISPER_MODEL_SIZE, tpw, workers, audio_data, total_duration
        ).result()
    except Exception as exc:
        logger.warning("Fast audio language check failed cleanly: %s", exc)
        return "en", 0.5


def _resolve_transcription_plan(
    model: Any,
    audio_data: np.ndarray,
    total_duration: float,
    target_language: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Determine exact Whisper (language, task) and post-translation strategy:
    - Default target ('en'): if speech is 'en', transcribe in English; if non-English,
      translate speech into English (`task="translate"`, `language=detected_lang`).
    - 'original': transcribe in the video's detected spoken language.
    - Explicit non-English target == detected spoken language: transcribe directly.
    - Explicit non-English target != detected spoken language: translate via English + LLM if available,
      falling back gracefully to clean English ('en') without mixing scripts.
    """
    req_target = normalize_subtitle_language(target_language or getattr(settings, "DEFAULT_SUBTITLE_LANGUAGE", "en"))
    detected_lang, detected_prob = detect_spoken_language(model, audio_data, total_duration)

    if req_target == "en":
        if detected_lang == "en":
            return {
                "requested_target": "en",
                "detected_language": "en",
                "detected_prob": detected_prob,
                "whisper_lang": "en",
                "whisper_task": "transcribe",
                "output_lang": "en",
                "post_translate_to": None,
            }
        return {
            "requested_target": "en",
            "detected_language": detected_lang,
            "detected_prob": detected_prob,
            "whisper_lang": detected_lang,
            "whisper_task": "translate",
            "output_lang": "en",
            "post_translate_to": None,
        }

    if req_target == "original" or req_target == detected_lang:
        return {
            "requested_target": req_target,
            "detected_language": detected_lang,
            "detected_prob": detected_prob,
            "whisper_lang": detected_lang,
            "whisper_task": "transcribe",
            "output_lang": detected_lang,
            "post_translate_to": None,
        }

    w_task = "transcribe" if detected_lang == "en" else "translate"
    return {
        "requested_target": req_target,
        "detected_language": detected_lang,
        "detected_prob": detected_prob,
        "whisper_lang": detected_lang,
        "whisper_task": w_task,
        "output_lang": req_target,
        "post_translate_to": req_target,
    }


def _translate_segments_via_llm(
    segments: List[Dict[str, Any]],
    target_language: str,
) -> Tuple[List[Dict[str, Any]], str]:
    """Translate transcript cue segments cleanly into target_language using configured OpenAI/Gemini key."""
    if not segments or target_language in ("en", "original"):
        return segments, "en"

    has_openai = bool(getattr(settings, "OPENAI_API_KEY", ""))
    has_gemini = bool(getattr(settings, "GOOGLE_API_KEY", ""))
    if not has_openai and not has_gemini:
        return segments, "en"

    try:
        batch_size = 25
        translated_all: List[Dict[str, Any]] = []
        for i in range(0, len(segments), batch_size):
            batch = segments[i : i + batch_size]
            items = [{"idx": j, "text": s["text"]} for j, s in enumerate(batch)]
            prompt = (
                f"Translate each subtitle line cleanly into ISO language code '{target_language}'. "
                f"Preserve punctuation, keep concise subtitle pacing, and return ONLY a JSON array "
                f"of objects matching {{\"idx\": number, \"text\": string}}:\n"
                + json.dumps(items, ensure_ascii=False)
            )
            raw_json = None
            if has_openai and (settings.LLM_PROVIDER == "openai" or not has_gemini):
                from openai import OpenAI
                client = OpenAI(api_key=settings.OPENAI_API_KEY)
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
                raw_json = resp.choices[0].message.content
            elif has_gemini:
                from datetime import datetime, timezone
                import google.generativeai as genai
                from app.core.gemini_usage import record_gemini_request
                genai.configure(api_key=settings.GOOGLE_API_KEY)
                model = settings.LLM_MODEL or "gemini-2.0-flash"
                gm = genai.GenerativeModel(model)
                requested_at = datetime.now(timezone.utc)
                resp = gm.generate_content(prompt)
                record_gemini_request(model, requested_at)
                raw_json = resp.text

            if not raw_json:
                return segments, "en"
            cleaned_raw = re.sub(r"^```(?:json)?|```$", "", raw_json.strip(), flags=re.MULTILINE).strip()
            parsed = json.loads(cleaned_raw)
            by_idx = {int(row["idx"]): str(row["text"]).strip() for row in parsed if "idx" in row and "text" in row}

            for j, seg in enumerate(batch):
                new_text = by_idx.get(j) or seg["text"]
                s_t = float(seg["start"])
                e_t = float(seg["end"])
                toks = new_text.split()
                new_words = []
                if toks:
                    dur = max(0.2, e_t - s_t)
                    total_c = max(1, sum(len(t) for t in toks))
                    cur = s_t
                    for k, tok in enumerate(toks):
                        we = e_t if k == len(toks) - 1 else min(e_t, cur + max(0.05, dur * (len(tok) / total_c)))
                        new_words.append({"word": tok, "start": round(cur, 3), "end": round(we, 3), "probability": 0.95})
                        cur = we
                translated_all.append({
                    **seg,
                    "text": new_text,
                    "words": new_words,
                })
        return translated_all, target_language
    except Exception:
        return segments, "en"


def _transcribe_audio_slice(
    model: Any,
    audio_slice: np.ndarray,
    offset_sec: float = 0.0,
    language: str = "en",
    task: str = "transcribe",
    target_language: str = "en",
) -> Tuple[List[Dict[str, Any]], str]:
    """Run deterministic Whisper transcription/translation with loudness normalization & VAD fallback."""
    if len(audio_slice) < 1600 or float(np.max(np.abs(audio_slice))) < 1e-4:
        return [], (language or "en")

    norm_slice = _normalize_chunk_rms(audio_slice)
    out_filter_lang = "en" if task == "translate" else normalize_subtitle_language(target_language or language)
    is_translate = (task == "translate")
    is_english_out = (out_filter_lang == "en")
    common_kwargs: Dict[str, Any] = dict(
        language=language or "en",
        task=task or "transcribe",
        beam_size=1,
        best_of=1,
        temperature=0.0,
        word_timestamps=True,
        condition_on_previous_text=False,
        no_speech_threshold=0.76 if is_translate else 0.68,
        log_prob_threshold=-1.8 if is_translate else -1.5,
        compression_ratio_threshold=2.4,
        repetition_penalty=1.05 if is_english_out else 1.08,
    )
    if is_english_out:
        common_kwargs["no_repeat_ngram_size"] = 3

    def _run_decode(use_vad: bool) -> Tuple[List[Dict[str, Any]], str]:
        kw = dict(common_kwargs)
        if use_vad:
            kw["vad_filter"] = True
            kw["vad_parameters"] = dict(min_silence_duration_ms=420, speech_pad_ms=260, threshold=0.35)
        else:
            kw["vad_filter"] = False
        try:
            segments_gen, info = model.transcribe(norm_slice, **kw)
            segs = _collect_chunk_segments(
                segments_gen,
                offset_sec=offset_sec,
                target_language=out_filter_lang,
                source_language=language,
            )
            return segs, (getattr(info, "language", language) or language or "en")
        except TypeError:
            for opt_k in ("hallucination_silence_threshold", "repetition_penalty", "no_repeat_ngram_size"):
                kw.pop(opt_k, None)
            if use_vad:
                kw["vad_parameters"] = dict(min_silence_duration_ms=420, speech_pad_ms=260)
            segments_gen, info = model.transcribe(norm_slice, **kw)
            segs = _collect_chunk_segments(
                segments_gen,
                offset_sec=offset_sec,
                target_language=out_filter_lang,
                source_language=language,
            )
            return segs, (getattr(info, "language", language) or language or "en")

    try:
        segs, out_lang = _run_decode(use_vad=True)
        # If VAD returned 0 segments on a slice that clearly contains speech energy, retry without VAD!
        if not segs and float(np.sqrt(np.mean(norm_slice * norm_slice))) >= 0.008:
            segs_nv, out_lang_nv = _run_decode(use_vad=False)
            if segs_nv:
                return segs_nv, out_lang_nv
        return segs, out_lang
    except ValueError as vad_err:
        if "concatenate" in str(vad_err).lower():
            return _run_decode(use_vad=False)
        raise


def _find_silence_split_sample(slice_arr: np.ndarray, min_frac: float = 0.35, max_frac: float = 0.65) -> int:
    """Locate the lowest-RMS speech pause frame near midpoint to avoid cutting mid-word."""
    sr = 16000
    n = len(slice_arr)
    win = int(0.25 * sr)
    lo = max(win, int(n * min_frac))
    hi = min(n - win, int(n * max_frac))
    if hi <= lo:
        return n // 2
    best_pos = n // 2
    best_rms = float("inf")
    step = max(800, win // 2)
    for pos in range(lo, hi, step):
        seg = slice_arr[pos - (win // 2) : pos + (win // 2)]
        rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 1.0
        if rms < best_rms:
            best_rms = rms
            best_pos = pos
    return best_pos


def _transcribe_chunk_adaptive(
    model: Any,
    scout_model: Any,
    audio_slice: np.ndarray,
    offset_sec: float,
    plan: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Transcribe/translate a chunk cleanly with multi-speaker/mixed-language boundary detection:
    - Splits candidate mixed-language windows at natural silence pauses when two sub-windows
      switch spoken language with high confidence.
    - Prevents random low-confidence language flips by defaulting weak slices to primary detected language.
    """
    audio_slice = _normalize_chunk_rms(audio_slice)
    primary_lang = plan["whisper_lang"] or "en"
    req_target = plan.get("requested_target", "en")
    out_target = plan.get("output_lang", "en")
    chunk_dur = len(audio_slice) / 16000.0

    # Only run sub-window routing when default English or 'original' mode allows mixed speech turns
    if req_target not in ("en", "original") or chunk_dur < 12.0 or scout_model is None:
        task = "transcribe" if (req_target == "original" or primary_lang == out_target) else plan["whisper_task"]
        segs, lang = _transcribe_audio_slice(
            model, audio_slice, offset_sec=offset_sec, language=primary_lang, task=task, target_language=out_target
        )
        return segs, [lang]

    split_idx = _find_silence_split_sample(audio_slice)
    sub1 = audio_slice[:split_idx]
    sub2 = audio_slice[split_idx:]
    sub2_offset = offset_sec + (split_idx / 16000.0)

    def _pick_lang(arr: np.ndarray) -> str:
        rms = float(np.sqrt(np.mean(arr * arr))) if len(arr) else 0.0
        if rms < 0.004:
            return primary_lang
        c, p, en_p = _detect_slice_language_safe(scout_model, arr)
        if c == primary_lang and (c != "en" or en_p >= 0.85):
            return primary_lang
        # Confirm with primary Whisper model before committing pure 'en' transcribe vs non-English translate
        c_m, p_m, en_pm = _detect_slice_language_safe(model, arr)
        if c_m == "en" and en_pm >= 0.82:
            return "en"
        if c_m != "en":
            return c_m
        # If English sub-window may contain non-English mixed speech (en_pm < 0.82), route via translate!
        if req_target == "en" and primary_lang != "en":
            return primary_lang
        return c if c != "en" else "en"

    l1 = _pick_lang(sub1)
    l2 = _pick_lang(sub2)

    if l1 == l2:
        chosen_task = "transcribe" if (req_target == "original" or l1 == out_target) else "translate"
        segs, _ = _transcribe_audio_slice(
            model, audio_slice, offset_sec=offset_sec, language=l1, task=chosen_task, target_language=out_target
        )
        return segs, [l1]

    logger.info("Mixed-language turn detected at %.2fs: %s -> %s", sub2_offset, l1, l2)
    t1 = "transcribe" if (req_target == "original" or l1 == out_target) else "translate"
    t2 = "transcribe" if (req_target == "original" or l2 == out_target) else "translate"
    segs1, _ = _transcribe_audio_slice(model, sub1, offset_sec=offset_sec, language=l1, task=t1, target_language=out_target)
    segs2, _ = _transcribe_audio_slice(model, sub2, offset_sec=sub2_offset, language=l2, task=t2, target_language=out_target)
    combined = sorted([*segs1, *segs2], key=lambda s: (s["start"], s["end"]))
    return combined, [l1, l2]


def build_priority_chunks(
    audio_data: np.ndarray,
    chunk_seconds: int = 70,
    overlap_seconds: float = 2.0,
) -> List[Dict[str, Any]]:
    """Partition audio into overlapping chunks ranked by RMS dynamic energy + opening hook."""
    sr = 16000
    total_sec = len(audio_data) / float(sr)
    if total_sec <= 0.2:
        return []

    chunk_len = max(30, int(chunk_seconds))
    stride = max(20.0, float(chunk_len) - float(overlap_seconds))
    if total_sec <= chunk_len * 1.15:
        return [{
            "idx": 0,
            "start_sec": 0.0,
            "end_sec": round(total_sec, 3),
            "priority": 1.0,
            "is_hook": True,
        }]

    hop = sr // 2
    n_bins = max(1, len(audio_data) // hop)
    trimmed = audio_data[: n_bins * hop].reshape(n_bins, hop)
    rms = np.sqrt(np.einsum("ij,ij->i", trimmed, trimmed) / hop)
    med_rms = float(np.median(rms)) + 1e-5

    chunks: List[Dict[str, Any]] = []
    t = 0.0
    idx = 0
    while t < total_sec:
        end_t = min(total_sec, t + chunk_len)
        b0 = max(0, int(t * 2))
        b1 = min(len(rms), max(b0 + 1, int(end_t * 2)))
        seg_rms = rms[b0:b1]
        p90 = float(np.percentile(seg_rms, 90)) / med_rms
        contrast = float(np.std(seg_rms)) / (float(np.mean(seg_rms)) + 1e-5)
        speech_ratio = float(np.mean(seg_rms > med_rms * 0.25))
        hook_boost = 0.55 if idx == 0 else 0.0
        priority = round(p90 * 0.45 + contrast * 1.15 + speech_ratio * 0.8 + hook_boost, 4)
        chunks.append({
            "idx": idx,
            "start_sec": round(t, 3),
            "end_sec": round(end_t, 3),
            "priority": priority,
            "is_hook": idx == 0,
        })
        if end_t >= total_sec:
            break
        t += stride
        idx += 1

    return chunks


def order_chunks_stratified(chunks: List[Dict[str, Any]], max_clips: int) -> List[Dict[str, Any]]:
    """
    Order chunks so each wave samples diverse peak regions across the whole timeline
    (Opening, Early, Middle, Late) rather than clustering or stalling sequentially.
    """
    if len(chunks) <= 2:
        return sorted(chunks, key=lambda c: c["priority"], reverse=True)

    # Split timeline into S strata matching target clips (up to 6 strata), picking best from each round-robin
    num_strata = min(len(chunks), max(3, min(6, max_clips)))
    strata: List[List[Dict[str, Any]]] = [[] for _ in range(num_strata)]
    for i, ch in enumerate(chunks):
        s_idx = min(num_strata - 1, (i * num_strata) // len(chunks))
        strata[s_idx].append(ch)
    for bucket in strata:
        bucket.sort(key=lambda c: c["priority"], reverse=True)

    ordered: List[Dict[str, Any]] = []
    # Always prioritize Opening (stratum 0 top) paired with highest mid/late peak in Wave 1!
    round_num = 0
    while len(ordered) < len(chunks):
        tier: List[Dict[str, Any]] = []
        for s_idx in range(num_strata):
            if round_num < len(strata[s_idx]):
                tier.append(strata[s_idx][round_num])
        if not tier:
            break
        if round_num == 0 and len(tier) > 2:
            # Wave 1 gets Opening + Top Peak among middle/late strata
            first = tier[0]
            rest_sorted = sorted(tier[1:], key=lambda c: c["priority"], reverse=True)
            ordered.append(first)
            ordered.extend(rest_sorted)
        else:
            tier.sort(key=lambda c: c["priority"], reverse=True)
            ordered.extend(tier)
        round_num += 1
    return ordered


def merge_chunk_transcripts(
    chunk_results: Dict[int, List[Dict[str, Any]]],
    language: str = "en",
    detected_language: Optional[str] = None,
    *,
    preserve_text: bool = False,
) -> Dict[str, Any]:
    """Merge and deduplicate overlapping chunk transcripts chronologically with monotonic timing."""
    all_raw: List[Dict[str, Any]] = []
    for c_idx in sorted(chunk_results.keys()):
        all_raw.extend(chunk_results[c_idx])

    all_raw.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    merged: List[Dict[str, Any]] = []
    full_text_parts: List[str] = []
    target_lang = language or "en"

    for seg in all_raw:
        s_t = float(seg["start"])
        e_t = float(seg["end"])
        txt = _clean_transcript_token(seg.get("text", ""), target_language=target_lang)
        if not txt or not _has_speech_chars(txt, target_language=target_lang):
            continue

        if merged:
            prev = merged[-1]
            if s_t < float(prev["end"]) - 0.15:
                overlap_dur = float(prev["end"]) - s_t
                seg_dur = max(0.2, e_t - s_t)
                if txt.lower() == prev["text"].lower() or overlap_dur / seg_dur > 0.45:
                    continue
                s_t = float(prev["end"])
                if e_t <= s_t + 0.12:
                    continue

        words = []
        cursor = s_t
        for wd in seg.get("words") or []:
            w_tok = _clean_transcript_token(wd.get("word", ""), target_language=target_lang)
            if not w_tok:
                continue
            ws = max(cursor, float(wd["start"]))
            we = max(ws + 0.04, float(wd["end"]))
            if we <= e_t + 0.25:
                words.append({
                    "word": w_tok,
                    "start": round(ws, 3),
                    "end": round(we, 3),
                    "probability": wd.get("probability", 1.0),
                })
                cursor = we

        if words and (not preserve_text or s_t > float(seg["start"]) + 0.015):
            txt = " ".join(w["word"] for w in words).strip() or txt

        merged_item = {
            "start": round(s_t, 3),
            "end": round(max(s_t + 0.12, e_t), 3),
            "text": txt,
            "source_language": seg.get("source_language") or detected_language or target_lang,
            "confidence": seg.get("confidence", 0.0),
            "words": words,
        }
        merged.append(merged_item)
        full_text_parts.append(txt)

    seen_langs = []
    for seg in merged:
        sl = seg.get("source_language")
        if sl and sl not in seen_langs:
            seen_langs.append(sl)
    if not seen_langs and detected_language:
        seen_langs.append(detected_language)

    return {
        "language": target_lang,
        "detected_language": detected_language or (seen_langs[0] if seen_langs else target_lang),
        "detected_languages": seen_langs,
        "segments": merged,
        "full_text": " ".join(full_text_parts),
    }


def _chunk_cache_path(audio_path: str, plan: Dict[str, Any]) -> Path:
    p = Path(audio_path)
    out_l = plan.get("output_lang") or "en"
    w_task = plan.get("whisper_task") or "transcribe"
    w_lang = plan.get("whisper_lang") or "en"
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", p.stem)[:32] or "audio"
    return p.parent / f"transcript_chunks_v3_{stem}_{w_lang}_{w_task}_{out_l}.json"


def _load_chunk_cache(cache_path: Path, model_size: str, chunk_sec: int, plan: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    if not cache_path.exists():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if int(raw.get("cache_version") or 1) < 3:
            return {}
        if raw.get("model") != model_size or int(raw.get("chunk_sec") or 0) != int(chunk_sec):
            return {}
        if raw.get("whisper_task") != plan.get("whisper_task") or raw.get("whisper_lang") != plan.get("whisper_lang"):
            return {}
        return {int(k): v for k, v in (raw.get("chunks") or {}).items()}
    except Exception:
        return {}


def _save_chunk_cache(
    cache_path: Path, model_size: str, chunk_sec: int, chunks_map: Dict[int, List[Dict[str, Any]]], plan: Dict[str, Any]
) -> None:
    try:
        payload = {
            "cache_version": 3,
            "model": model_size,
            "chunk_sec": int(chunk_sec),
            "whisper_lang": plan.get("whisper_lang"),
            "whisper_task": plan.get("whisper_task"),
            "language": plan.get("output_lang"),
            "detected_language": plan.get("detected_language"),
            "chunks": {str(k): v for k, v in chunks_map.items()},
        }
        temp_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=cache_path.parent, suffix=".partial", delete=False
            ) as cache:
                temp_path = Path(cache.name)
                json.dump(payload, cache, ensure_ascii=False)
            temp_path.replace(cache_path)
        finally:
            if temp_path:
                temp_path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Could not checkpoint transcription", exc_info=True)


def _resolve_eff_chunk_size(total_duration: float) -> int:
    chunk_secs = int(getattr(settings, "WHISPER_CHUNK_SECONDS", 70) or 70)
    if total_duration >= 300.0:
        return chunk_secs
    if total_duration >= 80.0:
        return min(chunk_secs, max(40, int(total_duration // 2)))
    return chunk_secs


def _finalize_merged_transcript(
    chunk_results: Dict[int, List[Dict[str, Any]]],
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    whisper_out_lang = "en" if plan.get("whisper_task") == "translate" else plan.get("output_lang", "en")
    result = merge_chunk_transcripts(
        chunk_results,
        language=whisper_out_lang,
        detected_language=plan.get("detected_language"),
    )
    post_lang = plan.get("post_translate_to")
    if post_lang and result.get("segments"):
        new_segs, actual_lang = _translate_segments_via_llm(result["segments"], post_lang)
        result["segments"] = new_segs
        result["full_text"] = " ".join(s["text"] for s in new_segs)
        result["language"] = actual_lang
        if actual_lang != post_lang:
            result["requested_language"] = post_lang
            result["translation_fallback"] = True
    return result


def _make_plan(model_size, threads, workers, audio_data, duration, target_language):
    model = _acquire_whisper_model(model_size, threads, workers)
    return _resolve_transcription_plan(model, audio_data, duration, target_language)


def _decode_chunk(model_size, threads, workers, audio_data, chunk, plan):
    model = _acquire_whisper_model(model_size, threads, workers)
    start = max(0, int(chunk["start_sec"] * 16000))
    end = min(len(audio_data), int(chunk["end_sec"] * 16000))
    audio_slice = audio_data[start:end]
    scout = None
    if plan.get("requested_target", "en") in ("en", "original") and len(audio_slice) >= 12 * 16000:
        scout = _acquire_scout_model(threads, workers)
    segments, _ = _transcribe_chunk_adaptive(model, scout, audio_slice, chunk["start_sec"], plan)
    return segments


def _transcribe_sync(
    audio_path: str,
    progress_callback: Optional[Callable[[float, float, float, int], None]] = None,
    target_language: str = "en",
) -> Dict[str, Any]:
    """Blocking chunk-parallel Whisper transcription with automatic spoken-language detection & English default."""
    model_size = settings.WHISPER_MODEL_SIZE
    audio_data = _load_wav_float32(audio_path)
    total_duration = len(audio_data) / 16000.0
    if len(audio_data) == 0 or max(float(np.max(audio_data)), -float(np.min(audio_data))) < 1e-4:
        return {"language": "en", "detected_language": "en", "segments": [], "full_text": ""}

    workers, tpw = _resolve_worker_topology()
    executor = _decode_executor(workers)
    plan = executor.submit(
        _make_plan, model_size, tpw, workers, audio_data, total_duration, target_language
    ).result()

    eff_chunk = _resolve_eff_chunk_size(total_duration)
    overlap_secs = float(getattr(settings, "WHISPER_CHUNK_OVERLAP_SECONDS", 2.0) or 2.0)
    chunks = build_priority_chunks(audio_data, chunk_seconds=eff_chunk, overlap_seconds=overlap_secs)

    cache_path = _chunk_cache_path(audio_path, plan)
    chunk_results = _load_chunk_cache(cache_path, model_size, eff_chunk, plan)
    pending = [c for c in chunks if c["idx"] not in chunk_results]

    done_sec = sum(c["end_sec"] - c["start_sec"] for c in chunks if c["idx"] in chunk_results)
    futures = {
        executor.submit(_decode_chunk, model_size, tpw, workers, audio_data, chunk, plan): chunk
        for chunk in pending
    }
    try:
        for future in concurrent.futures.as_completed(futures):
            chunk = futures[future]
            chunk_results[chunk["idx"]] = future.result()
            done_sec += chunk["end_sec"] - chunk["start_sec"]
            _save_chunk_cache(cache_path, model_size, eff_chunk, chunk_results, plan)
            if progress_callback and total_duration > 0:
                total_segs = sum(map(len, chunk_results.values()))
                progress_callback(min(1.0, done_sec / total_duration), min(total_duration, done_sec), total_duration, total_segs)
    except ImportError as exc:
        raise RuntimeError("faster-whisper not installed. Run: pip install faster-whisper") from exc
    finally:
        for future in futures:
            future.cancel()

    if progress_callback and total_duration > 0:
        total_segs = sum(len(v) for v in chunk_results.values())
        progress_callback(1.0, total_duration, total_duration, total_segs)

    return _finalize_merged_transcript(chunk_results, plan)


async def transcribe_audio_progressive(
    audio_path: str,
    progress_callback: Optional[Callable[[float, float, float, int], None]] = None,
    on_wave_ready: Optional[Callable[[Dict[str, Any], int, int], Awaitable[bool]]] = None,
    on_priority_transcript: Optional[Callable[[Dict[str, Any], float], Awaitable[None]]] = None,
    max_clips: int = 5,
    priority_budget_seconds: float = 180.0,
    target_language: str = "en",
) -> Dict[str, Any]:
    """Decode the complete source, with wave callbacks for callers requesting partial results."""
    model_size = settings.WHISPER_MODEL_SIZE
    audio_data = await asyncio.to_thread(_load_wav_float32, audio_path)
    total_duration = len(audio_data) / 16000.0
    if len(audio_data) == 0 or max(float(np.max(audio_data)), -float(np.min(audio_data))) < 1e-4:
        return {"language": "en", "detected_language": "en", "segments": [], "full_text": ""}

    workers, tpw = _resolve_worker_topology()
    loop = asyncio.get_running_loop()
    executor = _decode_executor(workers)
    eff_chunk = _resolve_eff_chunk_size(total_duration)
    overlap_secs = float(getattr(settings, "WHISPER_CHUNK_OVERLAP_SECONDS", 2.0) or 2.0)
    plan, chunks = await asyncio.gather(
        loop.run_in_executor(executor, _make_plan, model_size, tpw, workers, audio_data, total_duration, target_language),
        asyncio.to_thread(build_priority_chunks, audio_data, eff_chunk, overlap_secs),
    )

    cache_path = _chunk_cache_path(audio_path, plan)
    chunk_results = await asyncio.to_thread(_load_chunk_cache, cache_path, model_size, eff_chunk, plan)

    done_sec = sum(c["end_sec"] - c["start_sec"] for c in chunks if c["idx"] in chunk_results)

    ordered_chunks = order_chunks_stratified(chunks, max_clips=max_clips)

    wave_size = max(2, workers)
    waves: List[List[Dict[str, Any]]] = [
        ordered_chunks[i : i + wave_size] for i in range(0, len(ordered_chunks), wave_size)
    ]
    total_waves = len(waves)

    segment_count = sum(map(len, chunk_results.values()))

    async def _run_batch(batch: List[Dict[str, Any]]) -> None:
        nonlocal done_sec, segment_count
        pending = [c for c in batch if c["idx"] not in chunk_results]
        if not pending:
            return
        work = iter(pending)
        remaining = min(workers, len(pending))
        completed = 0
        failed = False

        async def consume():
            nonlocal done_sec, completed, failed, segment_count
            while not failed:
                chunk = next(work, None)
                if chunk is None:
                    return None
                try:
                    segments = await loop.run_in_executor(
                        executor, _decode_chunk, model_size, tpw, workers, audio_data, chunk, plan
                    )
                except Exception as error:
                    failed = True
                    return error
                chunk_results[chunk["idx"]] = segments
                done_sec += chunk["end_sec"] - chunk["start_sec"]
                completed += 1
                segment_count += len(segments)
                if progress_callback and total_duration > 0:
                    progress_callback(
                        min(1.0, done_sec / total_duration), min(total_duration, done_sec),
                        total_duration, segment_count,
                    )
                if completed % 8 == 0:
                    await asyncio.to_thread(_save_chunk_cache, cache_path, model_size, eff_chunk, dict(chunk_results), plan)

        errors = await asyncio.gather(*(consume() for _ in range(remaining)))
        await asyncio.to_thread(_save_chunk_cache, cache_path, model_size, eff_chunk, chunk_results, plan)
        for error in errors:
            if error is not None:
                raise error

    if on_wave_ready is None and on_priority_transcript is None:
        # VOD must finish the complete transcript. Avoid barriers between decode waves.
        await _run_batch(ordered_chunks)
        waves = []
        total_waves = 0

    priority_fired = False
    for w_idx, batch in enumerate(waves):
        await _run_batch(batch)
        report_priority = (
            on_priority_transcript is not None
            and not priority_fired
            and w_idx + 1 < total_waves
            and total_duration > 180.0
        )
        if chunk_results and (on_wave_ready is not None or report_priority):
            partial = await asyncio.to_thread(_finalize_merged_transcript, chunk_results, plan)
            if partial.get("segments"):
                if on_wave_ready is not None:
                    should_stop = await on_wave_ready(partial, w_idx + 1, total_waves)
                    if should_stop:
                        break
                elif on_priority_transcript is not None and report_priority:
                    priority_fired = True
                    await on_priority_transcript(partial, done_sec)

    if progress_callback and total_duration > 0:
        total_segs = sum(len(v) for v in chunk_results.values())
        progress_callback(1.0, total_duration, total_duration, total_segs)

    return await asyncio.to_thread(_finalize_merged_transcript, chunk_results, plan)


async def transcribe_audio(
    audio_path: str,
    progress_callback: Optional[Callable[[float, float, float, int], None]] = None,
    target_language: str = "en",
) -> Dict[str, Any]:
    """Transcribe audio file using parallel chunked faster-whisper off the event loop."""
    return await transcribe_audio_progressive(
        audio_path=audio_path,
        progress_callback=progress_callback,
        target_language=target_language,
    )
