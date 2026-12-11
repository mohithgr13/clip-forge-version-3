"""Media evidence for editorial selection. Speech boundaries remain authoritative."""
import logging
import wave
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def _voice_profile(source, start, end):
    rate = source.getframerate()
    span = min(0.9, end - start)
    if span < 0.28:
        return None
    middle = (start + end) / 2
    first = max(0, min(source.getnframes(), int((middle - span / 2) * rate)))
    source.setpos(first)
    pcm = np.frombuffer(source.readframes(int(span * rate)), dtype="<i2")
    pcm = pcm[::max(1, source.getnchannels())].astype(np.float32) / 32768.0
    frame_size = int(rate * 0.025)
    if frame_size <= 0 or len(pcm) < frame_size * 5:
        return None
    frames = pcm[:len(pcm) // frame_size * frame_size].reshape(-1, frame_size)
    energy = np.mean(frames * frames, axis=1)
    voiced = frames[energy > max(float(np.max(energy)) * 0.06, 1e-6)]
    if len(voiced) < 4:
        return None
    spectrum = np.abs(np.fft.rfft(voiced * np.hanning(frame_size))) ** 2
    frequency = np.fft.rfftfreq(frame_size, 1.0 / rate)
    edges = np.geomspace(160, min(6200, rate / 2), 13)
    bands = [
        np.log10(np.mean(spectrum[:, (frequency >= low) & (frequency < high)], axis=1) + 1e-8)
        for low, high in zip(edges[:-1], edges[1:])
        if np.any((frequency >= low) & (frequency < high))
    ]
    if len(bands) < 8:
        return None
    profile = np.median(bands, axis=1)
    profile -= np.mean(profile)
    norm = np.linalg.norm(profile)
    return profile / norm if norm > 1e-5 else None


def identify_speakers(segments, audio_path):
    """Preserve caption labels or infer recurring acoustic speaker groups locally."""
    if any(segment.get("speaker_turn") for segment in segments) or len({
        segment["speaker"] for segment in segments if segment.get("speaker")
    }) > 1:
        return segments, "caption_turns"
    if not audio_path or len(segments) < 4:
        return segments, None

    groups, assignments = [], []
    try:
        with wave.open(str(audio_path), "rb") as source:
            if source.getsampwidth() != 2:
                return segments, None
            for segment in segments:
                profile = _voice_profile(source, segment["start"], segment["end"])
                if profile is None:
                    assignments.append(None)
                    continue
                similarities = [float(np.dot(group[0], profile)) for group in groups]
                nearest = int(np.argmax(similarities)) if similarities else -1
                if nearest >= 0 and similarities[nearest] >= 0.88:
                    center, count = groups[nearest]
                    center = center * count + profile
                    groups[nearest] = (center / np.linalg.norm(center), count + 1)
                elif len(groups) < 6:
                    nearest = len(groups)
                    groups.append((profile, 1))
                else:
                    nearest = -1
                assignments.append(nearest if nearest >= 0 else None)
    except (OSError, EOFError, ValueError, wave.Error):
        logger.debug("Acoustic speaker grouping unavailable", exc_info=True)
        return segments, None

    recurring = {index for index, (_, count) in enumerate(groups) if count >= 2}
    if len(recurring) < 2:
        return segments, None
    return [
        {**segment, "speaker": f"Speaker {group + 1}"} if group in recurring else segment
        for segment, group in zip(segments, assignments)
    ], "acoustic_estimate"


def sample_scene_cuts(video_path, duration, cancel_event=None):
    """Sample a bounded number of frames for scene-change evidence across the source."""
    if not video_path or duration <= 0 or not Path(video_path).is_file():
        return []
    try:
        import cv2
        from app.services.clipping.face_tracker import _detect_scene_cuts

        capture = cv2.VideoCapture(str(video_path))
        frames, times = [], []
        try:
            stride = max(0.75, duration / 160)
            fps = (
                capture.get(cv2.CAP_PROP_FPS)
                if capture.isOpened() and capture.getBackendName() == "FFMPEG"
                else 0
            )
            scan_nearby = np.isfinite(fps) and fps > 0 and stride <= 1.0
            for time in np.arange(0, duration, stride):
                if cancel_event is not None and cancel_event.is_set():
                    return []
                time_ms = float(time) * 1000
                ok = False
                if scan_nearby:
                    # OpenCV's FFmpeg backend rounds a time seek to this frame index.
                    target = int((time_ms / 1000) * fps + 0.5)
                    next_frame = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
                    gap = target - next_frame
                    if next_frame > 0 and 0 <= gap <= fps and all(capture.grab() for _ in range(gap)):
                        ok, frame = capture.read()
                        ok = (
                            ok and capture.get(cv2.CAP_PROP_POS_FRAMES) == target + 1
                            and abs(capture.get(cv2.CAP_PROP_POS_MSEC) - time_ms) <= 1500 / fps
                        )
                if not ok:
                    capture.set(cv2.CAP_PROP_POS_MSEC, time_ms)
                    ok, frame = capture.read()
                if ok:
                    frames.append(cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA))
                    times.append(float(time))
        finally:
            capture.release()
        return [round(times[index], 2) for index in _detect_scene_cuts(frames) if 0 < index < len(times)]
    except Exception:
        logger.debug("Scene evidence unavailable", exc_info=True)
        return []
