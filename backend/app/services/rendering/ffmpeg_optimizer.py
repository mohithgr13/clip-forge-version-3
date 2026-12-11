"""ClipForge AI - Hardware-Aware FFmpeg Capability Prober & Encoder Selector.

Probes actual GPU/hardware video encoders once at runtime (with strict validation
against driver/API mismatches such as unsupported NVENC versions) and supplies
safe input/output arguments plus clean CPU libx264 fallback.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings

_probe_lock = threading.Lock()
_cached_profile: Optional[Dict[str, Any]] = None

_VOL_MEAN_RE_STR = r"mean_volume:\s*([-\d.]+)\s*dB"


def _benchmark_encoder(encoder: str, output_flags: List[str]) -> Tuple[Optional[float], str]:
    """Time the same short vertical encode with each production preset."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=1080x1920:r=30:d=2",
        "-vf",
        "format=nv12" if encoder in ("h264_qsv", "h264_mf") else "format=yuv420p",
        "-c:v",
        encoder,
        *output_flags,
        "-f",
        "null",
        "-",
    ]
    try:
        started = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
        if res.returncode == 0:
            return (time.perf_counter() - started) * 1000, ""
        return None, (res.stderr or "").strip()[:240]
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)[:240]


def _run_hwaccel_decode_test(hwaccel: str) -> bool:
    """Verify whether FFmpeg accepts a given -hwaccel method without errors."""
    try:
        res = subprocess.run(["ffmpeg", "-hide_banner", "-hwaccels"], capture_output=True, text=True, timeout=5)
        if res.returncode != 0:
            return False
        methods = {l.strip().lower() for l in res.stdout.splitlines() if l.strip()}
        return hwaccel.lower() in methods
    except Exception:
        return False


def detect_hardware_profile(force_refresh: bool = False) -> Dict[str, Any]:
    """Probe and cache available hardware acceleration on this exact host."""
    global _cached_profile
    with _probe_lock:
        if _cached_profile is not None and not force_refresh:
            return _cached_profile

        t0 = time.perf_counter()
        cpu_count = os.cpu_count() or 2

        candidates: List[Tuple[str, str, List[str]]] = [
            # (encoder name, label, production output flags)
            ("h264_nvenc", "NVIDIA NVENC", ["-preset", "p3", "-tune", "hq", "-rc", "vbr", "-cq", "22", "-b:v", "0", "-pix_fmt", "yuv420p"]),
            ("h264_qsv", "Intel Quick Sync (QSV)", ["-preset", "veryfast", "-global_quality", "22", "-look_ahead", "0", "-pix_fmt", "nv12"]),
            ("h264_amf", "AMD AMF", ["-quality", "speed", "-rc", "cqp", "-qp_i", "22", "-qp_p", "22", "-pix_fmt", "yuv420p"]),
            ("h264_mf", "Windows MediaFoundation H.264", ["-rate_control", "quality", "-quality", "80"]),
            ("libx264", "CPU libx264", ["-preset", "veryfast", "-crf", "22", "-threads", "0", "-pix_fmt", "yuv420p"]),
        ]

        preferred = (getattr(settings, "FFMPEG_HW_ENCODER", "auto") or "auto").strip().lower()
        probe_results: Dict[str, Dict[str, Any]] = {}
        selected_encoder = "libx264"
        selected_label = "CPU libx264"
        selected_flags = ["-preset", "veryfast", "-crf", "22", "-threads", "0", "-pix_fmt", "yuv420p"]

        # Run probes one at a time so the encoders don't compete for resources.
        ordered = sorted(candidates, key=lambda candidate: candidate[0] != preferred)
        fastest_ms = float("inf")
        for enc_name, label, out_flags in ordered:
            elapsed_ms, err = _benchmark_encoder(enc_name, out_flags)
            probe_results[enc_name] = {
                "available": elapsed_ms is not None,
                "label": label,
                "error": err,
                "elapsed_ms": round(elapsed_ms, 1) if elapsed_ms is not None else None,
            }
            if elapsed_ms is None:
                continue
            if enc_name == preferred or elapsed_ms < fastest_ms:
                selected_encoder = enc_name
                selected_label = label
                selected_flags = out_flags
                fastest_ms = elapsed_ms
            if enc_name == preferred:
                break

        hw_decode = None
        pref_dec = (getattr(settings, "FFMPEG_HW_DECODE", "auto") or "auto").strip().lower()
        if pref_dec != "none":
            if selected_encoder == "h264_nvenc" and _run_hwaccel_decode_test("cuda"):
                hw_decode = "cuda"
            elif selected_encoder == "h264_qsv" and _run_hwaccel_decode_test("qsv"):
                # Keep decode safe via d3d11va/auto-fallback rather than forcing qsv decode across arbitrary codecs
                hw_decode = "d3d11va" if _run_hwaccel_decode_test("d3d11va") else None
            elif pref_dec not in ("auto", "") and _run_hwaccel_decode_test(pref_dec):
                hw_decode = pref_dec

        cfg_render = int(getattr(settings, "RENDER_WORKERS", 0) or 0)
        if cfg_render > 0:
            render_workers = cfg_render
        elif selected_encoder in ("h264_nvenc", "h264_qsv", "h264_amf"):
            # Offloading video encode to dedicated silicon lets 2 parallel renders share a 4-core CPU cleanly
            render_workers = min(4, max(2, cpu_count // 2))
        else:
            render_workers = min(3, max(1, cpu_count // 2))

        cfg_transcribe = int(getattr(settings, "TRANSCRIPTION_WORKERS", 0) or 0)
        transcription_workers = cfg_transcribe if cfg_transcribe > 0 else (2 if cpu_count >= 4 else 1)

        _cached_profile = {
            "selected_encoder": selected_encoder,
            "selected_label": selected_label,
            "encoder_flags": selected_flags,
            "hw_decode": hw_decode,
            "hardware_accelerated": selected_encoder != "libx264",
            "cpu_count": cpu_count,
            "render_workers": render_workers,
            "transcription_workers": transcription_workers,
            "probes": probe_results,
            "probe_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return _cached_profile


def build_encode_args(
    use_hardware: bool = True,
    preset_override: Optional[str] = None,
) -> Tuple[List[str], str]:
    """Return (ffmpeg_video_encode_flags, encoder_name)."""
    prof = detect_hardware_profile()
    if use_hardware and prof["hardware_accelerated"]:
        flags = ["-c:v", prof["selected_encoder"], *prof["encoder_flags"]]
        if preset_override and prof["selected_encoder"] == "h264_qsv":
            flags = ["-c:v", "h264_qsv", "-preset", preset_override, "-global_quality", "22", "-look_ahead", "0", "-pix_fmt", "nv12"]
        return flags, prof["selected_encoder"]

    cpu_preset = preset_override or "veryfast"
    return [
        "-c:v",
        "libx264",
        "-preset",
        cpu_preset,
        "-crf",
        "22",
        "-threads",
        "0",
        "-pix_fmt",
        "yuv420p",
    ], "libx264"


def build_decode_prefix(source_codec: Optional[str] = None, allow_hw: bool = True) -> List[str]:
    """Return safe FFmpeg input flags before -i (avoids unsupported codec HW decode pitfalls)."""
    if not allow_hw:
        return []
    prof = detect_hardware_profile()
    hw = prof.get("hw_decode")
    if not hw:
        return []
    codec_l = (source_codec or "").lower()
    # AV1 / VP9 on older d3d11va/Gen7 GPUs often falls back slower; enable hwaccel cleanly on h264/hevc
    if codec_l and codec_l not in ("h264", "avc1", "hevc", "h265"):
        return []
    return ["-hwaccel", hw]


def check_keyframe_copy_eligible(
    source_codec: str,
    aspect_ratio: str,
    src_w: int,
    src_h: int,
    tw: int,
    th: int,
    add_captions: bool,
    watermark: bool,
    preset: str,
    add_zoom: bool,
    crop_mode: str,
    crop_zoom: float,
    keep_spans_count: int,
) -> bool:
    """Return True when clip requires no visual pixel modification and can try lossless stream copy."""
    if add_captions or watermark or add_zoom or keep_spans_count > 1:
        return False
    if preset and preset != "podcast":
        return False
    if crop_mode == "manual" and float(crop_zoom or 1.0) > 1.01:
        return False
    if aspect_ratio != "16:9":
        return False
    if (source_codec or "").lower() not in ("h264", "avc1"):
        return False
    if src_w != tw or src_h != th:
        return False
    return True
