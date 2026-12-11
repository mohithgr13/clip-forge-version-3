"""ClipForge AI - Clips API Routes with Priority Queue, Progressive Delivery & Telemetry"""
import asyncio
import logging
import shutil
import time
import uuid
from weakref import WeakValueDictionary
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Any, Dict, List, Optional, Tuple
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from app.schemas.schemas import (
    ClipGenerateRequest, ClipResponse, ClipListResponse,
    ClipUpdateRequest, ProcessingStatus, ClipCategory,
    EditingPreset, AspectRatio, CaptionTemplate
)
from app.core.config import settings
from app.core.plans import get_plan_limits
from app.core.database import (
    upsert_user, upsert_video, upsert_clip,
    delete_clip_record, delete_project_clips,
    record_credit_transaction, record_pipeline_metric,
)
from app.api.auth import get_current_user, get_initial_stores, get_users_db
from app.api.videos import get_videos_db
from app.tasks.queue_manager import PRIORITY_LIVE, PRIORITY_VOD, job_queue

router = APIRouter()
DELIVERY_TARGET_MS = 600_000
logger = logging.getLogger(__name__)

# Hybrid persistent clips store
_, _clips_db = get_initial_stores()

ACTIVE_STATUSES = {
    ProcessingStatus.DOWNLOADING,
    ProcessingStatus.EXTRACTING_AUDIO,
    ProcessingStatus.TRANSCRIBING,
    ProcessingStatus.ANALYZING,
    ProcessingStatus.GENERATING_CLIPS,
    ProcessingStatus.RENDERING,
    "downloading", "extracting_audio", "transcribing",
    "analyzing", "generating_clips", "rendering",
}


def _verify_project_access(project_id: str, user: dict) -> dict:
    videos = get_videos_db()
    video = videos.get(project_id)
    if not video:
        raise HTTPException(status_code=404, detail="Project not found")
    if video["user_id"] != user["id"]:
        raise HTTPException(status_code=403, detail="Access denied")
    return video


def _verify_clip_access(clip_id: str, user: dict) -> tuple[dict, Optional[dict]]:
    clip = _clips_db.get(clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    videos = get_videos_db()
    video = videos.get(clip["project_id"])
    owner_id = clip.get("user_id") or (video.get("user_id") if video else "")
    if owner_id and owner_id != user["id"]:
        raise HTTPException(status_code=403, detail="Access denied")
    return clip, video


def _check_export_settings(preset: str, use_music: bool, limits: dict) -> None:
    if preset != "custom" and limits.get("max_resolution") not in {"1080p", "4k"}:
        raise HTTPException(status_code=403, detail="This 1080p platform preset requires a plan with HD export.")
    if use_music and not (settings.BACKGROUND_MUSIC_PATH and Path(settings.BACKGROUND_MUSIC_PATH).is_file()):
        raise HTTPException(status_code=400, detail="Set BACKGROUND_MUSIC_PATH to a local audio file before enabling music.")


async def queue_clip_generation(
    project_id: str,
    req: ClipGenerateRequest,
    background_tasks: BackgroundTasks,
    force: bool,
    user: dict,
) -> dict:
    """Shared idempotent generation entrypoint with plan limit & credit enforcement."""
    video = _verify_project_access(project_id, user)

    status_val = getattr(video.get("status"), "value", video.get("status"))
    if status_val in ACTIVE_STATUSES:
        return {
            "project_id": project_id,
            "status": video["status"],
            "message": "Processing is already in progress.",
        }
    if status_val == ProcessingStatus.COMPLETED.value and not force:
        return {
            "project_id": project_id,
            "status": video["status"],
            "message": "Clips already generated.",
        }

    limits = get_plan_limits(user.get("plan", "free"))
    max_allowed_clips = int(limits.get("clips_per_video", 5))
    config = req.model_dump()
    config["project_id"] = project_id
    config["resume_partial"] = status_val == ProcessingStatus.FAILED.value
    if not 1 <= config["max_clips"] <= max_allowed_clips:
        raise HTTPException(status_code=403, detail=f"Your plan supports 1 to {max_allowed_clips} clips per job.")
    submitted_at = time.time() if force or status_val == ProcessingStatus.FAILED.value else video.get("submitted_at")
    video["submitted_at"] = submitted_at or time.time()
    if force or status_val == ProcessingStatus.FAILED.value:
        video["ingestion_ms"] = 0.0
    config["max_resolution"] = limits.get("max_resolution", "720p")
    config["watermark"] = bool(limits.get("watermark", True))
    if not 1 <= config["min_duration"] <= config["max_duration"]:
        raise HTTPException(status_code=400, detail="Clip lengths must be positive and the maximum must cover the minimum.")
    _check_export_settings(config["export_preset"], config["background_music"], limits)
    if config["export_preset"] != "custom":
        config.update(aspect_ratio=AspectRatio.VERTICAL, add_captions=True, normalize_audio=True, max_resolution="1080p")

    if int(video.get("credit_charged", 0)) == 0:
        if int(user.get("credits", 0)) < 1:
            raise HTTPException(
                status_code=402,
                detail="Insufficient credits. Upgrade your plan on /pricing to generate clips.",
            )
        user["credits"] = int(user["credits"]) - 1
        video["credit_charged"] = 1
        upsert_user(user)
        record_credit_transaction(user["id"], -1, user["credits"], "AI clip generation", project_id)

    video["status"] = ProcessingStatus.EXTRACTING_AUDIO
    video["progress"] = 12
    video["current_step"] = (
        "Live stream prioritized in queue..."
        if video.get("is_live")
        else "Queued for fast parallel AI processing..."
    )
    if not config["resume_partial"]:
        video["clips_ready"] = 0
    video["first_clip_ready_ms"] = None
    video["message"] = ""
    video["perf_summary"] = {}
    upsert_video(video)

    is_live = bool(video.get("is_live") or video.get("source_type") == "live")
    job_type = "live" if is_live else "vod"
    priority = PRIORITY_LIVE if is_live else PRIORITY_VOD

    await job_queue.enqueue(
        project_id=project_id,
        job_type=job_type,
        handler_or_payload={"config": config, "user_id": user["id"], "submitted_at": video["submitted_at"]},
        priority=priority,
        max_retries=1 if is_live else 2,
    )

    return {
        "project_id": project_id,
        "status": ProcessingStatus.EXTRACTING_AUDIO,
        "message": "AI analysis queued. First finished clips will stream as soon as ready.",
        "credits_remaining": user["credits"],
    }


async def _run_queued_pipeline(run_ctx: Dict[str, Any]) -> None:
    """SmartJobQueue worker entrypoint executing VOD or Live clipping with metrics."""
    project_id = run_ctx["project_id"]
    payload = run_ctx.get("payload") or {}
    config = payload.get("config") or {"project_id": project_id}
    user_id = payload.get("user_id")
    users_db = get_users_db()
    user = next((u for u in users_db.values() if u.get("id") == user_id), None)
    if user is None:
        videos = get_videos_db()
        v = videos.get(project_id)
        if not v:
            return
        user = {"id": v.get("user_id", ""), "credits": 0, "plan": "free"}
    await process_video_pipeline(
        project_id=project_id,
        config=config,
        user=user,
        queue_wait_ms=float(run_ctx.get("queue_wait_ms") or 0.0),
        submitted_at=payload.get("submitted_at"),
    )
    video = get_videos_db().get(project_id)
    if video and video.get("status") == ProcessingStatus.FAILED:
        # The pipeline already recorded the failure and refunded it.
        raise ValueError(video.get("message") or "Clip generation failed.")


job_queue.register_handler("vod", _run_queued_pipeline)
job_queue.register_handler("live", _run_queued_pipeline)


@router.post("/generate")
async def generate_clips(
    data: ClipGenerateRequest,
    background_tasks: BackgroundTasks,
    force: bool = False,
    user: dict = Depends(get_current_user),
):
    """Start AI clip generation for a project (idempotent unless force=True)."""
    return await queue_clip_generation(
        project_id=data.project_id,
        req=data,
        background_tasks=background_tasks,
        force=force,
        user=user,
    )


def _commit_clip_record(
    project_id: str,
    user: dict,
    clip_data: dict,
    config: dict,
    video: dict,
    t_pipeline_start: float,
    pre_worker_ms: float = 0.0,
) -> float:
    """Persist one finished clip immediately (progressive delivery) and return commit duration in ms."""
    from app.services.analysis.retention import add_measured_media_quality

    t_up0 = time.perf_counter()
    clip_data = dict(clip_data)
    add_measured_media_quality(clip_data)
    clip_id = str(uuid.uuid4())
    clip_record = {
        "id": clip_id,
        "project_id": project_id,
        "user_id": user["id"],
        "title": clip_data["title"],
        "description": clip_data.get("description", ""),
        "category": clip_data.get("category", ClipCategory.INFORMATIVE),
        "start_time": clip_data["start_time"],
        "end_time": clip_data["end_time"],
        "duration": round(clip_data["end_time"] - clip_data["start_time"], 2),
        "engagement_score": clip_data.get("engagement_score", 60),
        "hook_strength": clip_data.get("hook_strength", 0.0),
        "emotional_intensity": clip_data.get("emotional_intensity", 0.0),
        "curiosity": clip_data.get("curiosity", 0.0),
        "story_completeness": clip_data.get("story_completeness", 0.0),
        "visual_engagement": clip_data.get("visual_engagement", 0.0),
        "shareability": clip_data.get("shareability", 0.0),
        "surprise_factor": clip_data.get("surprise_factor", 0.0),
        "information_value": clip_data.get("information_value", 0.0),
        "reasoning": clip_data.get("reasoning", ""),
        "quality_report": clip_data.get("quality_report"),
        "editorial": {
            **(clip_data.get("editorial") or {}),
            "export_preset": config.get("export_preset", "custom"),
            "background_music": config.get("background_music", False),
            "review_status": "pending",
        },
        "preset": config.get("preset", EditingPreset.PODCAST),
        "aspect_ratio": config.get("aspect_ratio", AspectRatio.VERTICAL),
        "caption_template": config.get("caption_template", CaptionTemplate.KARAOKE),
        "subtitle_font_size": int(config.get("subtitle_font_size", 44)),
        "subtitle_font": str(config.get("subtitle_font", "auto")),
        "subtitle_text_color": (str(config["subtitle_text_color"]).strip() or None) if config.get("subtitle_text_color") else None,
        "subtitle_highlight_color": (str(config["subtitle_highlight_color"]).strip() or None) if config.get("subtitle_highlight_color") else None,
        "subtitle_bg_color": (str(config["subtitle_bg_color"]).strip() or None) if config.get("subtitle_bg_color") else None,
        "subtitle_outline": str(config.get("subtitle_outline") or "auto"),
        "subtitle_position": str(config.get("subtitle_position") or "bottom"),
        "subtitle_animation": str(config.get("subtitle_animation") or "auto"),
        "subtitle_word_highlight": bool(config.get("subtitle_word_highlight", True)),
        "subtitle_language": str(
            clip_data.get("subtitle_language") or (video.get("transcript") or {}).get("language")
            or config.get("subtitle_language") or "en"
        ),
        "has_captions": config.get("add_captions", True),
        "add_zoom": config.get("add_zoom", True),
        "remove_silence": config.get("remove_silence", False),
        "normalize_audio": config.get("normalize_audio", True),
        "speaker_x_norm": clip_data.get("speaker_x_norm", 0.5),
        "crop_y_norm": clip_data.get("crop_y_norm", 0.38),
        "crop_zoom": clip_data.get("crop_zoom", 1.0),
        "crop_mode": clip_data.get("crop_mode", "auto"),
        "crop_keyframes": clip_data.get("crop_keyframes"),
        "transcript_excerpt": clip_data.get("transcript_excerpt", ""),
        "video_url": clip_data.get("output_path", ""),
        "thumbnail_url": clip_data.get("thumbnail_path", ""),
        "status": ProcessingStatus.COMPLETED,
        "created_at": datetime.now(),
    }
    upsert_clip(clip_record)
    _clips_db[clip_id] = clip_record

    ready_cnt = sum(1 for c in _clips_db.values() if c.get("project_id") == project_id)
    video["clips_ready"] = ready_cnt
    video["clips_count"] = ready_cnt
    if not video.get("first_clip_ready_ms"):
        video["first_clip_ready_ms"] = round(pre_worker_ms + (time.perf_counter() - t_pipeline_start) * 1000.0, 1)
    upsert_video(video)
    return (time.perf_counter() - t_up0) * 1000.0


async def process_video_pipeline(
    project_id: str,
    config: dict,
    user: dict,
    queue_wait_ms: float = 0.0,
    submitted_at: Optional[float] = None,
):
    """Process complete videos or live-stream windows and record stage telemetry."""
    videos = get_videos_db()
    video = videos.get(project_id)
    if not video:
        return

    from app.services.rendering import capture_resource_snapshot, detect_hardware_profile

    t_pipeline_start = time.perf_counter()
    pre_worker_ms = (
        max(queue_wait_ms, (time.time() - submitted_at) * 1000) if submitted_at else queue_wait_ms
    )
    requested_clips = int(config.get("max_clips", 5))
    caption_work_ms = 0.0
    analysis_details: Dict[str, Any] = {}
    transcript_source = None
    ingestion_ms = float(video.get("ingestion_ms") or 0.0)
    audio_extract_ms = 0.0
    transcription_ms = 0.0
    analysis_ms = 0.0
    render_ms = 0.0
    upload_ms = 0.0
    encoder_used = "libx264"
    hardware_profile = asyncio.create_task(asyncio.to_thread(detect_hardware_profile))
    scene_task = None
    cancel_scene_scan = None
    worker_count = 2
    is_live = bool(video.get("is_live") or video.get("source_type") == "live")

    try:
        previous_clips = [clip for clip in _clips_db.values() if clip["project_id"] == project_id]
        prior_transcript = video.get("transcript") or {}
        kept_clips = []
        if (
            not is_live and settings.GEMINI_CLIP_FIRST and config.get("resume_partial")
            and prior_transcript.get("transcription_provider") == "clip_first"
            and 0 < len(previous_clips) <= requested_clips
        ):
            kept_clips = [
                clip for clip in previous_clips
                if (clip.get("quality_report") or {}).get("passed") and clip.get("video_url")
                and (settings.output_path / project_id / Path(clip["video_url"]).name).is_file()
            ]
            previous_clips = [clip for clip in previous_clips if clip not in kept_clips]
        if is_live:
            for clip in previous_clips:
                _clips_db.pop(clip["id"], None)
            delete_project_clips(project_id)
        video["clips_ready"] = len(kept_clips)
        video["clips_count"] = len(kept_clips)
        video["first_clip_ready_ms"] = None

        # ── BRANCH A: REAL-TIME LIVE STREAM ROLLING-WINDOW CLIPPING ──
        if is_live and video.get("youtube_url"):
            from app.services.youtube.live_stream import process_live_stream_rolling

            video["status"] = ProcessingStatus.DOWNLOADING
            video["progress"] = 15
            video["current_step"] = "Capturing live stream in overlapping rolling windows..."
            upsert_video(video)

            async def _on_live_window_clips(batch_clips: List[Dict[str, Any]], meta: dict):
                nonlocal upload_ms, encoder_used
                for rc in batch_clips:
                    if rc.get("encoder_used"):
                        encoder_used = rc["encoder_used"]
                    upload_ms += _commit_clip_record(project_id, user, rc, config, video, t_pipeline_start, pre_worker_ms)
                if meta.get("first_clip_ready_ms") and not video.get("first_clip_ready_ms"):
                    video["first_clip_ready_ms"] = float(meta["first_clip_ready_ms"])

            async def _on_live_progress(step_msg: str, pct: float):
                video["status"] = ProcessingStatus.GENERATING_CLIPS
                video["progress"] = round(pct, 1)
                video["current_step"] = step_msg

            live_res = await process_live_stream_rolling(
                project_id=project_id,
                stream_url=video["youtube_url"],
                config=config,
                max_duration_seconds=int(video.get("max_duration_minutes") or 60) * 60,
                on_window_clips=_on_live_window_clips,
                on_progress=_on_live_progress,
            )
            if live_res.get("filepath"):
                video["filepath"] = live_res["filepath"]
                video["filename"] = Path(live_res["filepath"]).name
            if live_res.get("duration"):
                video["duration"] = live_res["duration"]
            if live_res.get("transcript") and live_res["transcript"].get("segments"):
                video["transcript"] = live_res["transcript"]

            live_timings = live_res.get("timings") or {}
            ingestion_ms = float(live_timings.get("ingestion_ms") or 0.0)
            transcription_ms = float(live_timings.get("transcription_ms") or 0.0)
            analysis_ms = float(live_timings.get("analysis_ms") or 0.0)
            render_ms = float(live_timings.get("render_ms") or 0.0)
            clips = live_res.get("clips") or []
            if not clips:
                raise RuntimeError("No live highlights detected before stream ended.")
        else:
            # ── BRANCH B: FAST PROGRESSIVE VOD / UPLOAD PIPELINE ──
            filepath = video.get("filepath")
            if not filepath and video.get("source_type") == "youtube" and video.get("youtube_url"):
                video["status"] = ProcessingStatus.DOWNLOADING
                video["progress"] = 5
                video["current_step"] = "Downloading YouTube video..."
                upsert_video(video)

                def _on_dl_progress(pct: float, step_text: str):
                    video["progress"] = pct
                    video["current_step"] = step_text

                t_dl0 = time.perf_counter()
                from app.services.youtube.downloader import download_youtube_video
                from app.services.transcription.whisper_service import normalize_subtitle_language
                req_dl_lang = normalize_subtitle_language(config.get("subtitle_language"))
                try:
                    dl = await download_youtube_video(
                        url=video["youtube_url"],
                        project_id=project_id,
                        max_duration_minutes=video.get("max_duration_minutes", settings.YOUTUBE_VOD_MAX_MINUTES),
                        progress_callback=_on_dl_progress,
                        subtitle_language=req_dl_lang,
                        source_height=1080 if config.get("max_resolution") in {"1080p", "4k"} else 720,
                    )
                finally:
                    ingestion_ms += (time.perf_counter() - t_dl0) * 1000.0
                filepath = dl["filepath"]
                video["filepath"] = filepath
                video["filename"] = Path(filepath).name if filepath else "source.mp4"
                video["file_size"] = Path(filepath).stat().st_size
                if video.get("title") == f"YouTube Video ({video.get('youtube_id', '')})":
                    video["title"] = dl["title"]
                video["subtitle_file"] = dl.get("subtitle_file")
                video["duration"] = dl["duration"]
                video["resolution"] = dl["resolution"]
                upsert_video(video)

            if not filepath:
                raise RuntimeError("No video file found for this project.")

            from app.services.transcription import extract_audio, parse_subtitle_file
            from app.services.transcription.subtitle_parser import is_english_transcript
            from app.services.transcription.whisper_service import (
                detect_audio_language_from_file,
                normalize_subtitle_language,
                transcribe_audio_progressive,
            )
            from app.services.analysis.interest_detector import analyze_transcript
            from app.services.transcription.transcript_reuse import audio_fingerprint, find_complete_transcript
            from app.services.clipping.clip_generator import generate_clip_files

            req_sub_lang = normalize_subtitle_language(config.get("subtitle_language"))
            clip_first = settings.GEMINI_CLIP_FIRST

            def _is_valid_for_lang(tr_obj: Optional[dict], target_l: str, require_audio_meta: bool = True) -> bool:
                if not tr_obj or not tr_obj.get("segments"):
                    return False
                if require_audio_meta and not tr_obj.get("detected_languages") and not tr_obj.get("detected_language"):
                    return False
                t_lang = normalize_subtitle_language(tr_obj.get("language"))
                if target_l == "en":
                    return is_english_transcript(tr_obj)
                if target_l == "original":
                    det = tr_obj.get("detected_language")
                    return bool(det and t_lang == det and tr_obj.get("language") == det)
                return t_lang == target_l and not tr_obj.get("translation_fallback")

            transcript = None
            by_lang_cache = video.setdefault("transcripts_by_lang", {})
            existing_transcript = by_lang_cache.get(req_sub_lang) or video.get("transcript")
            if (
                not clip_first
                and _is_valid_for_lang(existing_transcript, req_sub_lang, require_audio_meta=True)
                and existing_transcript.get("complete_for_analysis")
            ):
                transcript = existing_transcript
                transcript_source = "project_cache"
                video["transcript"] = transcript
                video["detected_language"] = transcript.get("detected_language") or video.get("detected_language")
                video["status"] = ProcessingStatus.TRANSCRIBING
                video["progress"] = 52
                video["current_step"] = f"Reusing cached transcript ({transcript.get('language', 'en')})..."

            audio_path = fingerprint = None
            if not clip_first:
                audio_path_candidate = settings.upload_path / project_id / "audio.wav"
                audio_path = str(audio_path_candidate) if audio_path_candidate.exists() else None
                if transcript is None and not audio_path:
                    video["status"] = ProcessingStatus.EXTRACTING_AUDIO
                    video["progress"] = 16
                    video["current_step"] = "Extracting audio to detect original spoken language..."
                    upsert_video(video)

                    t_ex0 = time.perf_counter()
                    audio_path = await extract_audio(filepath, project_id)
                    audio_extract_ms += (time.perf_counter() - t_ex0) * 1000.0

                if transcript is None and audio_path:
                    fingerprint = await asyncio.to_thread(audio_fingerprint, audio_path)
                    transcript = await asyncio.to_thread(
                        find_complete_transcript, video, list(videos.values()), audio_path, fingerprint,
                        req_sub_lang, settings.upload_path, _is_valid_for_lang,
                    )
                    if transcript is not None:
                        transcript_source = "exact_audio_cache"
                        video["status"] = ProcessingStatus.TRANSCRIBING
                        video["progress"] = 52
                        video["current_step"] = "Reusing the full transcript from an exact audio match..."
                        upsert_video(video)

                # A separate language scan is only needed to validate downloaded captions.
                detected_audio_lang = video.get("detected_language")
                if (
                    transcript is None and audio_path and not detected_audio_lang
                    and video.get("subtitle_file") and req_sub_lang == "en"
                ):
                    detected_audio_lang, _ = await asyncio.to_thread(detect_audio_language_from_file, audio_path)
                    video["detected_language"] = detected_audio_lang

                # Reuse YouTube manual captions ONLY if actual spoken audio matches English ('en')
                if (
                    transcript is None
                    and video.get("subtitle_file")
                    and req_sub_lang == "en"
                    and (detected_audio_lang or "en") == "en"
                ):
                    t_sub0 = time.perf_counter()
                    parsed_subs = parse_subtitle_file(video["subtitle_file"])
                    if _is_valid_for_lang(parsed_subs, "en", require_audio_meta=False):
                        parsed_subs["detected_language"] = "en"
                        parsed_subs["detected_languages"] = ["en"]
                        parsed_subs["complete_for_analysis"] = True
                        transcript = parsed_subs
                        transcript_source = "source_captions"
                        by_lang_cache[req_sub_lang] = transcript
                        video["transcript"] = transcript
                        transcription_ms += (time.perf_counter() - t_sub0) * 1000.0
                        video["status"] = ProcessingStatus.TRANSCRIBING
                        video["progress"] = 52
                        video["current_step"] = f"Loaded verified English captions ({len(parsed_subs['segments'])} segments)!"

            delivered_clips: List[Dict[str, Any]] = list(kept_clips)
            max_clips = int(config.get("max_clips", 5) or 5)
            video_dur_sec = float(video.get("duration") or 0.0)
            max_clip_duration = config.get("max_duration", 60)

            common_render_cfg = dict(
                preset=config.get("preset", "podcast"),
                aspect_ratio=config.get("aspect_ratio", "9:16"),
                caption_template=config.get("caption_template", "karaoke"),
                subtitle_font_size=int(config.get("subtitle_font_size", 44)),
                subtitle_font=str(config.get("subtitle_font", "auto")),
                subtitle_text_color=(str(config["subtitle_text_color"]).strip() or None) if config.get("subtitle_text_color") else None,
                subtitle_highlight_color=(str(config["subtitle_highlight_color"]).strip() or None) if config.get("subtitle_highlight_color") else None,
                subtitle_bg_color=(str(config["subtitle_bg_color"]).strip() or None) if config.get("subtitle_bg_color") else None,
                subtitle_outline=str(config.get("subtitle_outline") or "auto"),
                subtitle_position=str(config.get("subtitle_position") or "bottom"),
                subtitle_animation=str(config.get("subtitle_animation") or "auto"),
                subtitle_word_highlight=bool(config.get("subtitle_word_highlight", True)),
                add_captions=config.get("add_captions", True),
                add_zoom=config.get("add_zoom", True),
                remove_silence=config.get("remove_silence", False),
                normalize_audio=config.get("normalize_audio", True),
                max_resolution=config.get("max_resolution", "720p"),
                watermark=bool(config.get("watermark", False)),
                export_preset=config.get("export_preset", "custom"),
                background_music=config.get("background_music", False),
            )

            async def _on_clip_delivered(clip_item: Dict[str, Any]) -> None:
                nonlocal upload_ms, encoder_used, caption_work_ms
                caption_work_ms += float(clip_item.get("caption_work_ms") or 0)
                if clip_item.get("encoder_used"):
                    encoder_used = clip_item["encoder_used"]
                upload_ms += _commit_clip_record(project_id, user, clip_item, config, video, t_pipeline_start, pre_worker_ms)
                delivered_clips.append(clip_item)
                if previous_clips:
                    for prior in previous_clips:
                        delete_clip_record(prior["id"])
                        _clips_db.pop(prior["id"], None)
                    previous_clips.clear()
                    video["clips_ready"] = len(delivered_clips)
                    video["clips_count"] = len(delivered_clips)
                    upsert_video(video)

            if clip_first:
                from app.services.analysis.clip_first import select_from_audio, transcribe_selected

                if video_dur_sec <= 0:
                    from app.api.videos import get_video_info

                    info = await asyncio.to_thread(get_video_info, filepath)
                    video_dur_sec = video["duration"] = info["duration"]

                def _audio_selection_progress(done, total):
                    video["status"] = ProcessingStatus.ANALYZING
                    video["progress"] = 20.0 + 35.0 * done / max(1, total)
                    video["current_step"] = f"Gemini is selecting clips from audio ({done}/{total} sections reviewed)..."
                    upsert_video(video)

                def _clip_transcription_progress(done, total):
                    video["status"] = ProcessingStatus.TRANSCRIBING
                    video["progress"] = 55.0 + 19.0 * done / max(1, total)
                    video["current_step"] = f"Transcribing only the selected clips ({done}/{total})..."
                    upsert_video(video)

                occupied = [(item["start_time"], item["end_time"]) for item in kept_clips]
                needed = max_clips - len(kept_clips)
                min_duration = config.get("min_duration", 15)
                pre_roll = config.get("pre_roll_seconds", 0.2)
                post_roll = config.get("post_roll_seconds", 0.35)
                analysis_details["selection_method"] = "gemini_audio"
                analysis_details["reused_clips"] = len(kept_clips)
                candidates = []
                transcript = dict(prior_transcript)
                if needed:
                    started = time.perf_counter()
                    candidates, reserves = await select_from_audio(
                        filepath, video_dur_sec, needed, min_duration, max_clip_duration,
                        config.get("categories"), pre_roll, post_roll, _audio_selection_progress,
                        occupied=occupied,
                    )
                    analysis_ms += (time.perf_counter() - started) * 1000.0
                    _clip_transcription_progress(0, len(candidates))
                    started = time.perf_counter()
                    try:
                        transcript = await transcribe_selected(
                            filepath, candidates, req_sub_lang, _clip_transcription_progress,
                            reserves=reserves, categories=config.get("categories"), occupied=occupied,
                            duration=video_dur_sec, minimum=min_duration, maximum=max_clip_duration,
                            pre_roll=pre_roll, post_roll=post_roll,
                        )
                    finally:
                        transcription_ms += (time.perf_counter() - started) * 1000.0
                    analysis_details["transcribed_audio_seconds"] = transcript["transcribed_audio_seconds"]
                    analysis_details["speech_verified_candidates"] = len(candidates)

                    if kept_clips:
                        previous_ranges = [
                            item for item in prior_transcript.get("clip_caption_ranges", [])
                            if (item["start"], item["end"]) in occupied
                        ]
                        old_segments = [
                            segment for segment in prior_transcript.get("segments", [])
                            if any(start <= segment["start"] < segment["end"] <= end for start, end in occupied)
                        ]
                        transcript["clip_caption_ranges"].extend(previous_ranges)
                        transcript["segments"] = sorted(
                            [*old_segments, *transcript["segments"]], key=lambda segment: segment["start"]
                        )
                        transcript["full_text"] = " ".join(segment["text"] for segment in transcript["segments"])
                transcript_source = "clip_first"
            elif transcript is None:
                if video_dur_sec > 0:
                    from app.services.analysis.media_context import sample_scene_cuts

                    cancel_scene_scan = Event()
                    scene_task = asyncio.create_task(asyncio.to_thread(
                        sample_scene_cuts, filepath, video_dur_sec, cancel_scene_scan
                    ))
                use_cloud = (
                    settings.TRANSCRIPTION_PROVIDER.strip().lower() in {"auto", "groq"}
                    and bool(settings.GROQ_API_KEY.strip())
                )
                transcription_method = "Groq" if use_cloud else "local Whisper"
                video["status"] = ProcessingStatus.TRANSCRIBING
                video["progress"] = 22
                video["current_step"] = f"Transcribing the full video with {transcription_method}..."
                upsert_video(video)

                last_progress_persist = time.monotonic()

                def _on_whisper_progress(frac: float, cur_sec: float, tot_sec: float, seg_count: int):
                    nonlocal last_progress_persist
                    video["progress"] = round(22.0 + frac * 40.0, 1)
                    video["current_step"] = (
                        f"Transcribing with {transcription_method} ({int(cur_sec)}s / {int(tot_sec)}s · {seg_count} segments)..."
                    )
                    now_m = time.monotonic()
                    if now_m - last_progress_persist >= 3.0:
                        last_progress_persist = now_m
                        upsert_video(video)

                t_tr0 = time.perf_counter()
                if use_cloud:
                    from app.services.transcription.groq_service import transcribe_with_groq

                    try:
                        transcript = await asyncio.wait_for(
                            transcribe_with_groq(audio_path, req_sub_lang, _on_whisper_progress),
                            timeout=settings.GROQ_TRANSCRIPTION_TIMEOUT_SECONDS,
                        )
                    except Exception as error:
                        response = getattr(error, "response", None)
                        logger.warning(
                            "Groq transcription fell back to local Whisper: %s (HTTP %s)",
                            type(error).__name__, response.status_code if response is not None else "n/a",
                        )
                        transcription_method = "local Whisper"
                        video["progress"] = 22
                        video["current_step"] = "Fast transcription unavailable for this video. Switching to local Whisper..."
                        upsert_video(video)
                if transcript is None:
                    transcript = await transcribe_audio_progressive(
                        audio_path,
                        progress_callback=_on_whisper_progress,
                        max_clips=max_clips,
                        target_language=req_sub_lang,
                    )
                    transcript["transcription_provider"] = "local"
                transcription_ms += (time.perf_counter() - t_tr0) * 1000.0
                transcript_source = transcript.get("transcription_provider", "local")

            transcript["complete_for_analysis"] = not clip_first
            if fingerprint:
                transcript["audio_fingerprint"] = fingerprint
            video["transcript"] = transcript
            video["detected_language"] = transcript.get("detected_language") or transcript.get("language")
            by_lang_cache[req_sub_lang] = transcript
            if transcript.get("language"):
                by_lang_cache[transcript["language"]] = transcript

            if not clip_first:
                video["status"] = ProcessingStatus.ANALYZING
                video["progress"] = max(float(video.get("progress") or 0.0), 65.0)
                video["current_step"] = "Finding highlights with a complete setup and ending..."
                upsert_video(video)

                t_an0 = time.perf_counter()
                candidates = await analyze_transcript(
                    transcript=transcript,
                    duration=video_dur_sec,
                    min_duration=config.get("min_duration", 15),
                    max_duration=max_clip_duration,
                    max_clips=max_clips + 5,
                    categories=config.get("categories"),
                    audio_path=audio_path,
                    video_path=filepath,
                    pre_roll=config.get("pre_roll_seconds", 0.2),
                    post_roll=config.get("post_roll_seconds", 0.35),
                    persist_analysis=True,
                    timing=analysis_details,
                    scene_task=scene_task,
                )
                analysis_ms += (time.perf_counter() - t_an0) * 1000.0
            transcript["candidate_moments"] = [
                {key: candidate.get(key) for key in (
                    "start_time", "end_time", "title", "transcript_excerpt", "editorial", "engagement_score"
                )}
                for candidate in [*kept_clips, *candidates]
            ]
            if not candidates and not kept_clips:
                raise RuntimeError(
                    f"No complete highlights fit the {max_clip_duration}-second clip limit."
                )

            video["status"] = ProcessingStatus.GENERATING_CLIPS
            video["progress"] = max(float(video.get("progress") or 0.0), 75.0)
            video["current_step"] = f"Rendering up to {min(len(candidates), max_clips)} clip(s)..."
            upsert_video(video)

            def _on_render_progress(done_idx: int, total_cnt: int, step_text: str):
                frac = done_idx / max(1, total_cnt)
                video["progress"] = max(float(video.get("progress") or 0.0), round(75.0 + frac * 22.0, 1))
                video["current_step"] = step_text

            t_ren0 = time.perf_counter()
            filename_prefix = f"clip_{uuid.uuid4().hex[:10]}" if previous_clips or kept_clips else "clip"
            await generate_clip_files(
                source_path=filepath,
                candidates=candidates,
                project_id=project_id,
                transcript=transcript,
                progress_callback=_on_render_progress,
                on_clip_ready=_on_clip_delivered,
                filename_prefix=filename_prefix,
                target_count=max_clips - len(kept_clips),
                **common_render_cfg,
            )
            render_ms += (time.perf_counter() - t_ren0) * 1000.0

            clips = delivered_clips
            if len(clips) != requested_clips:
                raise RuntimeError(
                    f"Verified {len(clips)} of {requested_clips} requested clips. "
                    "Verified clips are still available. The remaining clips did not pass validation."
                )

        delete_src_cfg = config.get("delete_source_after_clipping")
        delete_source = (
            bool(delete_src_cfg)
            if delete_src_cfg is not None
            else bool(getattr(settings, "DELETE_SOURCE_AFTER_CLIPPING", False))
        )
        source_deleted = False
        if delete_source:
            shutil.rmtree(settings.upload_path / project_id, ignore_errors=True)
            video["filepath"] = None
            video["subtitle_file"] = None
            source_deleted = True

        worker_count = int((await hardware_profile).get("render_workers", 2))
        res_snap = await asyncio.to_thread(capture_resource_snapshot, True)
        total_ms = round(pre_worker_ms + (time.perf_counter() - t_pipeline_start) * 1000.0, 1)
        details = {
            "clock": "submission" if submitted_at else "worker_and_queue",
            "target_ms": DELIVERY_TARGET_MS,
            "deadline_met": bool(submitted_at and len(clips) == requested_clips and total_ms <= DELIVERY_TARGET_MS),
            "clips_requested": requested_clips,
            "transcript_source": transcript_source,
            "caption_work_ms": round(caption_work_ms, 1),
            **analysis_details,
        }
        perf_summary = {
            "encoder_used": encoder_used,
            "worker_count": worker_count,
            "queue_wait_ms": round(queue_wait_ms, 1),
            "ingestion_ms": round(ingestion_ms, 1),
            "audio_extract_ms": round(audio_extract_ms, 1),
            "transcription_ms": round(transcription_ms, 1),
            "analysis_ms": round(analysis_ms, 1),
            "render_ms": round(render_ms, 1),
            "upload_ms": round(upload_ms, 1),
            "first_clip_ready_ms": float(video.get("first_clip_ready_ms") or total_ms),
            "total_ms": total_ms,
            "details": details,
            **res_snap,
        }
        video["perf_summary"] = perf_summary
        video["status"] = ProcessingStatus.COMPLETED
        video["progress"] = 100
        video["current_step"] = "Complete!"
        video["clips_count"] = len(clips)
        video["clips_ready"] = len(clips)
        video["updated_at"] = datetime.now()
        video["message"] = (
            f"Generated {len(clips)} quality-checked clip(s) in {total_ms / 1000.0:.1f}s "
            f"(first clip in {perf_summary['first_clip_ready_ms'] / 1000.0:.1f}s via {encoder_used})."
            + (" Source files cleaned up after clipping." if source_deleted else "")
        )
        upsert_video(video)

        record_pipeline_metric({
            "project_id": project_id,
            "user_id": user.get("id", ""),
            "job_type": "live" if is_live else "vod",
            "source_duration_sec": float(video.get("duration") or 0.0),
            "clips_generated": len(clips),
            "status": "completed",
            **perf_summary,
        })

        if user.get("id") and user.get("email"):
            user["videos_processed"] = user.get("videos_processed", 0) + 1
            user["clips_generated"] = user.get("clips_generated", 0) + len(clips)
            upsert_user(user)

    except Exception as e:
        res_snap = await asyncio.to_thread(capture_resource_snapshot, False)
        total_ms = round(pre_worker_ms + (time.perf_counter() - t_pipeline_start) * 1000.0, 1)
        failed_metrics = {
            "project_id": project_id,
            "user_id": user.get("id", ""),
            "job_type": "live" if is_live else "vod",
            "source_duration_sec": float(video.get("duration") or 0.0),
            "clips_generated": int(video.get("clips_ready") or 0),
            "encoder_used": encoder_used,
            "worker_count": worker_count,
            "queue_wait_ms": round(queue_wait_ms, 1),
            "ingestion_ms": round(ingestion_ms, 1),
            "audio_extract_ms": round(audio_extract_ms, 1),
            "transcription_ms": round(transcription_ms, 1),
            "analysis_ms": round(analysis_ms, 1),
            "render_ms": round(render_ms, 1),
            "upload_ms": round(upload_ms, 1),
            "first_clip_ready_ms": float(video.get("first_clip_ready_ms") or 0.0),
            "total_ms": total_ms,
            "status": "failed",
            "details": {
                "clock": "submission" if submitted_at else "worker_and_queue",
                "target_ms": DELIVERY_TARGET_MS, "deadline_met": False,
                "clips_requested": requested_clips, "transcript_source": transcript_source,
                "caption_work_ms": round(caption_work_ms, 1), **analysis_details,
            },
            **res_snap,
        }
        record_pipeline_metric(failed_metrics)
        video["perf_summary"] = failed_metrics

        video["status"] = ProcessingStatus.FAILED
        video["progress"] = 0
        video["current_step"] = "Failed"
        video["message"] = str(e)
        video["updated_at"] = datetime.now()

        # Automatically refund charged credit on failed pipeline execution
        charged = int(video.get("credit_charged", 0))
        if charged > 0:
            user["credits"] = int(user.get("credits", 0)) + charged
            video["credit_charged"] = 0
            upsert_user(user)
            record_credit_transaction(user["id"], +charged, user["credits"], "Refund: processing failed", project_id)

        upsert_video(video)
        import traceback
        traceback.print_exc()
    finally:
        preparation = [hardware_profile]
        if scene_task is not None:
            cancel_scene_scan.set()
            preparation.append(scene_task)
        for task in preparation:
            if not task.done():
                task.cancel()
        await asyncio.gather(*preparation, return_exceptions=True)


async def _get_or_build_transcript_for_lang(
    video: Optional[dict],
    requested_lang: Optional[str],
    start_time: float,
    end_time: float,
) -> Tuple[Optional[dict], str]:
    """Return transcript in the requested language (default 'en'), translating/transcribing cleanly on demand."""
    if not video:
        return None, "en"
    from app.services.transcription import extract_audio, parse_subtitle_file
    from app.services.transcription.subtitle_parser import is_english_transcript
    from app.services.transcription.whisper_service import (
        detect_audio_language_from_file,
        normalize_subtitle_language,
        transcribe_audio,
    )

    req_l = normalize_subtitle_language(requested_lang)
    by_lang = video.setdefault("transcripts_by_lang", {})
    primary = video.get("transcript")
    if primary and primary.get("transcription_provider") == "clip_first":
        if 0 <= start_time < end_time <= float(video.get("duration") or end_time) + 0.05:
            for selected in primary.get("clip_caption_ranges", []):
                if (
                    selected["start"] <= start_time and end_time <= selected["end"]
                    and (req_l == selected["language"] or req_l == primary.get("requested_language"))
                ):
                    return primary, selected["language"]
            source_path = video.get("filepath")
            if source_path and Path(source_path).is_file():
                from app.services.analysis.clip_first import transcribe_clip_range

                built = await transcribe_clip_range(source_path, start_time, end_time, req_l)
                return built, built.get("language") or req_l
        return primary, primary.get("language") or "en"

    def _matches(tr_obj: Optional[dict], require_audio_meta: bool = True) -> bool:
        if not tr_obj or not tr_obj.get("segments"):
            return False
        if require_audio_meta and not tr_obj.get("detected_languages") and not tr_obj.get("detected_language"):
            return False
        t_lang = normalize_subtitle_language(tr_obj.get("language"))
        if req_l == "en":
            return is_english_transcript(tr_obj)
        if req_l == "original":
            det = tr_obj.get("detected_language")
            return bool(det and t_lang == det and tr_obj.get("language") == det)
        return t_lang == req_l and not tr_obj.get("translation_fallback")

    cached = by_lang.get(req_l)
    if _matches(cached, require_audio_meta=True):
        return cached, cached.get("language") or "en"

    if _matches(primary, require_audio_meta=True):
        by_lang[req_l] = primary
        return primary, primary.get("language") or "en"

    proj_id = video.get("id", "")
    audio_candidate = settings.upload_path / proj_id / "audio.wav"
    audio_path = str(audio_candidate) if audio_candidate.exists() else None
    if not audio_path and video.get("filepath") and Path(video["filepath"]).exists():
        audio_path = await extract_audio(video["filepath"], proj_id)

    if audio_path and not video.get("detected_language"):
        det_lang, _ = await asyncio.to_thread(detect_audio_language_from_file, audio_path)
        video["detected_language"] = det_lang

    if req_l == "en" and (video.get("detected_language") or "en") == "en" and video.get("subtitle_file"):
        parsed_subs = parse_subtitle_file(video["subtitle_file"])
        if _matches(parsed_subs, require_audio_meta=False):
            parsed_subs["detected_language"] = "en"
            parsed_subs["detected_languages"] = ["en"]
            by_lang[req_l] = parsed_subs
            return parsed_subs, parsed_subs.get("language") or req_l

    if audio_path:
        built = await transcribe_audio(audio_path, target_language=req_l)
        if built and built.get("segments"):
            actual_l = built.get("language") or "en"
            by_lang[req_l] = built
            by_lang[actual_l] = built
            video["detected_language"] = built.get("detected_language") or video.get("detected_language")
            video["transcript"] = built
            if video.get("user_id"):
                upsert_video(video)
            return built, actual_l

    if primary and primary.get("segments"):
        return primary, primary.get("language") or "en"
    return None, "en"


def serialize_clip_response(clip: dict, video: Optional[dict] = None) -> ClipResponse:
    """Attach source video URL, resolution metadata, and synced subtitle cues for editor preview."""
    from app.services.clipping.clip_generator import build_preview_caption_cues
    from app.services.transcription.whisper_service import normalize_subtitle_language

    payload = dict(clip)
    if video is None:
        video = get_videos_db().get(clip.get("project_id", ""))
    if video and video.get("filepath") and Path(video["filepath"]).exists():
        proj_id = clip.get("project_id", "")
        payload["source_video_url"] = f"/uploads/{proj_id}/{Path(video['filepath']).name}"
        payload["source_resolution"] = video.get("resolution")
    elif video:
        payload["source_resolution"] = video.get("resolution")

    transcript = (video.get("transcript") or {}) if video else {}
    payload["candidate_moments"] = [
        {key: candidate.get(key) for key in ("start_time", "end_time", "title", "engagement_score")}
        for candidate in transcript.get("candidate_moments", [])
    ]
    clip_lang = normalize_subtitle_language(clip.get("subtitle_language"))
    payload["subtitle_language"] = clip_lang
    det_lang = (video.get("detected_language") or (video.get("transcript") or {}).get("detected_language")) if video else None
    payload["detected_language"] = det_lang

    if not bool(clip.get("has_captions", True)):
        payload["subtitle_cues"] = []
        return ClipResponse(**payload)

    by_lang = (video.get("transcripts_by_lang") or {}) if video else {}
    tr_for_clip = by_lang.get(clip_lang) or (video.get("transcript") if video else None)

    ar_val = getattr(clip.get("aspect_ratio"), "value", clip.get("aspect_ratio", "9:16"))
    try:
        payload["subtitle_cues"] = build_preview_caption_cues(
            tr_for_clip,
            float(clip.get("start_time", 0.0)),
            float(clip.get("end_time", 0.0)),
            aspect_ratio=str(ar_val or "9:16"),
            fallback_text=str(clip.get("transcript_excerpt") or ""),
            caption_edits=(clip.get("editorial") or {}).get("caption_edits"),
        )
    except Exception:
        payload["subtitle_cues"] = []
    return ClipResponse(**payload)


@router.get("/project/{project_id}", response_model=ClipListResponse)
async def list_clips(project_id: str, user: dict = Depends(get_current_user)):
    """List all clips for a project owned by the current user."""
    video = _verify_project_access(project_id, user)
    clips = [
        serialize_clip_response(c, video) for c in _clips_db.values()
        if c["project_id"] == project_id
    ]
    clips.sort(key=lambda c: c.engagement_score, reverse=True)
    return ClipListResponse(clips=clips, total=len(clips))


@router.get("/{clip_id}", response_model=ClipResponse)
async def get_clip(clip_id: str, user: dict = Depends(get_current_user)):
    """Get a specific clip (ownership enforced)."""
    clip, video = _verify_clip_access(clip_id, user)
    return serialize_clip_response(clip, video)


@router.get("/{clip_id}/subtitles")
async def get_clip_subtitles(
    clip_id: str,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    aspect_ratio: Optional[str] = None,
    subtitle_language: Optional[str] = None,
    user: dict = Depends(get_current_user),
):
    """Return word-timed subtitle cues for any trim window & language cleanly."""
    from app.services.clipping.clip_generator import build_preview_caption_cues
    from app.services.transcription.whisper_service import normalize_subtitle_language

    clip, video = _verify_clip_access(clip_id, user)
    st = float(clip["start_time"]) if start_time is None else float(start_time)
    et = float(clip["end_time"]) if end_time is None else float(end_time)
    if et <= st:
        raise HTTPException(status_code=400, detail="end_time must be greater than start_time")
    ar = aspect_ratio or getattr(clip.get("aspect_ratio"), "value", clip.get("aspect_ratio", "9:16"))
    req_lang = normalize_subtitle_language(subtitle_language or clip.get("subtitle_language"))
    tr_obj, actual_lang = await _get_or_build_transcript_for_lang(video, req_lang, st, et)
    cues = build_preview_caption_cues(
        tr_obj,
        st,
        et,
        aspect_ratio=str(ar or "9:16"),
        fallback_text=str(clip.get("transcript_excerpt") or ""),
        caption_edits=(clip.get("editorial") or {}).get("caption_edits")
        if (st, et, str(ar), actual_lang) == (
            clip["start_time"], clip["end_time"], str(getattr(clip["aspect_ratio"], "value", clip["aspect_ratio"])),
            normalize_subtitle_language(clip.get("subtitle_language")),
        ) else None,
    )
    return {
        "clip_id": clip_id,
        "start_time": st,
        "end_time": et,
        "aspect_ratio": ar,
        "subtitle_language": actual_lang,
        "detected_language": (tr_obj.get("detected_language") if tr_obj else None) or (video.get("detected_language") if video else None),
        "cues": cues,
    }


_clip_edit_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


@router.put("/{clip_id}", response_model=ClipResponse)
async def update_clip(
    clip_id: str,
    data: ClipUpdateRequest,
    user: dict = Depends(get_current_user),
):
    """Update clip settings and re-render clip video when visual/trim params change."""
    lock = _clip_edit_locks.setdefault(clip_id, asyncio.Lock())
    async with lock:
        return await _apply_clip_update(clip_id, data, user)


async def _apply_clip_update(clip_id: str, data: ClipUpdateRequest, user: dict) -> ClipResponse:
    existing, video = _verify_clip_access(clip_id, user)
    clip = dict(existing)
    editorial = dict(clip.get("editorial") or {})
    updates = data.model_dump(exclude_none=True)
    force_render = updates.pop("force_render", False)
    limits = get_plan_limits(user.get("plan", "free"))
    editorial_updates = {
        field: updates.pop(field) for field in (
            "review_status", "hook_text", "export_preset", "caption_edits", "background_music"
        ) if field in updates
    }
    caption_edits = editorial_updates.get("caption_edits", {})
    if len(caption_edits) > 500 or any(len(key) > 35 or len(value) > 180 or not value.strip() for key, value in caption_edits.items()):
        raise HTTPException(status_code=400, detail="Use up to 500 nonempty caption corrections of at most 180 characters each.")
    if "caption_edits" in editorial_updates:
        editorial_updates["caption_edits"] = {key: " ".join(value.split()) for key, value in caption_edits.items()}
    export_preset = editorial_updates.get("export_preset", editorial.get("export_preset", "custom"))
    use_music = editorial_updates.get("background_music", editorial.get("background_music", False))
    if export_preset != "custom":
        updates["aspect_ratio"] = AspectRatio.VERTICAL
    trim_changed = any(
        field in updates and abs(float(updates[field]) - float(clip[field])) > 0.0005
        for field in ("start_time", "end_time")
    )
    if trim_changed or any(field in updates and updates[field] != clip.get(field) for field in (
        "subtitle_language", "aspect_ratio"
    )):
        editorial.pop("caption_edits", None)
    if trim_changed:
        draft_start = updates.get("start_time", clip["start_time"])
        draft_end = updates.get("end_time", clip["end_time"])
        transcript = (video.get("transcript") or {}) if video else {}
        alternative = next(
            (candidate for candidate in transcript.get("candidate_moments", [])
             if abs(candidate["start_time"] - draft_start) < 0.001
             and abs(candidate["end_time"] - draft_end) < 0.001),
            None,
        )
        for field in ("score_breakdown", "retention_phases", "hook_quote", "hook_suggestion", "keywords"):
            editorial.pop(field, None)
        if alternative:
            editorial.update(alternative.get("editorial") or {})
            clip["transcript_excerpt"] = alternative.get("transcript_excerpt") or ""
            clip["engagement_score"] = alternative.get("engagement_score") or 0
        else:
            editorial["score_basis"] = "manual_edit"
            clip["engagement_score"] = 0
            clip["transcript_excerpt"] = ""
        editorial["review_status"] = "pending"
    editorial.update(editorial_updates)
    clip["editorial"] = editorial
    for color_key in ("subtitle_text_color", "subtitle_highlight_color", "subtitle_bg_color"):
        if color_key in data.model_fields_set and getattr(data, color_key) is None:
            updates[color_key] = None
        elif color_key in updates:
            updates[color_key] = str(updates[color_key]).strip() or None

    from app.services.transcription.whisper_service import normalize_subtitle_language
    if "add_captions" in updates:
        updates["has_captions"] = updates.pop("add_captions")
    if "subtitle_language" in updates:
        updates["subtitle_language"] = normalize_subtitle_language(updates["subtitle_language"])
    if "crop_mode" in updates:
        updates["crop_mode"] = "manual" if updates["crop_mode"] == "manual" else "auto"
    elif any(k in updates for k in ("speaker_x_norm", "crop_y_norm", "crop_zoom")):
        updates["crop_mode"] = "manual"

    if updates.get("crop_mode") == "auto":
        updates.setdefault("crop_zoom", 1.0)

    render_keys = {
        "start_time", "end_time", "preset", "aspect_ratio",
        "caption_template", "subtitle_font_size", "subtitle_font",
        "subtitle_text_color", "subtitle_highlight_color", "subtitle_bg_color",
        "subtitle_outline", "subtitle_position", "subtitle_animation", "subtitle_word_highlight",
        "subtitle_language", "has_captions", "add_zoom", "remove_silence", "normalize_audio",
        "speaker_x_norm", "crop_y_norm", "crop_zoom", "crop_mode",
    }
    needs_rerender = force_render or any(key in render_keys and existing.get(key) != value for key, value in updates.items())
    needs_rerender = needs_rerender or any(
        key in {"export_preset", "caption_edits", "background_music"}
        and (existing.get("editorial") or {}).get(key) != value
        for key, value in editorial_updates.items()
    )

    clip.update(updates)
    if clip["start_time"] < 0 or clip["end_time"] <= clip["start_time"]:
        raise HTTPException(status_code=400, detail="Choose a positive clip range within the source.")
    source_duration = float(video.get("duration") or 0) if video else 0
    if source_duration and clip["end_time"] > source_duration + 0.05:
        raise HTTPException(status_code=400, detail="The clip ends after the source video.")
    clip["duration"] = round(float(clip["end_time"]) - float(clip["start_time"]), 2)

    if needs_rerender:
        _check_export_settings(export_preset, use_music, limits)
        if not (video and video.get("filepath") and Path(video["filepath"]).exists()):
            raise HTTPException(
                status_code=400,
                detail="Source video was deleted after clipping; rendered clip remains available for playback and download.",
            )
        from app.services.clipping.clip_generator import render_single_clip

        tr_for_render = video.get("transcript")
        if bool(clip.get("has_captions", True)):
            req_lang = normalize_subtitle_language(clip.get("subtitle_language"))
            tr_for_render, actual_lang = await _get_or_build_transcript_for_lang(
                video, req_lang, clip["start_time"], clip["end_time"]
            )
            clip["subtitle_language"] = actual_lang

        render_id = f"{clip_id[:8]}_{uuid.uuid4().hex[:10]}"
        clip_filename = f"clip_{render_id}.mp4"
        thumb_filename = f"thumb_{render_id}.jpg"
        preset_val = getattr(clip.get("preset"), "value", clip.get("preset", "podcast"))
        ar_val = getattr(clip.get("aspect_ratio"), "value", clip.get("aspect_ratio", "9:16"))
        tmpl_val = getattr(clip.get("caption_template"), "value", clip.get("caption_template", "karaoke"))
        mode_val = "manual" if clip.get("crop_mode") == "manual" else "auto"

        try:
            rendered = await render_single_clip(
                source_path=video["filepath"],
                project_id=clip["project_id"],
                clip_filename=clip_filename,
                thumb_filename=thumb_filename,
                start_time=clip["start_time"],
                end_time=clip["end_time"],
                preset=preset_val,
                aspect_ratio=ar_val,
                caption_template=tmpl_val,
                subtitle_font_size=int(clip.get("subtitle_font_size") or 44),
                subtitle_font=str(clip.get("subtitle_font") or "auto"),
                subtitle_text_color=clip.get("subtitle_text_color"),
                subtitle_highlight_color=clip.get("subtitle_highlight_color"),
                subtitle_bg_color=clip.get("subtitle_bg_color"),
                subtitle_outline=str(clip.get("subtitle_outline") or "auto"),
                subtitle_position=str(clip.get("subtitle_position") or "bottom"),
                subtitle_animation=str(clip.get("subtitle_animation") or "auto"),
                subtitle_word_highlight=bool(clip.get("subtitle_word_highlight", True)),
                add_captions=bool(clip.get("has_captions", True)),
                add_zoom=bool(clip.get("add_zoom", True)),
                remove_silence=bool(clip.get("remove_silence", False)),
                normalize_audio=bool(clip.get("normalize_audio", True)),
                max_resolution="1080p" if export_preset != "custom" else limits.get("max_resolution", "720p"),
                watermark=bool(limits.get("watermark", False)),
                speaker_x_norm=clip.get("speaker_x_norm") if mode_val == "manual" else None,
                crop_y_norm=clip.get("crop_y_norm") if mode_val == "manual" else None,
                crop_zoom=float(clip.get("crop_zoom") or 1.0) if mode_val == "manual" else 1.0,
                crop_mode=mode_val,
                transcript=tr_for_render,
                fallback_text=clip.get("transcript_excerpt", ""),
                export_preset=export_preset,
                caption_edits=editorial.get("caption_edits"),
                background_music=use_music,
                keywords=editorial.get("keywords"),
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        clip["video_url"] = rendered["output_path"]
        clip["thumbnail_url"] = rendered["thumbnail_path"]
        clip["speaker_x_norm"] = rendered["speaker_x_norm"]
        clip["crop_y_norm"] = rendered["crop_y_norm"]
        clip["crop_zoom"] = rendered["crop_zoom"]
        clip["crop_mode"] = rendered["crop_mode"]
        clip["crop_keyframes"] = rendered.get("crop_keyframes")
        if rendered.get("quality_report"):
            clip["quality_report"] = rendered["quality_report"]

    if needs_rerender:
        from app.services.analysis.retention import add_measured_media_quality
        add_measured_media_quality(clip)
    upsert_clip(clip)
    _clips_db[clip_id] = clip
    return serialize_clip_response(clip, video)


@router.delete("/{clip_id}")
async def delete_clip(clip_id: str, user: dict = Depends(get_current_user)):
    """Delete a clip and clean up its media assets."""
    clip, video = _verify_clip_access(clip_id, user)
    proj_id = clip["project_id"]

    for rel in (clip.get("video_url"), clip.get("thumbnail_url")):
        if rel:
            stem_file = settings.output_path / proj_id / Path(rel).name
            stem_file.unlink(missing_ok=True)
            if stem_file.suffix == ".mp4":
                stem_file.with_suffix(".srt").unlink(missing_ok=True)
                stem_file.with_suffix(".ass").unlink(missing_ok=True)

    del _clips_db[clip_id]
    delete_clip_record(clip_id)

    if video is not None:
        remaining = sum(1 for c in _clips_db.values() if c["project_id"] == proj_id)
        video["clips_count"] = remaining
        upsert_video(video)

    return {"message": "Clip deleted"}


def get_clips_db():
    return _clips_db
