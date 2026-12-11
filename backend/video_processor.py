"""Media & Document Ingestion for StudyPulse AI (100% local, no external API keys).

Supports:
1. YouTube links -> instant captions via youtube-transcript-api, with yt-dlp + faster-whisper fallback
2. Uploaded video/audio files (.mp4, .mkv, .webm, .mov, .mp3, .wav, .m4a) -> faster-whisper (PyAV bundled)
3. Uploaded PDF / Text / Markdown files -> pypdf / plain text
"""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_WHISPER_MODEL = None

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
TEXT_EXTENSIONS = {".txt", ".md"}


def extract_youtube_id(url: str) -> str | None:
    """Extract 11-character YouTube video ID from standard, short, embed, or shorts URLs."""
    patterns = [
        r"(?:v=|/v/|youtu\.be/|/embed/|/shorts/|/live/)([A-Za-z0-9_-]{11})",
        r"^([A-Za-z0-9_-]{11})$",
    ]
    for pat in patterns:
        m = re.search(pat, url.strip())
        if m:
            return m.group(1)
    return None


def _fetch_youtube_title(video_id: str) -> str:
    """Best-effort fetch of YouTube video title without requiring API keys."""
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    oembed_url = f"https://www.youtube.com/oembed?url={watch_url}&format=json"
    try:
        req = urllib.request.Request(oembed_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if data.get("title"):
                return str(data["title"]).strip()
    except Exception:
        pass
    try:
        req = urllib.request.Request(
            watch_url,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            raw = resp.read(250_000).decode("utf-8", errors="ignore")
        m = re.search(r"<title>(.*?)</title>", raw, re.IGNORECASE | re.DOTALL)
        if m:
            title = html.unescape(m.group(1)).replace(" - YouTube", "").strip()
            if title and title.lower() != "youtube":
                return title
    except Exception:
        pass
    return f"YouTube Lecture ({video_id})"


def _get_whisper_model(model_size: str = "tiny"):
    """Lazily load and cache the local faster-whisper CPU model."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ValueError(
                "Local video/audio transcription (Whisper) is only enabled when running locally (run.ps1). "
                "On the cloud deployment, please use YouTube links (with captions), PDF/TXT/MD uploads, pasted notes, or the 1-Click Sample Demo."
            ) from exc

        _WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def transcribe_media_file(file_path: str | Path, model_size: str = "tiny") -> dict[str, Any]:
    """Transcribe a local video or audio file into timestamped segments via faster-whisper."""
    model = _get_whisper_model(model_size=model_size)
    segments_iter, info = model.transcribe(str(file_path), beam_size=1, vad_filter=True)

    segments: list[dict[str, Any]] = []
    texts: list[str] = []
    for seg in segments_iter:
        txt = seg.text.strip()
        if not txt:
            continue
        segments.append(
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "text": txt,
            }
        )
        texts.append(txt)

    return {
        "segments": segments,
        "raw_text": " ".join(texts),
        "language": getattr(info, "language", "en"),
        "method": f"local-whisper-{model_size}",
    }


def _fetch_supadata_transcript(video_id: str, api_key: str) -> dict[str, Any] | None:
    """Optional cloud fallback using Supadata free-tier YouTube Transcript API."""
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    query = urllib.parse.urlencode({"url": watch_url})
    endpoint = f"https://api.supadata.ai/v1/youtube/transcript?{query}"
    req = urllib.request.Request(
        endpoint,
        headers={
            "x-api-key": api_key.strip(),
            "Accept": "application/json",
            "User-Agent": "StudyPulseAI/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))

    content = data.get("content")
    if isinstance(content, str) and content.strip():
        return {
            "segments": None,
            "raw_text": re.sub(r"\s+", " ", content).strip(),
            "method": "supadata-api",
        }

    if isinstance(content, list):
        segments: list[dict[str, Any]] = []
        texts: list[str] = []
        for item in content:
            txt = re.sub(r"\s+", " ", str(item.get("text", "")).replace("\n", " ")).strip()
            if not txt or txt in {"[Music]", "[Applause]"}:
                continue
            start_ms = float(item.get("offset", 0.0))
            dur_ms = float(item.get("duration", 0.0))
            start_s = start_ms / 1000.0
            dur_s = dur_ms / 1000.0
            segments.append({"start": start_s, "end": start_s + dur_s, "text": txt})
            texts.append(txt)
        if texts:
            return {
                "segments": segments,
                "raw_text": " ".join(texts),
                "method": "supadata-api",
            }
    return None


def fetch_youtube_transcript(url: str) -> dict[str, Any]:
    """Fetch transcript from YouTube URL; falls back to yt-dlp + local Whisper if no captions."""
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL. Please paste a valid youtube.com or youtu.be link.")

    title = _fetch_youtube_title(video_id)

    # 1. Try youtube-transcript-api (supports both v0.6 and v1.x interfaces)
    caption_error: str | None = None
    try:
        import youtube_transcript_api as yta

        transcript_data = None
        api_cls = yta.YouTubeTranscriptApi
        if hasattr(api_cls, "get_transcript"):
            try:
                transcript_data = api_cls.get_transcript(video_id, languages=["en", "en-US", "en-GB"])
            except Exception:
                transcript_list = api_cls.list_transcripts(video_id)
                first = next(iter(transcript_list))
                transcript_data = first.fetch()
        else:
            api = api_cls()
            try:
                fetched = api.fetch(video_id, languages=["en", "en-US", "en-GB"])
            except Exception:
                transcript_list = api.list(video_id)
                first = next(iter(transcript_list))
                fetched = first.fetch()
            transcript_data = [
                {"start": s.start, "duration": s.duration, "text": s.text}
                for s in fetched
            ]

        if transcript_data:
            segments: list[dict[str, Any]] = []
            texts: list[str] = []
            for item in transcript_data:
                txt = re.sub(r"\s+", " ", str(item.get("text", "")).replace("\n", " ")).strip()
                if not txt or txt in {"[Music]", "[Applause]"}:
                    continue
                start = float(item.get("start", 0.0))
                dur = float(item.get("duration", 0.0))
                segments.append({"start": start, "end": start + dur, "text": txt})
                texts.append(txt)

            if texts:
                return {
                    "title": title,
                    "source_ref": f"https://www.youtube.com/watch?v={video_id}",
                    "segments": segments,
                    "raw_text": " ".join(texts),
                    "method": "youtube-captions",
                }
    except Exception as exc:
        caption_error = f"{type(exc).__name__}: {exc}"

    # 2. Optional Cloud API fallback (Supadata free tier) when SUPADATA_API_KEY is configured
    supadata_key = os.environ.get("SUPADATA_API_KEY", "").strip()
    if supadata_key:
        try:
            supadata_res = _fetch_supadata_transcript(video_id, supadata_key)
            if supadata_res and supadata_res.get("raw_text"):
                return {
                    "title": title,
                    "source_ref": f"https://www.youtube.com/watch?v={video_id}",
                    "segments": supadata_res["segments"],
                    "raw_text": supadata_res["raw_text"],
                    "method": supadata_res["method"],
                }
        except Exception as exc:
            caption_error = f"{caption_error or ''} | Supadata error: {exc}".strip(" |")

    # 3. Fallback: download audio via yt-dlp and transcribe locally with faster-whisper
    try:
        import yt_dlp
    except ImportError as exc:
        if caption_error and any(
            k in caption_error.lower() for k in ("ipblocked", "requestblocked", "blocked", "429", "too many requests")
        ):
            raise RuntimeError(
                "YouTube blocked this cloud server IP from fetching captions. "
                "Add a free SUPADATA_API_KEY in Vercel Environment Variables to enable YouTube links 24/7, or run locally (run.ps1)."
            ) from exc
        raise RuntimeError(
            f"Could not fetch YouTube captions on cloud ({caption_error or 'unavailable'}). "
            "Add a free SUPADATA_API_KEY in Vercel Environment Variables, or use Paste Notes / PDF / 1-Click Demo."
        ) from exc

    with tempfile.TemporaryDirectory() as tmpdir:
        out_tmpl = os.path.join(tmpdir, "%(id)s.%(ext)s")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_tmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        watch_url = f"https://www.youtube.com/watch?v={video_id}"
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(watch_url, download=True)
            if info and info.get("title"):
                title = str(info["title"])
            downloaded_path = ydl.prepare_filename(info)

        if not os.path.exists(downloaded_path):
            files = list(Path(tmpdir).glob("*"))
            if not files:
                raise RuntimeError("Failed to download audio from YouTube for transcription.")
            downloaded_path = str(files[0])

        whisper_out = transcribe_media_file(downloaded_path)
        return {
            "title": title,
            "source_ref": watch_url,
            "segments": whisper_out["segments"],
            "raw_text": whisper_out["raw_text"],
            "method": f"yt-dlp+{whisper_out['method']}",
        }


def extract_text_from_upload(filename: str, content_bytes: bytes) -> dict[str, Any]:
    """Process an uploaded video, audio, PDF, or text file into text/segments."""
    suffix = Path(filename).suffix.lower()

    if suffix in TEXT_EXTENSIONS:
        raw_text = content_bytes.decode("utf-8", errors="replace").strip()
        return {
            "segments": None,
            "raw_text": raw_text,
            "method": "plain-text",
        }

    if suffix == ".pdf":
        from pypdf import PdfReader

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(content_bytes)
            tmp_path = tmp.name
        try:
            reader = PdfReader(tmp_path)
            pages = [page.extract_text() or "" for page in reader.pages]
            raw_text = "\n".join(pages).strip()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return {
            "segments": None,
            "raw_text": raw_text,
            "method": "pypdf-extract",
        }

    if suffix in VIDEO_EXTENSIONS or suffix in AUDIO_EXTENSIONS:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content_bytes)
            tmp_path = tmp.name
        try:
            result = transcribe_media_file(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        return result

    raise ValueError(
        f"Unsupported file type '{suffix}'. Supported: MP4, MKV, WEBM, MOV, MP3, WAV, M4A, PDF, TXT, MD."
    )
