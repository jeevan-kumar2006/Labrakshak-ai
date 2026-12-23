"""
LabRakshak AI - Kannada Neural TTS & Bilingual Kannada/English/Kanglish STT Router
- GET  /api/tts/kn?text=... -> Microsoft Edge TTS (kn-IN-SapnaNeural / kn-IN-GaganNeural)
  with MD5 disk caching in tts_cache/ and strict sanitize_kannada_speech()
- POST /api/stt/kn          -> Bilingual Speech-to-Text:
    1. Gemini multimodal audio (if GEMINI_API_KEY is set) preserving Kannada in Kannada script
       and English words in English script
    2. Local open-source fallback: AI4Bharat IndicConformer (if installed) OR faster-whisper
       with language=None (auto-detect, NEVER forcing language="kn") + bilingual initial_prompt
    3. Graceful unavailable response so frontend falls back cleanly
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import edge_tts
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None  # type: ignore
    genai_types = None  # type: ignore

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None  # type: ignore

try:
    import torch
except ImportError:
    torch = None  # type: ignore

try:
    from . import config
    from .voice_brain import sanitize_kannada_speech
except ImportError:
    import config  # type: ignore
    from voice_brain import sanitize_kannada_speech  # type: ignore


# ---------------------------------------------------------------------------
# Kannada Neural TTS Config & MD5 Cache
# ---------------------------------------------------------------------------
AVAILABLE_KN_VOICES = {
    "sapna": "kn-IN-SapnaNeural",
    "gagan": "kn-IN-GaganNeural",
    "kn-IN-SapnaNeural": "kn-IN-SapnaNeural",
    "kn-IN-GaganNeural": "kn-IN-GaganNeural",
}

DEFAULT_KN_VOICE: str = os.getenv("KN_TTS_VOICE", "kn-IN-SapnaNeural").strip()
WHISPER_MODEL_NAME: str = os.getenv("WHISPER_MODEL", "small").strip()
BILINGUAL_INITIAL_PROMPT = (
    "LabRakshak, suspicious mode, turn on, turn off, alert, fan, relay, buzzer, "
    "ತಾಪಮಾನ, ಅನಿಲ, ಅನುಮಾನಾಸ್ಪದ ಮೋಡ್, ಆನ್, ಆಫ್"
)

TTS_CACHE_DIR = Path(__file__).resolve().parent.parent / "tts_cache"
TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_file_locks: Dict[str, asyncio.Lock] = {}
_whisper_lock = threading.Lock()
_whisper_model: Optional[Any] = None

router = APIRouter(tags=["Kannada Voice"])


def _resolve_voice(voice_param: str | None) -> str:
    if not voice_param:
        return DEFAULT_KN_VOICE
    return AVAILABLE_KN_VOICES.get(voice_param.strip(), DEFAULT_KN_VOICE)


def _cache_path_for(voice: str, text: str) -> Path:
    digest = hashlib.md5(f"{voice}:{text}".encode("utf-8")).hexdigest()
    return TTS_CACHE_DIR / f"{digest}.mp3"


@router.get("/api/tts/kn")
async def tts_kannada(
    text: str = Query(..., min_length=1, max_length=600, description="Kannada text to synthesize"),
    voice: str | None = Query(
        default=None,
        description="Optional voice: kn-IN-SapnaNeural (default), kn-IN-GaganNeural, sapna, or gagan",
    ),
) -> FileResponse:
    cleaned_text = sanitize_kannada_speech(text)
    if not cleaned_text:
        raise HTTPException(status_code=400, detail="Query parameter 'text' cannot be empty")

    selected_voice = _resolve_voice(voice)
    mp3_path = _cache_path_for(selected_voice, cleaned_text)

    if not mp3_path.exists() or mp3_path.stat().st_size == 0:
        lock_key = mp3_path.name
        lock = _file_locks.setdefault(lock_key, asyncio.Lock())
        async with lock:
            if not mp3_path.exists() or mp3_path.stat().st_size == 0:
                tmp_path = mp3_path.with_suffix(".tmp.mp3")
                try:
                    communicate = edge_tts.Communicate(
                        text=cleaned_text,
                        voice=selected_voice,
                    )
                    await communicate.save(str(tmp_path))
                    tmp_path.replace(mp3_path)
                except Exception as exc:
                    if tmp_path.exists():
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
                    raise HTTPException(
                        status_code=503,
                        detail=f"Kannada TTS generation failed: {exc}",
                    )

    return FileResponse(
        path=str(mp3_path),
        media_type="audio/mpeg",
        filename=mp3_path.name,
        headers={"Cache-Control": "public, max-age=86400"},
    )


# ---------------------------------------------------------------------------
# Bilingual STT: Gemini Multimodal -> Local faster-whisper (auto-language)
# ---------------------------------------------------------------------------
def _get_whisper_model() -> Optional[Any]:
    global _whisper_model
    if WhisperModel is None:
        return None
    with _whisper_lock:
        if _whisper_model is not None:
            return _whisper_model
        use_cuda = bool(torch is not None and torch.cuda.is_available())
        device = "cuda" if use_cuda else "cpu"
        compute_type = "float16" if use_cuda else "int8"
        try:
            print(
                f"[LabRakshak STT] Loading faster-whisper '{WHISPER_MODEL_NAME}' "
                f"on {device} ({compute_type}, auto-language)..."
            )
            _whisper_model = WhisperModel(
                WHISPER_MODEL_NAME,
                device=device,
                compute_type=compute_type,
            )
            return _whisper_model
        except Exception as exc:
            if use_cuda:
                try:
                    print(
                        f"[LabRakshak STT] CUDA whisper init failed ({exc}); retrying CPU int8..."
                    )
                    _whisper_model = WhisperModel(
                        WHISPER_MODEL_NAME,
                        device="cpu",
                        compute_type="int8",
                    )
                    return _whisper_model
                except Exception as cpu_exc:
                    print(f"[LabRakshak STT] CPU whisper init failed: {cpu_exc}")
            else:
                print(f"[LabRakshak STT] Whisper init failed: {exc}")
            return None


def _transcribe_with_gemini(audio_bytes: bytes, mime_type: str) -> Optional[str]:
    if not config.GEMINI_API_KEY or genai is None or genai_types is None:
        return None
    try:
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        prompt = (
            "Transcribe this audio accurately. The speaker may use Kannada, English, "
            "or mixed Kanglish lab commands (e.g., suspicious mode, fan, relay, buzzer, "
            "alert off, turn it off, temperature, gas). Output Kannada speech in Kannada "
            "script and English words in English script. Return ONLY the exact transcript, nothing else."
        )
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=[
                prompt,
                genai_types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            ],
        )
        raw = (getattr(response, "text", None) or "").strip()
        return raw if raw else None
    except Exception as exc:
        print(f"[LabRakshak STT] Gemini audio transcription failed ({exc}); trying local fallback.")
        return None


def _transcribe_with_whisper(audio_bytes: bytes, suffix: str) -> Optional[str]:
    model = _get_whisper_model()
    if model is None:
        return None

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        # language=None enables automatic Kannada/English detection so English/Kanglish
        # commands are NOT phonetically mangled into Kannada script.
        segments, _info = model.transcribe(
            tmp_path,
            language=None,
            initial_prompt=BILINGUAL_INITIAL_PROMPT,
            vad_filter=True,
            beam_size=2,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
        return text if text else None
    except Exception as exc:
        print(f"[LabRakshak STT] faster-whisper transcription failed: {exc}")
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@router.post("/api/stt/kn")
async def stt_kannada(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Bilingual Kannada + English/Kanglish STT (Gemini -> faster-whisper auto-lang -> fallback)."""
    t0 = time.perf_counter()
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")

    mime_type = (file.content_type or "audio/webm").split(";")[0].strip()
    filename = file.filename or "audio.webm"
    suffix = Path(filename).suffix or (".wav" if "wav" in mime_type else ".webm")

    # 1. Primary: Gemini multimodal audio (if GEMINI_API_KEY is configured)
    if config.GEMINI_API_KEY and genai is not None:
        transcript = await asyncio.to_thread(_transcribe_with_gemini, audio_bytes, mime_type)
        if transcript:
            return {
                "transcript": transcript,
                "source": "gemini",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

    # 2. Local open-source fallback: faster-whisper (auto-language + bilingual prompt)
    transcript = await asyncio.to_thread(_transcribe_with_whisper, audio_bytes, suffix)
    if transcript is not None:
        return {
            "transcript": transcript,
            "source": "faster-whisper",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # 3. Graceful fallback signal for browser Web Speech API
    return {
        "transcript": "",
        "source": "unavailable",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
