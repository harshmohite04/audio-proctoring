import asyncio
import os
import uuid
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from dotenv import load_dotenv

from audio_processing import AudioProctor
from models import BaselineResponse, AnalysisResult
import storage

load_dotenv()

UPLOADS_DIR = Path(__file__).parent / "uploads"
SPEAKER_AUDIO_DIR = Path(__file__).parent / "speaker_audio"
UPLOADS_DIR.mkdir(exist_ok=True)
SPEAKER_AUDIO_DIR.mkdir(exist_ok=True)

proctor: AudioProctor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global proctor
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN environment variable is not set.")
    proctor = AudioProctor(hf_token=hf_token)
    yield
    for f in UPLOADS_DIR.iterdir():
        f.unlink(missing_ok=True)


app = FastAPI(title="Audio Proctoring API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def save_upload(upload: UploadFile) -> Path:
    suffix = Path(upload.filename).suffix if upload.filename else ".webm"
    dest = UPLOADS_DIR / f"{uuid.uuid4()}{suffix}"
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dest


def cleanup(audio_path: Path) -> None:
    audio_path.unlink(missing_ok=True)
    wav = audio_path.with_suffix(".wav")
    if wav != audio_path:
        wav.unlink(missing_ok=True)


@app.post("/api/baseline", response_model=BaselineResponse)
async def upload_baseline(audio: UploadFile = File(...)):
    original_filename = audio.filename or "baseline"
    audio_path = save_upload(audio)
    try:
        profile, duration = await asyncio.to_thread(
            proctor.extract_baseline_profile, str(audio_path)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process baseline audio: {e}")
    finally:
        cleanup(audio_path)

    profile_id = str(uuid.uuid4())
    storage.save_profile(profile_id, profile)

    return BaselineResponse(
        profile_id=profile_id,
        status="ok",
        duration_seconds=round(duration, 2),
        filename=original_filename,
    )


@app.post("/api/session/{profile_id}", response_model=AnalysisResult)
async def analyze_session(
    profile_id: str,
    audio: UploadFile = File(...),
    mode: Literal["fast", "full"] = Query(default="fast"),
):
    """
    Analyze a session audio file against the baseline profile.

    - **mode=fast** (default): Windowed embedding comparison. ~5-10x faster on CPU.
    - **mode=full**: Full pyannote diarization. More accurate but slow on CPU.
    """
    baseline_profile = storage.get_profile(profile_id)
    if baseline_profile is None:
        raise HTTPException(status_code=404, detail="Baseline profile not found.")

    original_filename = audio.filename or "session"
    audio_path = save_upload(audio)

    # Each session gets its own folder for speaker audio files
    session_id = str(uuid.uuid4())
    speaker_audio_dir = str(SPEAKER_AUDIO_DIR / session_id)

    try:
        if mode == "fast":
            result = await asyncio.to_thread(
                proctor.analyze_session_fast, str(audio_path), baseline_profile, speaker_audio_dir
            )
        else:
            result = await asyncio.to_thread(
                proctor.analyze_session_full, str(audio_path), baseline_profile, speaker_audio_dir
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to analyze session: {e}")
    finally:
        cleanup(audio_path)

    # Override the session_id so it matches the folder we created
    result["session_id"] = session_id
    result["filename"] = original_filename

    # Store speaker audio paths
    for label, path in result.pop("speaker_audio_paths", {}).items():
        storage.save_speaker_audio(session_id, label, path)

    # Store per-segment audio paths
    for label, seg_map in result.pop("segment_audio_paths", {}).items():
        for seg_idx, path in seg_map.items():
            storage.save_segment_audio(session_id, label, int(seg_idx), path)

    storage.save_result(session_id, result)
    return AnalysisResult(**result)


@app.get("/api/results/{session_id}", response_model=AnalysisResult)
async def get_results(session_id: str):
    result = storage.get_result(session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Session results not found.")
    return AnalysisResult(**result)


@app.get("/api/audio/{session_id}/{speaker_label}")
async def get_speaker_audio(session_id: str, speaker_label: str):
    """Download the merged audio for a specific speaker in a session."""
    wav_path = storage.get_speaker_audio(session_id, speaker_label)
    if not wav_path or not Path(wav_path).exists():
        raise HTTPException(status_code=404, detail="Speaker audio not found.")
    return FileResponse(
        wav_path,
        media_type="audio/wav",
        filename=f"{speaker_label}.wav",
    )


@app.get("/api/audio/{session_id}/{speaker_label}/seg/{seg_index}")
async def get_segment_audio(session_id: str, speaker_label: str, seg_index: int):
    """Stream audio for a specific segment of a speaker."""
    wav_path = storage.get_segment_audio(session_id, speaker_label, seg_index)
    if not wav_path or not Path(wav_path).exists():
        raise HTTPException(status_code=404, detail="Segment audio not found.")
    return FileResponse(
        wav_path,
        media_type="audio/wav",
        filename=f"{speaker_label}_seg_{seg_index}.wav",
    )


@app.get("/api/health")
async def health():
    return {"status": "ok", "models_loaded": proctor is not None}
