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
    agent_profile_id: str = Query(default=None),
):
    """
    Analyze a session audio file against the baseline profile.

    - **mode=fast** (default): Windowed embedding comparison. ~5-10x faster on CPU.
    - **mode=full**: Full pyannote diarization. More accurate but slow on CPU.
    - **agent_profile_id**: Optional. If provided, also detect agent (Tara) voice.
    """
    baseline_profile = storage.get_profile(profile_id)
    if baseline_profile is None:
        raise HTTPException(status_code=404, detail="Baseline profile not found.")

    agent_baseline = None
    if agent_profile_id:
        agent_baseline = storage.get_agent_profile(agent_profile_id)

    original_filename = audio.filename or "session"
    audio_path = save_upload(audio)

    # Each session gets its own folder for speaker audio files
    session_id = str(uuid.uuid4())
    speaker_audio_dir = str(SPEAKER_AUDIO_DIR / session_id)

    try:
        if mode == "fast":
            result = await asyncio.to_thread(
                proctor.analyze_session_fast, str(audio_path), baseline_profile, speaker_audio_dir, agent_baseline
            )
        else:
            result = await asyncio.to_thread(
                proctor.analyze_session_full, str(audio_path), baseline_profile, speaker_audio_dir, agent_baseline
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to analyze session: {e}")
    finally:
        cleanup(audio_path)

    result["session_id"] = session_id
    result["filename"] = original_filename

    for label, path in result.pop("speaker_audio_paths", {}).items():
        storage.save_speaker_audio(session_id, label, path)
    for label, seg_map in result.pop("segment_audio_paths", {}).items():
        for seg_idx, path in seg_map.items():
            storage.save_segment_audio(session_id, label, int(seg_idx), path)

    storage.save_result(session_id, result)
    return AnalysisResult(**result)


@app.post("/api/session/{profile_id}/with-agent", response_model=AnalysisResult)
async def analyze_session_with_agent(
    profile_id: str,
    audio: UploadFile = File(...),
    transcript: UploadFile = File(...),
    mode: Literal["fast", "full"] = Query(default="fast"),
    remove_agent: bool = Query(default=False),
):
    """
    Analyze session audio with agent (Tara) voice detection.
    Upload both the session audio and the Retell transcript JSON.
    The agent baseline is extracted automatically from the transcript.

    - **remove_agent=false** (default): Analyze original audio, detect Tara voice via embedding.
    - **remove_agent=true**: Cut out agent segments before analysis, include timestamp mapping.
    """
    baseline_profile = storage.get_profile(profile_id)
    if baseline_profile is None:
        raise HTTPException(status_code=404, detail="Baseline profile not found.")

    original_filename = audio.filename or "session"
    audio_path = save_upload(audio)
    transcript_path = save_upload(transcript)

    session_id = str(uuid.uuid4())
    speaker_audio_dir = str(SPEAKER_AUDIO_DIR / session_id)

    try:
        # Extract agent baseline from transcript + session audio
        agent_baseline = await asyncio.to_thread(
            proctor.extract_agent_baseline, str(audio_path), str(transcript_path)
        )

        agent_profile_id = str(uuid.uuid4())
        storage.save_agent_profile(agent_profile_id, agent_baseline)

        # Optionally remove agent audio before analysis
        analysis_audio_path = str(audio_path)
        agent_mapping = None
        if remove_agent:
            from remove_agent_util import remove_agent_and_map
            mapping_result = await asyncio.to_thread(
                remove_agent_and_map, str(transcript_path), str(audio_path),
                str(audio_path.with_stem(audio_path.stem + "_no_agent"))
            )
            analysis_audio_path = mapping_result["output_audio"]
            agent_mapping = mapping_result["mapping"]

        if mode == "fast":
            result = await asyncio.to_thread(
                proctor.analyze_session_fast, analysis_audio_path, baseline_profile, speaker_audio_dir,
                None if remove_agent else agent_baseline
            )
        else:
            result = await asyncio.to_thread(
                proctor.analyze_session_full, analysis_audio_path, baseline_profile, speaker_audio_dir,
                None if remove_agent else agent_baseline
            )

        # If agent was removed, map timestamps back to original
        if agent_mapping:
            from remove_agent_util import map_to_original
            for sp in result.get("speakers", []):
                for seg in sp.get("segments", []):
                    seg["original_start"] = round(map_to_original(seg["start"], agent_mapping), 3)
                    seg["original_end"] = round(map_to_original(seg["end"], agent_mapping), 3)
            for fs in result.get("flagged_segments", []):
                fs["original_start"] = round(map_to_original(fs["start"], agent_mapping), 3)
                fs["original_end"] = round(map_to_original(fs["end"], agent_mapping), 3)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to analyze session: {e}")
    finally:
        cleanup(audio_path)
        cleanup(transcript_path)

    result["session_id"] = session_id
    result["filename"] = original_filename

    for label, path in result.pop("speaker_audio_paths", {}).items():
        storage.save_speaker_audio(session_id, label, path)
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
