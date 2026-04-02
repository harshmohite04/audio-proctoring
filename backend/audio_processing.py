import uuid
import logging
import time
import numpy as np
import librosa
import soundfile as sf
import torch
import noisereduce as nr
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import fcluster, linkage

from pyannote.audio import Pipeline, Inference, Model
from pyannote.core import Segment

logger = logging.getLogger("audio_proctor")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

SIMILARITY_THRESHOLD = 0.25   # lowered from 0.5 — same speaker in different conditions
MIN_SEGMENT_DURATION = 0.5    # seconds
WINDOW_SEC = 2.0              # fast mode: window size in seconds
WINDOW_STEP = 2.0             # fast mode: no overlap — speaker identity doesn't need it
RMS_SILENCE_THRESHOLD = 0.0125     # windows below this RMS are silence — skip entirely
MIN_FLAGGED_DURATION = 3.0    # ignore flagged segments shorter than this (noise bursts)
CLUSTER_DISTANCE_THRESHOLD = 0.8  # max cosine distance to group flagged windows as same speaker
SR = 16000


class AudioProctor:
    def __init__(self, hf_token: str):
        import huggingface_hub
        huggingface_hub.login(token=hf_token)

        # Auto-detect GPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        logger.info("Loading speaker embedding model...")
        self.embedding_model = Model.from_pretrained(
            "pyannote/wespeaker-voxceleb-resnet34-LM",
        )
        self.embedding_model = self.embedding_model.to(self.device)
        self.inference = Inference(self.embedding_model, window="whole", device=self.device)

        logger.info("Loading diarization pipeline...")
        self.diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
        )
        self.diarization_pipeline = self.diarization_pipeline.to(self.device)
        logger.info("Models loaded.")

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _load_audio(self, input_path: str) -> tuple[str, np.ndarray, float]:
        """
        Load any audio file → 16kHz mono WAV.
        Returns (wav_path, audio_array, duration_seconds).
        Audio is decoded exactly once.
        """
        wav_path = str(Path(input_path).with_suffix(".wav"))
        t0 = time.time()
        audio, _ = librosa.load(input_path, sr=SR, mono=True)
        # Noise cancellation: spectral subtraction to remove background hiss/hum
        audio = nr.reduce_noise(y=audio, sr=SR, stationary=False, prop_decrease=0.75)
        audio = audio.astype(np.float32)
        sf.write(wav_path, audio, SR)
        duration = len(audio) / SR
        logger.info(f"Audio load+convert+denoise: {time.time()-t0:.1f}s  ({duration:.1f}s audio)")
        return wav_path, audio, duration

    def _cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        emb1 = np.array(emb1).reshape(1, -1)
        emb2 = np.array(emb2).reshape(1, -1)
        distance = cdist(emb1, emb2, metric="cosine")[0][0]
        return float(1.0 - distance)

    def _waveform_dict(self, audio: np.ndarray) -> dict:
        """Wrap a numpy array as a pyannote-compatible waveform dict."""
        tensor = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)  # (1, T)
        return {"waveform": tensor, "sample_rate": SR}

    def save_speaker_audio(self, audio: np.ndarray, segments: list[dict], out_path: str) -> None:
        """Concatenate all segments for a speaker and write to a single WAV file."""
        chunks = []
        for seg in segments:
            start_s = int(seg["start"] * SR)
            end_s = int(seg["end"] * SR)
            chunk = audio[start_s:end_s]
            if len(chunk) > 0:
                chunks.append(chunk)
        if chunks:
            sf.write(out_path, np.concatenate(chunks), SR)

    def save_segment_audio(self, audio: np.ndarray, seg: dict, out_path: str) -> None:
        """Write a single segment's audio to a WAV file."""
        start_s = int(seg["start"] * SR)
        end_s = int(seg["end"] * SR)
        chunk = audio[start_s:end_s]
        if len(chunk) > 0:
            sf.write(out_path, chunk, SR)

    # -------------------------------------------------------------------------
    # Baseline
    # -------------------------------------------------------------------------

    def extract_baseline_embedding(self, audio_path: str) -> tuple[np.ndarray, float]:
        """Extract a speaker embedding from baseline audio. Returns (embedding, duration)."""
        wav_path, audio, duration = self._load_audio(audio_path)
        t0 = time.time()
        embedding = self.inference(self._waveform_dict(audio))
        logger.info(f"Baseline embedding extraction: {time.time()-t0:.1f}s")
        # cleanup converted wav if it differs from input
        if wav_path != audio_path:
            Path(wav_path).unlink(missing_ok=True)
        return np.array(embedding), duration

    # -------------------------------------------------------------------------
    # FAST mode: windowed embedding comparison (no full diarization)
    # -------------------------------------------------------------------------

    def analyze_session_fast(self, audio_path: str, baseline_embedding: np.ndarray, speaker_audio_dir: str = None) -> dict:
        """
        Fast analysis: slide a window over the audio, extract an embedding per window,
        compare to baseline. Flagged windows are clustered to estimate speaker count.
        ~5-10x faster than full diarization on CPU.
        """
        t_start = time.time()
        wav_path, audio, total_duration = self._load_audio(audio_path)

        window_samples = int(WINDOW_SEC * SR)
        step_samples = int(WINDOW_STEP * SR)
        total_samples = len(audio)

        logger.info(f"Fast mode: processing {total_duration:.1f}s audio in {WINDOW_SEC}s windows...")

        window_times: list[tuple[float, float]] = []
        window_sims: list[float] = []
        window_embs: list[np.ndarray] = []

        t_emb = time.time()
        step = 0
        while True:
            start_s = step * step_samples
            end_s = start_s + window_samples
            if start_s >= total_samples:
                break
            chunk = audio[start_s:min(end_s, total_samples)]
            if len(chunk) < SR * 0.5:  # skip chunks < 0.5s
                break

            # Skip silent windows — they produce unreliable embeddings
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if rms < RMS_SILENCE_THRESHOLD:
                logger.debug(f"Skipping silent window at {start_s/SR:.1f}s (RMS={rms:.4f})")
                step += 1
                continue

            emb = np.array(self.inference(self._waveform_dict(chunk)))
            sim = self._cosine_similarity(emb, baseline_embedding)
            t_start_sec = start_s / SR
            t_end_sec = min(end_s, total_samples) / SR
            window_times.append((t_start_sec, t_end_sec))
            window_sims.append(sim)
            window_embs.append(emb)
            step += 1

        logger.info(f"Windowed embedding extraction ({step} windows): {time.time()-t_emb:.1f}s")

        if not window_sims:
            return self._empty_result(total_duration)

        # Separate matched vs flagged windows
        matched_windows = [(t, s) for t, s in zip(window_times, window_sims) if s >= SIMILARITY_THRESHOLD]
        flagged_windows = [(t, s, e) for t, s, e in zip(window_times, window_sims, window_embs) if s < SIMILARITY_THRESHOLD]

        # Merge consecutive windows of the same type into segments
        baseline_segments = _merge_windows([t for t, _ in matched_windows])
        flagged_times = [t for t, _, _ in flagged_windows]

        # Drop flagged windows that belong to very short merged segments (noise bursts < MIN_FLAGGED_DURATION)
        raw_flagged_segments = _merge_windows(flagged_times)
        valid_flagged_segs = {(s, e) for s, e in raw_flagged_segments if (e - s) >= MIN_FLAGGED_DURATION}
        flagged_windows = [
            (t, s, e) for t, s, e in flagged_windows
            if any(seg_s <= t[0] and t[1] <= seg_e for seg_s, seg_e in valid_flagged_segs)
        ]

        # Cluster flagged windows to estimate distinct unknown speakers
        unknown_speaker_count = 0
        unknown_speaker_segments: dict[str, list] = {}

        if flagged_windows:
            flagged_embs = np.array([e for _, _, e in flagged_windows])
            if len(flagged_embs) == 1:
                unknown_speaker_count = 1
                labels = [0]
            else:
                try:
                    dist_matrix = cdist(flagged_embs, flagged_embs, metric="cosine")
                    Z = linkage(dist_matrix[np.triu_indices(len(dist_matrix), k=1)], method="average")
                    labels = fcluster(Z, t=CLUSTER_DISTANCE_THRESHOLD, criterion="distance").tolist()
                    unknown_speaker_count = len(set(labels))
                except Exception:
                    unknown_speaker_count = 1
                    labels = [0] * len(flagged_embs)

            for i, (t, _, _) in enumerate(flagged_windows):
                label = f"UNKNOWN_{labels[i]}"
                if label not in unknown_speaker_segments:
                    unknown_speaker_segments[label] = []
                unknown_speaker_segments[label].append(t)

        # Build a lookup: window midpoint → similarity score (for per-segment scoring)
        window_sim_map = [((t[0] + t[1]) / 2, s) for t, s in zip(window_times, window_sims)]

        def segment_avg_sim(seg_start: float, seg_end: float) -> float:
            """Average similarity of all windows whose midpoint falls within this segment."""
            sims = [s for mid, s in window_sim_map if seg_start <= mid <= seg_end]
            return round(float(np.mean(sims)), 4) if sims else 0.0

        # Build speaker list
        speakers = []

        # Baseline speaker
        baseline_total = sum(e - s for s, e in baseline_segments)
        if baseline_segments:
            speakers.append({
                "label": "SPEAKER_00",
                "is_baseline_match": True,
                "similarity_score": round(float(np.mean([s for _, s in matched_windows])), 4) if matched_windows else 0.0,
                "total_speaking_seconds": round(baseline_total, 2),
                "segments": [
                    {"start": round(s, 3), "end": round(e, 3), "similarity_score": segment_avg_sim(s, e), "index": i}
                    for i, (s, e) in enumerate(baseline_segments)
                ],
            })

        # Unknown speakers
        for label, times in unknown_speaker_segments.items():
            merged = _merge_windows(times)
            total_t = sum(e - s for s, e in merged)
            speakers.append({
                "label": label,
                "is_baseline_match": False,
                "similarity_score": round(float(np.mean([s for _, s, _ in flagged_windows])), 4) if flagged_windows else 0.0,
                "total_speaking_seconds": round(total_t, 2),
                "segments": [
                    {"start": round(s, 3), "end": round(e, 3), "similarity_score": segment_avg_sim(s, e), "index": i}
                    for i, (s, e) in enumerate(merged)
                ],
            })

        # Flagged segments
        flagged_segments = []
        for speaker_info in speakers:
            if not speaker_info["is_baseline_match"]:
                for seg in speaker_info["segments"]:
                    flagged_segments.append({
                        "start": seg["start"],
                        "end": seg["end"],
                        "speaker": speaker_info["label"],
                        "reason": "Unknown speaker detected",
                    })
        flagged_segments.sort(key=lambda x: x["start"])

        baseline_label = "SPEAKER_00" if baseline_segments else None
        total_speakers = len(speakers)

        # Save per-speaker and per-segment audio files
        speaker_audio_paths = {}
        segment_audio_paths: dict[str, dict[int, str]] = {}
        if speaker_audio_dir:
            Path(speaker_audio_dir).mkdir(parents=True, exist_ok=True)
            for sp in speakers:
                label = sp["label"]
                # Full speaker audio (all segments merged)
                out_path = str(Path(speaker_audio_dir) / f"{label}.wav")
                self.save_speaker_audio(audio, sp["segments"], out_path)
                speaker_audio_paths[label] = out_path
                # Individual segment audio
                segment_audio_paths[label] = {}
                for seg in sp["segments"]:
                    seg_path = str(Path(speaker_audio_dir) / f"{label}_seg_{seg['index']}.wav")
                    self.save_segment_audio(audio, seg, seg_path)
                    segment_audio_paths[label][seg["index"]] = seg_path

        logger.info(f"Fast analysis total: {time.time()-t_start:.1f}s | {total_speakers} speakers | {len(flagged_segments)} flagged segments")

        return {
            "session_id": str(uuid.uuid4()),
            "total_speakers_detected": total_speakers,
            "total_duration_seconds": round(total_duration, 2),
            "baseline_speaker_label": baseline_label,
            "speakers": speakers,
            "flagged_segments": flagged_segments,
            "speaker_audio_paths": speaker_audio_paths,
            "segment_audio_paths": segment_audio_paths,
        }

    # -------------------------------------------------------------------------
    # FULL mode: pyannote diarization (accurate but slow on CPU)
    # -------------------------------------------------------------------------

    def analyze_session_full(self, audio_path: str, baseline_embedding: np.ndarray, speaker_audio_dir: str = None) -> dict:
        """
        Full diarization using pyannote/speaker-diarization-3.1.
        More accurate but slow on CPU (~15-30 min for 25-min audio without GPU).
        """
        t_start = time.time()
        wav_path, audio, total_duration = self._load_audio(audio_path)
        audio_input = self._waveform_dict(audio)

        logger.info(f"Full diarization on {total_duration:.1f}s audio...")
        t0 = time.time()
        diarization = self.diarization_pipeline(audio_input, min_speakers=1, max_speakers=4)
        logger.info(f"Diarization: {time.time()-t0:.1f}s")

        # Group segments by speaker
        speaker_segments: dict[str, list[tuple[float, float]]] = {}
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            dur = turn.end - turn.start
            if dur < MIN_SEGMENT_DURATION:
                continue
            speaker_segments.setdefault(speaker, []).append((turn.start, turn.end))

        if not speaker_segments:
            return self._empty_result(total_duration)

        # Extract embedding per speaker (top-3 longest segments, averaged)
        t0 = time.time()
        speaker_embeddings: dict[str, np.ndarray] = {}
        for speaker, segs in speaker_segments.items():
            top_segs = sorted(segs, key=lambda s: s[1] - s[0], reverse=True)[:3]
            embs = []
            for start, end in top_segs:
                try:
                    chunk = audio[int(start * SR):int(end * SR)]
                    emb = np.array(self.inference(self._waveform_dict(chunk)))
                    embs.append(emb)
                except Exception as e:
                    logger.warning(f"Could not extract embedding for {speaker}: {e}")
            if embs:
                speaker_embeddings[speaker] = np.mean(embs, axis=0)
        logger.info(f"Per-speaker embedding extraction: {time.time()-t0:.1f}s")

        # Cosine similarity vs baseline
        speaker_similarities = {
            spk: self._cosine_similarity(emb, baseline_embedding)
            for spk, emb in speaker_embeddings.items()
        }

        baseline_speaker = max(speaker_similarities, key=speaker_similarities.get) if speaker_similarities else None

        speakers = []
        for speaker, segs in speaker_segments.items():
            sim = speaker_similarities.get(speaker, 0.0)
            is_match = sim >= SIMILARITY_THRESHOLD
            total_speaking = sum(e - s for s, e in segs)
            speakers.append({
                "label": speaker,
                "is_baseline_match": is_match,
                "similarity_score": round(sim, 4),
                "total_speaking_seconds": round(total_speaking, 2),
                "segments": [
                    {"start": round(s, 3), "end": round(e, 3), "similarity_score": round(sim, 4), "index": i}
                    for i, (s, e) in enumerate(segs)
                ],
            })

        flagged_segments = [
            {"start": seg["start"], "end": seg["end"], "speaker": sp["label"], "reason": "Unknown speaker detected"}
            for sp in speakers if not sp["is_baseline_match"]
            for seg in sp["segments"]
        ]
        flagged_segments.sort(key=lambda x: x["start"])

        # Save per-speaker and per-segment audio files
        speaker_audio_paths = {}
        segment_audio_paths: dict[str, dict[int, str]] = {}
        if speaker_audio_dir:
            Path(speaker_audio_dir).mkdir(parents=True, exist_ok=True)
            for sp in speakers:
                label = sp["label"]
                out_path = str(Path(speaker_audio_dir) / f"{label}.wav")
                self.save_speaker_audio(audio, sp["segments"], out_path)
                speaker_audio_paths[label] = out_path
                segment_audio_paths[label] = {}
                for seg in sp["segments"]:
                    seg_path = str(Path(speaker_audio_dir) / f"{label}_seg_{seg['index']}.wav")
                    self.save_segment_audio(audio, seg, seg_path)
                    segment_audio_paths[label][seg["index"]] = seg_path

        logger.info(f"Full analysis total: {time.time()-t_start:.1f}s")

        return {
            "session_id": str(uuid.uuid4()),
            "total_speakers_detected": len(speakers),
            "total_duration_seconds": round(total_duration, 2),
            "baseline_speaker_label": baseline_speaker,
            "speakers": speakers,
            "flagged_segments": flagged_segments,
            "speaker_audio_paths": speaker_audio_paths,
            "segment_audio_paths": segment_audio_paths,
        }

    def _empty_result(self, duration: float) -> dict:
        return {
            "session_id": str(uuid.uuid4()),
            "total_speakers_detected": 0,
            "total_duration_seconds": round(duration, 2),
            "baseline_speaker_label": None,
            "speakers": [],
            "flagged_segments": [],
        }


# -------------------------------------------------------------------------
# Utility
# -------------------------------------------------------------------------

def _merge_windows(window_times: list[tuple[float, float]], gap: float = 1.0) -> list[tuple[float, float]]:
    """Merge overlapping/adjacent time windows into contiguous segments."""
    if not window_times:
        return []
    sorted_windows = sorted(window_times, key=lambda x: x[0])
    merged = [sorted_windows[0]]
    for start, end in sorted_windows[1:]:
        if start <= merged[-1][1] + gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
