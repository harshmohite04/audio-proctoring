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
from scipy.signal import find_peaks

from pyannote.audio import Pipeline, Inference, Model
from pyannote.core import Segment

logger = logging.getLogger("audio_proctor")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

CONFIDENCE_THRESHOLD = 35





# 0-100 weighted confidence score threshold
MIN_SEGMENT_DURATION = 0.5    # seconds
WINDOW_SEC = 2.0              # fast mode: window size in seconds
WINDOW_STEP = 2.0             # fast mode: no overlap — speaker identity doesn't need it
RMS_SILENCE_THRESHOLD = 0.0125     # windows below this RMS are silence — skip entirely
MIN_FLAGGED_DURATION = 3.0    # ignore flagged segments shorter than this (noise bursts)
CLUSTER_DISTANCE_THRESHOLD = 0.8  # max cosine distance to group flagged windows as same speaker
SR = 16000

FEATURE_WEIGHTS = {
    "embedding": 0.40,
    "mfcc": 0.20,
    "pitch": 0.15,
    "speaking_rate": 0.10,
    "spectral": 0.08,
    "energy": 0.07,
}


def _extract_voice_features(audio: np.ndarray, sr: int = SR) -> dict:
    """Extract acoustic features from an audio array. Returns a dict of raw feature values."""
    features = {}

    # MFCC
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    features["mfcc_mean"] = np.nanmean(mfcc, axis=1)
    features["mfcc_std"] = np.nanstd(mfcc, axis=1)

    # Pitch (F0) via pyin
    try:
        f0, voiced_flag, _ = librosa.pyin(y=audio, fmin=50, fmax=500, sr=sr)
        voiced_f0 = f0[voiced_flag & ~np.isnan(f0)] if f0 is not None else np.array([])
        if len(voiced_f0) >= 5:
            features["pitch_mean"] = float(np.nanmean(voiced_f0))
            features["pitch_std"] = float(np.nanstd(voiced_f0))
            features["pitch_median"] = float(np.nanmedian(voiced_f0))
        else:
            features["pitch_mean"] = None
            features["pitch_std"] = None
            features["pitch_median"] = None
    except Exception:
        features["pitch_mean"] = None
        features["pitch_std"] = None
        features["pitch_median"] = None

    # Speaking rate (syllable nuclei per second via RMS energy peaks)
    duration = len(audio) / sr
    if duration >= 0.5:
        rms = librosa.feature.rms(y=audio, frame_length=512, hop_length=160)[0]
        if len(rms) > 0 and np.max(rms) > 0:
            rms_smooth = np.convolve(rms, np.ones(5) / 5, mode="same")
            threshold = float(np.mean(rms_smooth)) * 0.5
            peaks, _ = find_peaks(rms_smooth, distance=int(sr / 160 * 0.1), height=threshold)
            features["speaking_rate"] = float(len(peaks) / duration)
        else:
            features["speaking_rate"] = 0.0
    else:
        features["speaking_rate"] = None

    # Spectral centroid and rolloff
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, roll_percent=0.85)[0]
    features["spectral_centroid_mean"] = float(np.nanmean(centroid))
    features["spectral_centroid_std"] = float(np.nanstd(centroid))
    features["spectral_rolloff_mean"] = float(np.nanmean(rolloff))
    features["spectral_rolloff_std"] = float(np.nanstd(rolloff))

    # Energy variance
    rms_all = librosa.feature.rms(y=audio, frame_length=512, hop_length=160)[0]
    features["energy_variance"] = float(np.nanvar(rms_all))

    return features


def _compare_features(baseline: dict, segment: dict, baseline_emb: np.ndarray, segment_emb: np.ndarray) -> dict:
    """
    Compare baseline and segment feature dicts. Returns per-feature similarity scores (0-1).
    embedding_sim is passed in separately since embeddings are stored outside the features dict.
    """
    sims = {}

    # 1. Embedding similarity (cosine)
    emb1 = np.array(baseline_emb).reshape(1, -1)
    emb2 = np.array(segment_emb).reshape(1, -1)
    emb_sim = float(1.0 - cdist(emb1, emb2, metric="cosine")[0][0])
    sims["embedding"] = max(0.0, emb_sim)

    # 2. MFCC: euclidean distance of mean vectors → 1/(1+dist)
    if baseline.get("mfcc_mean") is not None and segment.get("mfcc_mean") is not None:
        dist = float(np.linalg.norm(np.array(baseline["mfcc_mean"]) - np.array(segment["mfcc_mean"])))
        sims["mfcc"] = 1.0 / (1.0 + dist)
    else:
        sims["mfcc"] = 0.5

    # 3. Pitch: proportional mean difference
    b_pitch = baseline.get("pitch_mean")
    s_pitch = segment.get("pitch_mean")
    if b_pitch is not None and s_pitch is not None and b_pitch > 0:
        sims["pitch"] = max(0.0, 1.0 - min(abs(b_pitch - s_pitch) / b_pitch, 1.0))
    else:
        sims["pitch"] = 0.5

    # 4. Speaking rate: proportional difference
    b_rate = baseline.get("speaking_rate")
    s_rate = segment.get("speaking_rate")
    if b_rate is not None and s_rate is not None:
        sims["speaking_rate"] = max(0.0, 1.0 - min(abs(b_rate - s_rate) / max(b_rate, 1.0), 1.0))
    else:
        sims["speaking_rate"] = 0.5

    # 5. Spectral: euclidean distance of (centroid_mean, rolloff_mean) / 1000
    b_cent = baseline.get("spectral_centroid_mean")
    s_cent = segment.get("spectral_centroid_mean")
    b_roll = baseline.get("spectral_rolloff_mean")
    s_roll = segment.get("spectral_rolloff_mean")
    if None not in (b_cent, s_cent, b_roll, s_roll):
        dist = float(np.linalg.norm(np.array([b_cent, b_roll]) - np.array([s_cent, s_roll])))
        sims["spectral"] = 1.0 / (1.0 + dist / 1000.0)
    else:
        sims["spectral"] = 0.5

    # 6. Energy variance: ratio-based difference
    b_var = baseline.get("energy_variance")
    s_var = segment.get("energy_variance")
    if b_var is not None and s_var is not None:
        sims["energy"] = max(0.0, 1.0 - min(abs(b_var - s_var) / max(b_var, 1e-6), 1.0))
    else:
        sims["energy"] = 0.5

    return sims


def _compute_confidence_score(feature_sims: dict) -> tuple[float, list[dict]]:
    """
    Compute a weighted confidence score (0-100) from per-feature similarities.
    Returns (score, breakdown_list).
    """
    score = 0.0
    breakdown = []
    for feature, weight in FEATURE_WEIGHTS.items():
        sim = feature_sims.get(feature, 0.5)
        contrib = sim * weight * 100.0
        score += contrib
        breakdown.append({
            "feature": feature,
            "similarity": round(sim, 4),
            "weight": weight,
            "weighted_contribution": round(contrib, 4),
            "available": feature_sims.get(feature) is not None,
        })
    return round(score, 2), breakdown


class AudioProctor:
    def __init__(self, hf_token: str):
        import os
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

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

    def extract_baseline_profile(self, audio_path: str) -> tuple[dict, float]:
        """Extract speaker embedding and acoustic features from baseline audio.
        Returns (profile_dict, duration) where profile_dict contains 'embedding' and 'features'."""
        wav_path, audio, duration = self._load_audio(audio_path)
        t0 = time.time()
        embedding = np.array(self.inference(self._waveform_dict(audio)))
        features = _extract_voice_features(audio)
        logger.info(f"Baseline profile extraction: {time.time()-t0:.1f}s")
        if wav_path != audio_path:
            Path(wav_path).unlink(missing_ok=True)
        return {"embedding": embedding, "features": features}, duration

    # -------------------------------------------------------------------------
    # FAST mode: windowed embedding comparison (no full diarization)
    # -------------------------------------------------------------------------

    def analyze_session_fast(self, audio_path: str, baseline_profile: dict, speaker_audio_dir: str = None) -> dict:
        """
        Fast analysis: slide a window over the audio, extract embedding and acoustic features
        per window, compute weighted confidence score vs baseline. Flagged windows are clustered
        to estimate speaker count.
        """
        t_start = time.time()
        wav_path, audio, total_duration = self._load_audio(audio_path)

        baseline_embedding = baseline_profile["embedding"]
        baseline_features = baseline_profile["features"]

        window_samples = int(WINDOW_SEC * SR)
        step_samples = int(WINDOW_STEP * SR)
        total_samples = len(audio)

        logger.info(f"Fast mode: processing {total_duration:.1f}s audio in {WINDOW_SEC}s windows...")

        window_times: list[tuple[float, float]] = []
        window_scores: list[float] = []   # confidence 0-100
        window_embs: list[np.ndarray] = []
        window_breakdowns: list[list[dict]] = []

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
            chunk_features = _extract_voice_features(chunk)
            feature_sims = _compare_features(baseline_features, chunk_features, baseline_embedding, emb)
            confidence, breakdown = _compute_confidence_score(feature_sims)

            t_start_sec = start_s / SR
            t_end_sec = min(end_s, total_samples) / SR
            window_times.append((t_start_sec, t_end_sec))
            window_scores.append(confidence)
            window_embs.append(emb)
            window_breakdowns.append(breakdown)
            step += 1

        logger.info(f"Windowed feature extraction ({step} windows): {time.time()-t_emb:.1f}s")

        if not window_scores:
            return self._empty_result(total_duration)

        # Separate matched vs flagged windows
        matched_windows = [(t, s, bd) for t, s, bd in zip(window_times, window_scores, window_breakdowns) if s >= CONFIDENCE_THRESHOLD]
        flagged_windows = [(t, s, e, bd) for t, s, e, bd in zip(window_times, window_scores, window_embs, window_breakdowns) if s < CONFIDENCE_THRESHOLD]

        # Merge consecutive windows of the same type into segments
        baseline_segments = _merge_windows([t for t, _, _ in matched_windows])
        flagged_times = [t for t, _, _, _ in flagged_windows]

        # Drop flagged windows that belong to very short merged segments (noise bursts < MIN_FLAGGED_DURATION)
        raw_flagged_segments = _merge_windows(flagged_times)
        valid_flagged_segs = {(s, e) for s, e in raw_flagged_segments if (e - s) >= MIN_FLAGGED_DURATION}
        flagged_windows = [
            (t, s, e, bd) for t, s, e, bd in flagged_windows
            if any(seg_s <= t[0] and t[1] <= seg_e for seg_s, seg_e in valid_flagged_segs)
        ]

        # Cluster flagged windows to estimate distinct unknown speakers
        unknown_speaker_count = 0
        unknown_speaker_segments: dict[str, list] = {}

        if flagged_windows:
            flagged_embs = np.array([e for _, _, e, _ in flagged_windows])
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

            for i, (t, _, _, _) in enumerate(flagged_windows):
                label = f"UNKNOWN_{labels[i]}"
                if label not in unknown_speaker_segments:
                    unknown_speaker_segments[label] = []
                unknown_speaker_segments[label].append(t)

        # Build a lookup: window midpoint → (confidence, breakdown)
        window_score_map = [((t[0] + t[1]) / 2, s, bd) for t, s, bd in zip(window_times, window_scores, window_breakdowns)]

        def segment_avg_confidence(seg_start: float, seg_end: float) -> tuple[float, float, list[dict]]:
            """Average confidence and breakdown of windows whose midpoint falls within this segment."""
            hits = [(s, bd) for mid, s, bd in window_score_map if seg_start <= mid <= seg_end]
            if not hits:
                return 0.0, 0.0, []
            avg_conf = round(float(np.mean([s for s, _ in hits])), 2)
            avg_sim = round(avg_conf / 100.0, 4)
            # Average each feature's similarity across windows
            all_features = [bd for _, bd in hits]
            avg_breakdown = []
            if all_features:
                feature_names = [item["feature"] for item in all_features[0]]
                for fname in feature_names:
                    sims_f = [next(item["similarity"] for item in bd if item["feature"] == fname) for bd in all_features]
                    weights_f = next(item["weight"] for item in all_features[0] if item["feature"] == fname)
                    avg_s = round(float(np.mean(sims_f)), 4)
                    avg_breakdown.append({
                        "feature": fname,
                        "similarity": avg_s,
                        "weight": weights_f,
                        "weighted_contribution": round(avg_s * weights_f * 100, 4),
                        "available": True,
                    })
            return avg_conf, avg_sim, avg_breakdown

        # Build speaker list
        speakers = []

        # Baseline speaker
        baseline_total = sum(e - s for s, e in baseline_segments)
        if baseline_segments:
            avg_conf = round(float(np.mean([s for _, s, _ in matched_windows])), 2) if matched_windows else 0.0
            avg_breakdown = matched_windows[0][2] if matched_windows else []
            speakers.append({
                "label": "SPEAKER_00",
                "is_baseline_match": True,
                "confidence_score": avg_conf,
                "similarity_score": round(avg_conf / 100.0, 4),
                "feature_breakdown": avg_breakdown,
                "total_speaking_seconds": round(baseline_total, 2),
                "segments": [
                    {
                        "start": round(s, 3),
                        "end": round(e, 3),
                        **dict(zip(["confidence_score", "similarity_score", "feature_breakdown"], segment_avg_confidence(s, e))),
                        "index": i,
                    }
                    for i, (s, e) in enumerate(baseline_segments)
                ],
            })

        # Unknown speakers
        for label, times in unknown_speaker_segments.items():
            merged = _merge_windows(times)
            total_t = sum(e - s for s, e in merged)
            avg_conf = round(float(np.mean([s for _, s, _, _ in flagged_windows])), 2) if flagged_windows else 0.0
            speakers.append({
                "label": label,
                "is_baseline_match": False,
                "confidence_score": avg_conf,
                "similarity_score": round(avg_conf / 100.0, 4),
                "feature_breakdown": [],
                "total_speaking_seconds": round(total_t, 2),
                "segments": [
                    {
                        "start": round(s, 3),
                        "end": round(e, 3),
                        **dict(zip(["confidence_score", "similarity_score", "feature_breakdown"], segment_avg_confidence(s, e))),
                        "index": i,
                    }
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
                out_path = str(Path(speaker_audio_dir) / f"{label}.wav")
                self.save_speaker_audio(audio, sp["segments"], out_path)
                speaker_audio_paths[label] = out_path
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
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "speakers": speakers,
            "flagged_segments": flagged_segments,
            "speaker_audio_paths": speaker_audio_paths,
            "segment_audio_paths": segment_audio_paths,
        }

    # -------------------------------------------------------------------------
    # FULL mode: pyannote diarization (accurate but slow on CPU)
    # -------------------------------------------------------------------------

    def analyze_session_full(self, audio_path: str, baseline_profile: dict, speaker_audio_dir: str = None) -> dict:
        """
        Full diarization using pyannote/speaker-diarization-3.1.
        More accurate but slow on CPU (~15-30 min for 25-min audio without GPU).
        """
        t_start = time.time()
        wav_path, audio, total_duration = self._load_audio(audio_path)
        audio_input = self._waveform_dict(audio)

        baseline_embedding = baseline_profile["embedding"]
        baseline_features = baseline_profile["features"]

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

        # Extract embedding and features per speaker (top-3 longest segments, averaged)
        t0 = time.time()
        speaker_embeddings: dict[str, np.ndarray] = {}
        speaker_features: dict[str, dict] = {}
        for speaker, segs in speaker_segments.items():
            top_segs = sorted(segs, key=lambda s: s[1] - s[0], reverse=True)[:3]
            embs = []
            feat_list = []
            for start, end in top_segs:
                try:
                    chunk = audio[int(start * SR):int(end * SR)]
                    emb = np.array(self.inference(self._waveform_dict(chunk)))
                    embs.append(emb)
                    feat_list.append(_extract_voice_features(chunk))
                except Exception as e:
                    logger.warning(f"Could not extract features for {speaker}: {e}")
            if embs:
                speaker_embeddings[speaker] = np.mean(embs, axis=0)
            if feat_list:
                # Average numeric features across top segments
                averaged = {}
                for key in feat_list[0]:
                    vals = [f[key] for f in feat_list if f[key] is not None]
                    if vals and isinstance(vals[0], np.ndarray):
                        averaged[key] = np.mean(vals, axis=0)
                    elif vals:
                        averaged[key] = float(np.mean(vals))
                    else:
                        averaged[key] = None
                speaker_features[speaker] = averaged
        logger.info(f"Per-speaker feature extraction: {time.time()-t0:.1f}s")

        # Multi-feature confidence score vs baseline
        speaker_scores: dict[str, tuple[float, list[dict]]] = {}
        for spk, emb in speaker_embeddings.items():
            feats = speaker_features.get(spk, {})
            feature_sims = _compare_features(baseline_features, feats, baseline_embedding, emb)
            confidence, breakdown = _compute_confidence_score(feature_sims)
            speaker_scores[spk] = (confidence, breakdown)

        baseline_speaker = max(speaker_scores, key=lambda k: speaker_scores[k][0]) if speaker_scores else None

        speakers = []
        for speaker, segs in speaker_segments.items():
            confidence, breakdown = speaker_scores.get(speaker, (0.0, []))
            is_match = confidence >= CONFIDENCE_THRESHOLD
            total_speaking = sum(e - s for s, e in segs)
            speakers.append({
                "label": speaker,
                "is_baseline_match": is_match,
                "confidence_score": round(confidence, 2),
                "similarity_score": round(confidence / 100.0, 4),
                "feature_breakdown": breakdown,
                "total_speaking_seconds": round(total_speaking, 2),
                "segments": [
                    {
                        "start": round(s, 3),
                        "end": round(e, 3),
                        "confidence_score": round(confidence, 2),
                        "similarity_score": round(confidence / 100.0, 4),
                        "feature_breakdown": breakdown,
                        "index": i,
                    }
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
            "confidence_threshold": CONFIDENCE_THRESHOLD,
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
            "confidence_threshold": CONFIDENCE_THRESHOLD,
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
