"""
Analyze audio with agent (Tara) voice detection.

Creates a baseline embedding for the agent voice from known transcript segments,
then compares unknown speakers against both the user baseline and the agent baseline.
Speakers matching Tara's voice are labeled accordingly.
Segments <= 2 seconds get a can_be_ignored flag.
"""
#   # Remove agent with mapping
#   python split/remove_agent.py

#   # Analyze with Tara detection
#   python split/analyze_with_agent_detection.py \
#     --audio 3_voice.wav \
#     --transcript agent_..._3_voice.json \
#     --baseline "Neil Baseline 30sec.mp3" \
#     --output result.json

import sys
import json
import argparse
import numpy as np
import librosa
from pathlib import Path

# Import from backend
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))
from audio_processing import AudioProctor, _extract_voice_features, SR


def extract_agent_baseline(proctor: AudioProctor, audio_path: str, transcript_json_path: str) -> dict:
    """
    Extract the agent (Tara) voice baseline from known agent segments in the Retell transcript.
    Returns a profile dict with 'embedding' and 'features' — same structure as extract_baseline_profile().
    """
    with open(transcript_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    transcript = data["call"]["transcript_object"]

    # Collect agent segments with word-level timestamps
    agent_segments = []
    for entry in transcript:
        if entry["role"] == "agent" and entry.get("words"):
            start_sec = entry["words"][0]["start"]
            end_sec = entry["words"][-1]["end"]
            duration = end_sec - start_sec
            if duration >= 0.5:
                agent_segments.append((start_sec, end_sec, duration))

    if not agent_segments:
        raise ValueError("No agent segments found in transcript")

    # Select top 5 longest segments for a robust embedding
    agent_segments.sort(key=lambda x: x[2], reverse=True)
    top_segments = agent_segments[:5]
    print(f"Using {len(top_segments)} agent segments for Tara baseline (longest: {top_segments[0][2]:.1f}s)")

    # Load audio
    audio, _ = librosa.load(audio_path, sr=SR, mono=True)
    audio = audio.astype(np.float32)

    embeddings = []
    feature_list = []
    for start_sec, end_sec, dur in top_segments:
        start_sample = int(start_sec * SR)
        end_sample = int(end_sec * SR)
        chunk = audio[start_sample:end_sample]
        if len(chunk) < SR * 0.5:
            continue
        try:
            emb = np.array(proctor.inference(proctor._waveform_dict(chunk)))
            feats = _extract_voice_features(chunk)
            embeddings.append(emb)
            feature_list.append(feats)
        except Exception as e:
            print(f"  Warning: failed to extract from segment {start_sec:.1f}-{end_sec:.1f}s: {e}")

    if not embeddings:
        raise ValueError("Could not extract any agent embeddings")

    # Average embeddings
    avg_embedding = np.mean(embeddings, axis=0)

    # Average features
    avg_features = {}
    for key in feature_list[0]:
        vals = [f[key] for f in feature_list if f[key] is not None]
        if vals and isinstance(vals[0], np.ndarray):
            avg_features[key] = np.mean(vals, axis=0)
        elif vals:
            avg_features[key] = float(np.mean(vals))
        else:
            avg_features[key] = None

    print(f"Agent (Tara) baseline extracted: embedding shape {avg_embedding.shape}")
    return {"embedding": avg_embedding, "features": avg_features}


def analyze_with_agent_detection(
    proctor: AudioProctor,
    audio_path: str,
    user_baseline: dict,
    agent_baseline: dict,
    speaker_audio_dir: str = None,
) -> dict:
    """
    Run fast analysis, then compare unknown speakers against the agent (Tara) baseline.
    - Speakers matching Tara are relabeled as 'tara'
    - Segments <= 2s get can_be_ignored = True
    """
    # Run analysis with agent baseline — backend now handles Tara detection and can_be_ignored
    result = proctor.analyze_session_fast(audio_path, user_baseline, speaker_audio_dir, agent_baseline)
    return result


def main():
    parser = argparse.ArgumentParser(description="Analyze audio with agent (Tara) voice detection")
    parser.add_argument("--audio", required=True, help="Path to session audio file")
    parser.add_argument("--transcript", required=True, help="Path to Retell AI transcript JSON")
    parser.add_argument("--baseline", required=True, help="Path to user baseline audio")
    parser.add_argument("--output", default="analysis_result.json", help="Output JSON path")
    parser.add_argument("--speaker-dir", default=None, help="Directory to save per-speaker audio")
    args = parser.parse_args()

    # Default speaker dir next to audio file
    if args.speaker_dir is None:
        args.speaker_dir = str(Path(args.audio).parent / "speaker_audio_out")

    print("Initializing AudioProctor...")
    proctor = AudioProctor()

    # Extract agent (Tara) baseline from transcript
    print("\n--- Extracting Agent (Tara) baseline ---")
    agent_baseline = extract_agent_baseline(proctor, args.audio, args.transcript)

    # Extract user baseline
    print("\n--- Extracting User baseline ---")
    user_baseline, baseline_duration = proctor.extract_baseline_profile(args.baseline)
    print(f"User baseline: {baseline_duration:.1f}s")

    # Run analysis with agent detection
    print("\n--- Analyzing session ---")
    result = analyze_with_agent_detection(
        proctor, args.audio, user_baseline, agent_baseline, args.speaker_dir
    )

    # Write result (convert numpy arrays to lists for JSON serialization)
    def make_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        return obj

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(make_serializable(result), f, indent=2)
    print(f"\nResult saved to {args.output}")

    # Print summary
    print("\n--- Summary ---")
    print(f"Total speakers: {result['total_speakers_detected']}")
    for sp in result["speakers"]:
        match_type = "baseline" if sp["is_baseline_match"] else ("tara" if sp.get("is_agent_match") else "unknown")
        print(f"  {sp['label']}: {match_type} | {sp['total_speaking_seconds']:.1f}s | conf={sp['confidence_score']:.1f}")
    print(f"Flagged segments: {len(result['flagged_segments'])}")
    ignored = sum(1 for s in result["flagged_segments"] if s.get("can_be_ignored"))
    print(f"  Can be ignored (<=2s): {ignored}")


if __name__ == "__main__":
    main()
