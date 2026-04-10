"""Utility to remove agent voice from audio and produce timestamp mapping."""

import json
import os
from pydub import AudioSegment


def map_to_original(shortened_timestamp: float, mapping: list[dict]) -> float:
    """Convert a timestamp from the shortened (agent-removed) audio back to the original audio timestamp."""
    for entry in mapping:
        if entry["output_start_sec"] <= shortened_timestamp <= entry["output_end_sec"]:
            offset = shortened_timestamp - entry["output_start_sec"]
            return entry["original_start_sec"] + offset
    if mapping:
        last = mapping[-1]
        offset = shortened_timestamp - last["output_end_sec"]
        return last["original_end_sec"] + offset
    return shortened_timestamp


def remove_agent_and_map(transcript_json_path: str, audio_path: str, output_path: str) -> dict:
    """Remove agent voice from audio (cut out segments) and return a timestamp mapping.

    Args:
        transcript_json_path: Path to Retell AI transcript JSON
        audio_path: Path to source audio file (WAV)
        output_path: Path for output audio file

    Returns:
        dict with mapping info including 'mapping' array and 'output_audio' path
    """
    with open(transcript_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    transcript = data["call"]["transcript_object"]

    agent_segments = []
    user_segments = []
    for entry in transcript:
        if not entry.get("words"):
            continue
        start_sec = entry["words"][0]["start"]
        end_sec = entry["words"][-1]["end"]
        if entry["role"] == "agent":
            agent_segments.append((start_sec, end_sec))
        elif entry["role"] == "user":
            user_segments.append((start_sec, end_sec))

    audio = AudioSegment.from_file(audio_path)
    total_original_duration_sec = len(audio) / 1000.0

    agent_segments.sort(key=lambda x: x[0])

    # Build non-agent intervals
    non_agent_intervals = []
    prev_end = 0.0
    for agent_start, agent_end in agent_segments:
        if agent_start > prev_end:
            non_agent_intervals.append((prev_end, agent_start))
        prev_end = max(prev_end, agent_end)
    if prev_end < total_original_duration_sec:
        non_agent_intervals.append((prev_end, total_original_duration_sec))

    # Concatenate non-agent audio
    output_audio = AudioSegment.empty()
    mapping = []
    output_cursor = 0.0

    for orig_start, orig_end in non_agent_intervals:
        start_ms = int(orig_start * 1000)
        end_ms = int(orig_end * 1000)
        chunk = audio[start_ms:end_ms]
        output_audio += chunk
        chunk_duration = len(chunk) / 1000.0
        mapping.append({
            "output_start_sec": round(output_cursor, 3),
            "output_end_sec": round(output_cursor + chunk_duration, 3),
            "original_start_sec": round(orig_start, 3),
            "original_end_sec": round(orig_end, 3),
        })
        output_cursor += chunk_duration

    output_audio.export(output_path, format="wav")

    return {
        "original_audio": audio_path,
        "output_audio": output_path,
        "total_original_duration_sec": round(total_original_duration_sec, 3),
        "total_output_duration_sec": round(len(output_audio) / 1000.0, 3),
        "total_agent_duration_sec": round(sum(e - s for s, e in agent_segments), 3),
        "mapping": mapping,
    }
