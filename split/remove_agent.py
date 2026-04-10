import json
import os
from pydub import AudioSegment

JSON_FILE = "1041.json"
AUDIO_FILE = "1041_call_97f99d402cee35f4f427d8b462a.wav"
OUTPUT_FILE = "recording_no_agent_1041_voice.wav"


def map_to_original(shortened_timestamp: float, mapping: list[dict]) -> float:
    """Convert a timestamp from the shortened (agent-removed) audio back to the original audio timestamp."""
    for entry in mapping:
        if entry["output_start_sec"] <= shortened_timestamp <= entry["output_end_sec"]:
            offset = shortened_timestamp - entry["output_start_sec"]
            return entry["original_start_sec"] + offset
    # If past all mappings, extrapolate from the last entry
    if mapping:
        last = mapping[-1]
        offset = shortened_timestamp - last["output_end_sec"]
        return last["original_end_sec"] + offset
    return shortened_timestamp


def remove_agent_and_map(json_file: str, audio_file: str, output_file: str) -> dict:
    """Remove agent voice from audio (cut out segments) and return a timestamp mapping."""
    print("Loading JSON...")
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    transcript = data["call"]["transcript_object"]

    # Collect agent and user time ranges from word-level timestamps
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

    print(f"Found {len(agent_segments)} agent segments and {len(user_segments)} user segments.")

    print("Loading audio...")
    audio = AudioSegment.from_wav(audio_file)
    total_original_duration_sec = len(audio) / 1000.0

    # Sort agent segments by start time
    agent_segments.sort(key=lambda x: x[0])

    # Build non-agent intervals (the parts we keep)
    non_agent_intervals = []
    prev_end = 0.0
    for agent_start, agent_end in agent_segments:
        if agent_start > prev_end:
            non_agent_intervals.append((prev_end, agent_start))
        prev_end = max(prev_end, agent_end)
    # Trailing audio after last agent segment
    if prev_end < total_original_duration_sec:
        non_agent_intervals.append((prev_end, total_original_duration_sec))

    # Concatenate non-agent audio chunks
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

    total_output_duration_sec = len(output_audio) / 1000.0
    total_agent_duration = sum(e - s for s, e in agent_segments)
    total_user_duration = sum(e - s for s, e in user_segments)

    print(f"Original: {total_original_duration_sec:.1f}s -> Output: {total_output_duration_sec:.1f}s (cut {total_agent_duration:.1f}s agent audio)")

    print(f"Exporting to {output_file}...")
    output_audio.export(output_file, format="wav")

    result = {
        "original_audio": audio_file,
        "output_audio": output_file,
        "total_original_duration_sec": round(total_original_duration_sec, 3),
        "total_output_duration_sec": round(total_output_duration_sec, 3),
        "total_agent_duration_sec": round(total_agent_duration, 3),
        "total_user_duration_sec": round(total_user_duration, 3),
        "agent_segments": [
            {"start_sec": round(s, 3), "end_sec": round(e, 3), "duration_sec": round(e - s, 3)}
            for s, e in agent_segments
        ],
        "user_segments": [
            {"start_sec": round(s, 3), "end_sec": round(e, 3), "duration_sec": round(e - s, 3)}
            for s, e in user_segments
        ],
        "mapping": mapping,
    }

    # Write mapping JSON
    stem = os.path.splitext(output_file)[0]
    mapping_file = f"{stem}_mapping.json"
    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Mapping saved to {mapping_file}")

    print("Done! Agent voice has been cut out.")
    return result


def main():
    remove_agent_and_map(JSON_FILE, AUDIO_FILE, OUTPUT_FILE)


if __name__ == "__main__":
    main()
