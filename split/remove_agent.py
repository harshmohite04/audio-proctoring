import json
from pydub import AudioSegment
from pydub.generators import Sine

JSON_FILE = "agent_9374460fd997887e966c74b8d5_call_ecd3251a5662df33fc184446ebe_3_voice.json"
AUDIO_FILE = "3_voice.wav"
OUTPUT_FILE = "recording_no_agent_3_voice.wav"

def main():
    print("Loading JSON...")
    with open(JSON_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    transcript = data["call"]["transcript_object"]

    # Collect agent time ranges from word-level timestamps
    agent_segments = []
    for entry in transcript:
        if entry["role"] == "agent" and entry.get("words"):
            start_sec = entry["words"][0]["start"]
            end_sec = entry["words"][-1]["end"]
            agent_segments.append((start_sec, end_sec))

    print(f"Found {len(agent_segments)} agent segments to silence.")

    print("Loading audio (this may take a moment for large files)...")
    audio = AudioSegment.from_wav(AUDIO_FILE)

    # Silence each agent segment (replace with silence of the same duration)
    for start_sec, end_sec in agent_segments:
        start_ms = int(start_sec * 1000)
        end_ms = int(end_sec * 1000)
        duration_ms = end_ms - start_ms
        silence = AudioSegment.silent(duration=duration_ms, frame_rate=audio.frame_rate)
        audio = audio[:start_ms] + silence + audio[end_ms:]

    print(f"Exporting to {OUTPUT_FILE}...")
    audio.export(OUTPUT_FILE, format="wav")
    print("Done! Agent voice has been silenced.")

if __name__ == "__main__":
    main()
