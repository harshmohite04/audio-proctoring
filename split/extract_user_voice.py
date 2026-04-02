import json
import subprocess
import os
import tempfile

JSON_FILE = "agent_9374460fd997887e966c74b8d5_call_ecd3251a5662df33fc184446ebe_3_voice.json"
AUDIO_FILE = "3_voice.wav"
OUTPUT_FILE = "3_voice_user_only.wav"
TEMP_DIR = "temp_segments"

def main():
    print("Loading JSON...")
    with open(JSON_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    segments = data["call"]["transcript_object"]
    user_segs = [s for s in segments if s["role"] == "user" and s.get("words")]

    # Get audio duration via ffprobe
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", AUDIO_FILE],
        capture_output=True, text=True
    )
    probe = json.loads(result.stdout)
    audio_duration = float(probe["streams"][0]["duration"])
    print(f"Audio duration: {audio_duration:.3f}s")

    # Filter to segments within the audio file
    valid_segs = []
    for s in user_segs:
        start = s["words"][0]["start"]
        end = s["words"][-1]["end"]
        if start < audio_duration:
            end = min(end, audio_duration)
            valid_segs.append((start, end, s["content"][:50]))

    print(f"User segments within audio: {len(valid_segs)} / {len(user_segs)}")

    # Create temp directory for segment files
    os.makedirs(TEMP_DIR, exist_ok=True)

    segment_files = []
    for i, (start, end, text) in enumerate(valid_segs):
        seg_file = os.path.join(TEMP_DIR, f"seg_{i:03d}.wav")
        duration = end - start
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start:.6f}",
            "-t", f"{duration:.6f}",
            "-i", AUDIO_FILE,
            "-c", "copy",
            seg_file
        ]
        subprocess.run(cmd, capture_output=True)
        segment_files.append(seg_file)
        print(f"  [{i+1:02d}] {start:.2f}s - {end:.2f}s | {text}")

    # Write concat list file
    concat_list = os.path.join(TEMP_DIR, "concat_list.txt")
    with open(concat_list, "w") as f:
        for seg_file in segment_files:
            abs_path = os.path.abspath(seg_file).replace("\\", "/")
            f.write(f"file '{abs_path}'\n")

    # Concatenate all segments
    print(f"\nConcatenating {len(segment_files)} segments...")
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", concat_list,
        "-c", "copy",
        OUTPUT_FILE
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ffmpeg error:", result.stderr[-500:])
    else:
        print(f"Done! Output: {OUTPUT_FILE}")

    # Cleanup temp files
    for f in segment_files:
        os.remove(f)
    os.remove(concat_list)
    os.rmdir(TEMP_DIR)

if __name__ == "__main__":
    main()
