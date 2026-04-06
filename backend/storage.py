from typing import Optional

# In-memory store for baseline profiles and session results
_profiles: dict[str, dict] = {}
_agent_profiles: dict[str, dict] = {}
_results: dict[str, dict] = {}
# Maps session_id -> { speaker_label -> wav_file_path }
_speaker_audio: dict[str, dict[str, str]] = {}
# Maps session_id -> { speaker_label -> { segment_index -> wav_file_path } }
_segment_audio: dict[str, dict[str, dict[int, str]]] = {}


def save_profile(profile_id: str, profile: dict) -> None:
    _profiles[profile_id] = profile


def get_profile(profile_id: str) -> Optional[dict]:
    return _profiles.get(profile_id)


def save_agent_profile(profile_id: str, profile: dict) -> None:
    _agent_profiles[profile_id] = profile


def get_agent_profile(profile_id: str) -> Optional[dict]:
    return _agent_profiles.get(profile_id)


def save_result(session_id: str, result: dict) -> None:
    _results[session_id] = result


def get_result(session_id: str) -> Optional[dict]:
    return _results.get(session_id)


def save_speaker_audio(session_id: str, speaker_label: str, wav_path: str) -> None:
    if session_id not in _speaker_audio:
        _speaker_audio[session_id] = {}
    _speaker_audio[session_id][speaker_label] = wav_path


def get_speaker_audio(session_id: str, speaker_label: str) -> Optional[str]:
    return _speaker_audio.get(session_id, {}).get(speaker_label)


def get_all_speaker_audio(session_id: str) -> dict[str, str]:
    return _speaker_audio.get(session_id, {})


def save_segment_audio(session_id: str, speaker_label: str, seg_index: int, wav_path: str) -> None:
    _segment_audio.setdefault(session_id, {}).setdefault(speaker_label, {})[seg_index] = wav_path


def get_segment_audio(session_id: str, speaker_label: str, seg_index: int) -> Optional[str]:
    return _segment_audio.get(session_id, {}).get(speaker_label, {}).get(seg_index)
