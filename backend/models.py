from pydantic import BaseModel
from typing import Optional


class BaselineResponse(BaseModel):
    profile_id: str
    status: str
    duration_seconds: float


class Segment(BaseModel):
    start: float
    end: float
    similarity_score: float = 0.0
    index: int = 0


class SpeakerInfo(BaseModel):
    label: str
    is_baseline_match: bool
    similarity_score: float
    total_speaking_seconds: float
    segments: list[Segment]


class FlaggedSegment(BaseModel):
    start: float
    end: float
    speaker: str
    reason: str


class AnalysisResult(BaseModel):
    session_id: str
    total_speakers_detected: int
    total_duration_seconds: float
    baseline_speaker_label: Optional[str]
    speakers: list[SpeakerInfo]
    flagged_segments: list[FlaggedSegment]
