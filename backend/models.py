from pydantic import BaseModel
from typing import Optional


class BaselineResponse(BaseModel):
    profile_id: str
    status: str
    duration_seconds: float
    filename: str = ""


class FeatureScore(BaseModel):
    feature: str
    similarity: float
    weight: float
    weighted_contribution: float
    available: bool = True


class Segment(BaseModel):
    start: float
    end: float
    similarity_score: float = 0.0
    confidence_score: float = 0.0
    feature_breakdown: list[FeatureScore] = []
    index: int = 0


class SpeakerInfo(BaseModel):
    label: str
    is_baseline_match: bool
    similarity_score: float
    confidence_score: float = 0.0
    feature_breakdown: list[FeatureScore] = []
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
    confidence_threshold: float = 55.0
    filename: str = ""
    speakers: list[SpeakerInfo]
    flagged_segments: list[FlaggedSegment]
