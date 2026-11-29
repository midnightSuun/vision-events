from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DetectionsPayloadDto(BaseModel):
    model_config = ConfigDict(extra="allow")

    label: str
    confidence: float


class DetectionResponseDto(BaseModel):
    id: int
    frame_id: str
    camera_id: str
    object_key: str
    detections: DetectionsPayloadDto
    created_at: datetime
