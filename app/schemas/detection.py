"""Detection request/response schemas and NGSI-LD payload builder."""
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PersonDetectionSchema(BaseModel):
    person_id: int
    track_id: str = ""
    bbox: List[int]
    confidence: float
    action: str = "unknown"
    face_detected: bool = False
    behavior_confidence: float = 0.0
    violation_detected: bool = False
    violation_type: Optional[str] = None
    violation_severity: Optional[str] = None
    violation_description: Optional[str] = None
    timestamp: str


class DetectionResponse(BaseModel):
    camera_id: str = "camera-01"
    detections: List[PersonDetectionSchema]
    violations: List[PersonDetectionSchema] = Field(default_factory=list)
    total_persons: int
    timestamp: str
    ngsi_ld_entities: Optional[List[Dict[str, Any]]] = None


class BatchDetectionResponse(BaseModel):
    batch_size: int
    results: List[Dict[str, Any]]
    timestamp: str


def build_ngsi_ld_entities(
    detections: List[Dict[str, Any]], camera_id: str
) -> List[Dict[str, Any]]:
    """Build NGSI-LD Person entities from raw detection dictionaries."""
    epoch = int(datetime.now(timezone.utc).timestamp())
    entities: List[Dict[str, Any]] = []

    for det in detections:
        entities.append(
            {
                "id": f"urn:ngsi-ld:Person:{camera_id}-person-{det['person_id']}-{epoch}",
                "type": "Person",
                "@context": [
                    "https://uri.etsi.org/ngsi-ld/v1/ngsi-ld-core-context.jsonld"
                ],
                "detectionConfidence": {
                    "type": "Property",
                    "value": det["confidence"],
                },
                "faceDetected": {
                    "type": "Property",
                    "value": det["face_detected"],
                },
                "bbox": {
                    "type": "Property",
                    "value": det["bbox"],
                },
                "action": {
                    "type": "Property",
                    "value": det.get("action", "unknown"),
                },
                "observedAt": {
                    "type": "Property",
                    "value": det["timestamp"],
                },
            }
        )

    return entities
