"""
gRPC Server Implementation for SmartEyes DetectionService (Port 50051).
Implements: DetectPerson, DetectFace, RecognizeFace (placeholder),
AnalyzeBehavior, FullAnalysis, and HealthCheck.
"""
from concurrent import futures
import logging
from typing import Any, Dict, List, Optional

import grpc

from app.core.config import settings
from app.core.logging import configure_logging
from app.core.utils import decode_image, utc_now_iso
from app.services.behavior_analyzer import action_to_behavior_type
from app.services.detection_pipeline import (
    DetectionPipeline,
    get_detection_service,
    release_detection_service,
)
from app.services.face_detector import FaceDetector, get_face_detector
from proto import detection_service_pb2, detection_service_pb2_grpc

logger = logging.getLogger(__name__)


def _bbox_msg(bbox: List[int]) -> detection_service_pb2.BoundingBox:
    """Convert [x1, y1, x2, y2] list to BoundingBox proto message."""
    return detection_service_pb2.BoundingBox(
        x1=int(bbox[0]),
        y1=int(bbox[1]),
        x2=int(bbox[2]),
        y2=int(bbox[3]),
    )


def _person_detection_msg(det: Dict[str, Any]) -> detection_service_pb2.PersonDetection:
    """Convert detection dictionary to PersonDetection proto message."""
    return detection_service_pb2.PersonDetection(
        person_id=int(det.get("person_id", 0)),
        bbox=_bbox_msg(det["bbox"]),
        confidence=float(det.get("confidence", 0.0)),
        face_detected=bool(det.get("face_detected", False)),
        timestamp=det.get("timestamp") or utc_now_iso(),
        track_id=det.get("track_id", ""),
        action=det.get("action", "unknown"),
        violation_detected=bool(det.get("violation_detected", False)),
        violation_type=det.get("violation_type") or "",
        violation_severity=det.get("violation_severity") or "",
        violation_description=det.get("violation_description") or "",
    )


class DetectionServicer(detection_service_pb2_grpc.DetectionServiceServicer):
    """gRPC servicer delegating inference to DetectionPipeline and lazy FaceDetector."""

    def __init__(
        self,
        detection_service: Optional[DetectionPipeline] = None,
        face_detector: Optional[FaceDetector] = None,
    ) -> None:
        logger.info("Initializing gRPC DetectionServicer...")
        self.detection_service = detection_service or get_detection_service()
        # Lazy-loaded on first DetectFace RPC to avoid ~500MB RAM overhead at startup
        self._face_detector = face_detector
        logger.info("gRPC DetectionServicer ready")

    @property
    def face_detector(self) -> FaceDetector:
        if self._face_detector is None:
            self._face_detector = get_face_detector()
        return self._face_detector

    def DetectPerson(self, request, context):
        """Full person detection pipeline: YOLO -> Behavior -> Tracker -> Face presence."""
        try:
            img = decode_image(request.image.image_data)
            camera_id = request.image.camera_id or "unknown"

            result = self.detection_service.process_frame(img, camera_id=camera_id)
            detections_pb = [_person_detection_msg(d) for d in result["detections"]]
            violations_pb = [_person_detection_msg(d) for d in result["violations"]]

            return detection_service_pb2.DetectPersonResponse(
                detections=detections_pb,
                violations=violations_pb,
                total_persons=result["total_persons"],
                timestamp=result["timestamp"],
                success=True,
                message=(
                    f"Detected {result['total_persons']} persons, "
                    f"{len(result['violations'])} violations"
                ),
            )
        except ValueError as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return detection_service_pb2.DetectPersonResponse(
                success=False, message=str(exc)
            )
        except Exception as exc:
            logger.error("DetectPerson error: %s", exc, exc_info=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(exc))
            return detection_service_pb2.DetectPersonResponse(
                success=False, message=str(exc)
            )

    def DetectFace(self, request, context):
        """Standalone InsightFace face detection with optional ROI."""
        try:
            img = decode_image(request.image.image_data)
            roi = None
            if request.HasField("roi"):
                roi = [request.roi.x1, request.roi.y1, request.roi.x2, request.roi.y2]

            face_dets = self.face_detector.detect(img, roi)
            response_dets = [
                detection_service_pb2.FaceDetection(
                    face_id=d["face_id"],
                    bbox=_bbox_msg(d["bbox"]),
                    confidence=float(d["confidence"]),
                    landmarks=d.get("landmarks", []),
                    timestamp=d.get("timestamp") or utc_now_iso(),
                )
                for d in face_dets
            ]

            return detection_service_pb2.DetectFaceResponse(
                detections=response_dets,
                total_faces=len(face_dets),
                timestamp=utc_now_iso(),
                success=True,
                message=f"Detected {len(face_dets)} faces",
            )
        except ValueError as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return detection_service_pb2.DetectFaceResponse(
                success=False, message=str(exc)
            )
        except Exception as exc:
            logger.error("DetectFace error: %s", exc, exc_info=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(exc))
            return detection_service_pb2.DetectFaceResponse(
                success=False, message=str(exc)
            )

    def RecognizeFace(self, request, context):
        """Placeholder for ArcFace resident matching RPC."""
        del request
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("ArcFace recognition RPC not implemented yet")
        return detection_service_pb2.RecognizeFaceResponse(
            success=False,
            message="ArcFace recognition RPC not implemented yet",
        )

    def AnalyzeBehavior(self, request, context):
        """Analyze behavior for pre-detected person bounding boxes."""
        try:
            img = decode_image(request.image.image_data)
            now = utc_now_iso()

            behaviors = []
            for person in request.persons:
                bbox = [person.bbox.x1, person.bbox.y1, person.bbox.x2, person.bbox.y2]
                result = self.detection_service.behavior_analyzer.analyze(img, bbox)
                behaviors.append(
                    detection_service_pb2.BehaviorDetection(
                        track_id=person.track_id,
                        behavior=action_to_behavior_type(result["action"]),
                        behavior_label=result["action"],
                        confidence=float(result["confidence"]),
                        description=result.get("violation_description") or result["action"],
                        timestamp=now,
                        is_violation=bool(result["violation"]),
                        violation_severity=result.get("violation_severity") or "",
                    )
                )

            return detection_service_pb2.AnalyzeBehaviorResponse(
                behaviors=behaviors,
                success=True,
                message=f"Analyzed {len(behaviors)} persons",
                timestamp=now,
            )
        except ValueError as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return detection_service_pb2.AnalyzeBehaviorResponse(
                success=False, message=str(exc)
            )
        except Exception as exc:
            logger.error("AnalyzeBehavior error: %s", exc, exc_info=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(exc))
            return detection_service_pb2.AnalyzeBehaviorResponse(
                success=False, message=str(exc)
            )

    def FullAnalysis(self, request, context):
        """One-call full pipeline: YOLO + Behavior + Tracker + Face presence."""
        try:
            img = decode_image(request.image.image_data)
            camera_id = request.camera_id or request.image.camera_id or "unknown"

            result = self.detection_service.process_frame(img, camera_id=camera_id)
            detections_pb = [_person_detection_msg(d) for d in result["detections"]]
            violations_pb = [_person_detection_msg(d) for d in result["violations"]]

            return detection_service_pb2.FullAnalysisResponse(
                detections=detections_pb,
                violations=violations_pb,
                total_persons=result["total_persons"],
                success=True,
                message=(
                    f"Full analysis: {result['total_persons']} persons, "
                    f"{len(result['violations'])} violations"
                ),
                timestamp=result["timestamp"],
                camera_id=camera_id,
            )
        except ValueError as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return detection_service_pb2.FullAnalysisResponse(
                success=False, message=str(exc)
            )
        except Exception as exc:
            logger.error("FullAnalysis error: %s", exc, exc_info=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(exc))
            return detection_service_pb2.FullAnalysisResponse(
                success=False, message=str(exc)
            )

    def HealthCheck(self, request, context):
        del request, context
        return detection_service_pb2.HealthCheckResponse(
            healthy=True,
            version=settings.VERSION,
            timestamp=utc_now_iso(),
            message="DetectionService healthy — Behavior analysis active",
        )


def serve(
    port: int = settings.GRPC_PORT,
    max_workers: int = settings.GRPC_MAX_WORKERS,
) -> None:
    """Start the gRPC server and block until interrupted."""
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=[
            ("grpc.max_send_message_length", 50 * 1024 * 1024),
            ("grpc.max_receive_message_length", 50 * 1024 * 1024),
        ],
    )
    detection_service_pb2_grpc.add_DetectionServiceServicer_to_server(
        DetectionServicer(), server
    )
    server.add_insecure_port(f"[::]:{port}")
    logger.info("gRPC server starting on [::]:%d (workers=%d)", port, max_workers)
    server.start()
    logger.info("gRPC server ready (DetectPerson, FullAnalysis, AnalyzeBehavior, DetectFace)")
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("Shutting down gRPC server...")
        server.stop(grace=5)
        release_detection_service()


if __name__ == "__main__":
    import argparse

    configure_logging(debug=settings.DEBUG)
    parser = argparse.ArgumentParser(description="SmartEyes gRPC Detection Server")
    parser.add_argument("--port", type=int, default=settings.GRPC_PORT)
    parser.add_argument("--workers", type=int, default=settings.GRPC_MAX_WORKERS)
    args = parser.parse_args()
    serve(port=args.port, max_workers=args.workers)
