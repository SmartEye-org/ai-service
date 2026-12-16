# SmartEyes AI Service

Real-time computer vision inference service for the **SmartEyes** residential security platform. Built with **Python 3.11+**, **FastAPI**, **gRPC**, **YOLOv8**, **MediaPipe**, and **InsightFace (ArcFace)**.

## Overview

SmartEyes AI Service provides person detection, multi-person tracking, pose-based behavior analysis, face presence/recognition, and NGSI-LD formatting over both **gRPC** (`50051`) and **HTTP/WebSocket** (`8000`):

- **Person Detection**: YOLOv8n filtered strictly to `classes=[0]` (person only) with automatic CUDA/CPU selection and `torch.no_grad()`.
- **Behavior Analysis**: Thread-safe MediaPipe Pose Lite classifying `standing`, `walking`, `sitting`, `running`, and `lying` (flagging `lying` as `high` and `running` as `medium` severity violations).
- **Cross-Frame Tracking**: Pure-Python IoU `PersonTracker` with per-camera thread locks and 5-frame majority smoothing (reports non-violation poses immediately on frame 1 while requiring `>= 2` frames to confirm violation alerts).
- **Face Detection & Recognition**: Thread-safe MediaPipe FaceDetection for fast ROI face presence checks, plus lazy-loaded InsightFace ArcFace (`buffalo_l`, 512-dim embeddings) for `DetectFace` RPCs.

## Tech Stack

| Category | Technologies |
| --- | --- |
| Language & Config | Python 3.11+, Pydantic v2, `pydantic-settings`, `pyproject.toml` |
| API & Transport | FastAPI 0.104, Uvicorn, WebSockets, gRPC `1.64.1` |
| Computer Vision & ML | Ultralytics YOLOv8, PyTorch 2.7, MediaPipe, InsightFace (`buffalo_l`), ONNX Runtime, OpenCV |
| Testing & Linting | `pytest`, `pytest-asyncio`, `unittest`, `ruff` |

## Prerequisites

- **Python 3.11+** (3.12 supported)
- **CUDA Toolkit** (optional — automatically falls back to CPU)

## Quick Start

```bash
cd ai-service

# 1. Create virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env

# 3. (Optional) Regenerate gRPC stubs if proto changed
./regen-proto.sh
```

### Run Servers

```bash
# Terminal 1 — FastAPI REST & WebSocket server (http://localhost:8000)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — gRPC server (localhost:50051)
python run_grpc_server.py --port 50051 --workers 4
```

Interactive API docs are available at `http://localhost:8000/docs` (Swagger UI) and `http://localhost:8000/redoc`.

## Configuration

Copy `.env.example` to `.env`:

| Variable | Description | Default |
| --- | --- | --- |
| `DEBUG` | Enable debug logging & reload | `false` |
| `API_V1_PREFIX` | Versioned REST prefix | `/api/v1` |
| `HOST` / `PORT` | FastAPI bind host and port | `0.0.0.0` / `8000` |
| `GRPC_PORT` | gRPC server port | `50051` |
| `GRPC_MAX_WORKERS` | gRPC thread pool size | `4` |
| `YOLO_MODEL_PATH` | YOLOv8 weights path | `models/yolov8n.pt` |
| `FACE_DB_PATH` | ArcFace `.npz` database path | `embeddings_data/face_db.npz` |
| `PERSON_CONFIDENCE` | YOLOv8 person threshold | `0.5` |
| `FACE_CONFIDENCE` | Face detection / matching threshold | `0.5` |
| `POSE_CONFIDENCE` | MediaPipe Pose threshold | `0.4` |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins | `http://localhost:3000,http://localhost:3001` |
| `MAX_UPLOAD_SIZE_BYTES` | Max HTTP image upload size | `10485760` (10 MB) |
| `WS_HEARTBEAT_INTERVAL` | Monitor WS heartbeat interval (s) | `30` |
| `WS_MAX_MESSAGE_SIZE` | Max WS binary frame size | `10485760` (10 MB) |

## Project Structure

```text
ai-service/
├── app/
│   ├── main.py                      # FastAPI app factory with lifespan & safe CORS
│   ├── core/
│   │   ├── config.py                # Pydantic BaseSettings
│   │   ├── logging.py               # Structured logging configuration
│   │   └── utils.py                 # Shared l2_normalize, clamp_bbox, decode_image, patch_torch_load, utc_now_iso
│   ├── schemas/
│   │   ├── detection.py             # PersonDetectionSchema, DetectionResponse, BatchDetectionResponse, NGSI-LD builder
│   │   ├── health.py                # HealthResponse, ServiceStatsResponse
│   │   └── stream.py                # StreamActionResponse, StreamStatusResponse
│   ├── api/
│   │   ├── routes/                  # Modular HTTP routers (health.py, detection.py, streams.py)
│   │   ├── ws/endpoints.py          # /ws/detect/{camera_id} & /ws/monitor
│   │   └── grpc/server.py           # DetectionServicer (lazy InsightFace) + gRPC server
│   └── services/
│       ├── person_detector.py       # Unified YOLOv8 person detector (classes=[0])
│       ├── behavior_analyzer.py     # Thread-safe MediaPipe Pose Lite (threading.local)
│       ├── face_presence.py         # Thread-safe MediaPipe FaceDetection ROI check (threading.local)
│       ├── face_detector.py         # Lazy InsightFace ArcFace (512-dim, allow_pickle=False)
│       ├── tracker.py               # Pure-Python IoU multi-person tracker with action smoothing
│       ├── detection_pipeline.py    # Pipeline orchestrator with per-camera locks & live metrics
│       └── websocket_manager.py     # Async WebSocket connection manager
├── proto/
│   ├── detection_service.proto      # Shared gRPC contract (must match backend/proto/)
│   ├── detection_service_pb2.py     # Generated protobuf messages
│   └── detection_service_pb2_grpc.py
├── scripts/                         # CLI utilities (compile_proto, build_face_db, recognize_face, smoke tests)
├── tests/                           # Automated unit tests (utils, tracker, behavior, pipeline)
├── models/                          # YOLOv8 weights (yolov8n.pt)
├── pyproject.toml                   # Ruff & pytest configuration
├── requirements.txt                 # Python dependencies
├── regen-proto.sh                   # Proto stub regeneration helper
└── run_grpc_server.py               # gRPC server CLI entrypoint (default port 50051)
```

## API & gRPC Reference

### REST & WebSocket (`:8000`)

| Endpoint | Method | Description |
| --- | --- | --- |
| `/` & `/health` | `GET` | Service health check |
| `/api/v1/stats` | `GET` | Live frame/detection counts, active trackers, uptime, WS stats |
| `/api/v1/detect` (alias `/detect`) | `POST` | Multipart image detection + behavior + NGSI-LD entities (offloaded via `asyncio.to_thread`) |
| `/api/v1/detect/batch` (alias `/detect/batch`) | `POST` | Concurrent multi-image batch detection |
| `/api/v1/stream/{start,stop,status}` | `POST`/`GET` | WebSocket stream inspection and stop notifications |
| `/ws/detect/{camera_id}` | `WS` | Binary frame input -> JSON detection stream |
| `/ws/monitor` | `WS` | Live stats & heartbeat channel |

### gRPC Service (`:50051` — `detection.DetectionService`)

- `DetectPerson`: Primary pipeline (`YOLO -> Pose -> Tracker -> Face presence`), returns `detections` and `violations`.
- `FullAnalysis`: Single-call full pipeline for streaming consumers.
- `AnalyzeBehavior`: Runs MediaPipe Pose classification on pre-detected bounding boxes.
- `DetectFace`: Runs lazy-loaded InsightFace face detection with optional ROI.
- `RecognizeFace`: Reserved (`UNIMPLEMENTED` placeholder for ArcFace resident RPC).
- `HealthCheck`: Returns servicer health status and version.

### Regenerating Proto Stubs

When editing `proto/detection_service.proto`, update **both** `ai-service/proto/detection_service.proto` and `backend/proto/detection_service.proto`, then run:

```bash
./regen-proto.sh
# or directly:
python scripts/compile_proto.py
```

## Testing & Linting

```bash
# Run unit tests with pytest (inside venv)
pytest -v

# Or run directly with Python stdlib unittest (no heavy ML deps required)
python3 -m unittest discover -s tests -v

# Syntax check all modules
python3 -m compileall -q app scripts tests run_grpc_server.py

# Lint & format check (inside venv)
ruff check .
```
