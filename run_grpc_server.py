"""
Entrypoint wrapper to run the SmartEyes gRPC Detection Server.
Usage: python run_grpc_server.py [--port 50051] [--workers 4]
"""
import argparse
from pathlib import Path
import sys

# Ensure project root is on sys.path when executed directly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.api.grpc.server import serve
from app.core.config import settings
from app.core.logging import configure_logging


def main() -> None:
    configure_logging(debug=settings.DEBUG)
    parser = argparse.ArgumentParser(description="SmartEyes gRPC Detection Service")
    parser.add_argument(
        "--port",
        type=int,
        default=settings.GRPC_PORT,
        help=f"Port to listen on (default: {settings.GRPC_PORT})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=settings.GRPC_MAX_WORKERS,
        help=f"Max thread pool workers (default: {settings.GRPC_MAX_WORKERS})",
    )
    args = parser.parse_args()
    serve(port=args.port, max_workers=args.workers)


if __name__ == "__main__":
    main()
