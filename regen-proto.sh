#!/bin/bash
# Regenerate gRPC Python bindings from proto/detection_service.proto
# Delegates to scripts/compile_proto.py so relative imports are patched cleanly.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="python3"
if [ -x "./venv/bin/python" ]; then
    PYTHON_BIN="./venv/bin/python"
fi

"$PYTHON_BIN" scripts/compile_proto.py
