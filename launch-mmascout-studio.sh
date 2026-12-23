#!/usr/bin/env bash
# MMAScout Unified Studio Launcher (Linux / DGX Spark ARM64 & x86_64) - Zero Git Required
# Usage: curl -sSL https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main/launch-mmascout-studio.sh | bash
set -euo pipefail

STUDIO_DIR="${MMASCOUT_STUDIO_DIR:-$HOME/MMAScout-Studio}"
PORT="${MMASCOUT_STUDIO_PORT:-8088}"
BASE_RAW="https://raw.githubusercontent.com/matthewhale/RadiSalt-MMAScout/main"

mkdir -p "$STUDIO_DIR/tools" "$STUDIO_DIR/models"
echo "=== MMAScout Unified Studio v0.1.3 (Linux / DGX Spark) ==="
echo "Studio Dir : $STUDIO_DIR"
echo "Studio UI  : http://127.0.0.1:$PORT/studio"
echo
echo "WARNING: USE AT YOUR OWN RISK. This software is hard on hardware and can reduce its lifespan,"
echo "similar to cryptocurrency mining. The authors are not liable for damage to equipment."
echo "Full disclaimer: https://github.com/matthewhale/RadiSalt-MMAScout/blob/main/DISCLAIMER.md"
echo

curl -fsSL "$BASE_RAW/tools/mmascout_pack.py"      -o "$STUDIO_DIR/tools/mmascout_pack.py"
curl -fsSL "$BASE_RAW/tools/mmascout_studio.py"    -o "$STUDIO_DIR/tools/mmascout_studio.py"
curl -fsSL "$BASE_RAW/models/bookend_presets.json" -o "$STUDIO_DIR/models/bookend_presets.json"

exec python3 "$STUDIO_DIR/tools/mmascout_studio.py" --host 0.0.0.0 --port "$PORT"
