#!/usr/bin/env bash
# Download the four OPERA alignment checkpoints of the flow branch (17 MB) and verify them.
#   bash flow/fetch_checkpoints.sh <destination dir>
# Files come from the public GitHub release named in flow/material/handoff/combined/checkpoints.json. No account is needed.
# Re-running is safe: files already present with the right sha256 are kept. With torch installed, add DEEP=1 to also load each
# file and check the fields the code relies on.
set -euo pipefail
DEST=${1:?destination dir}
FLOW=$(cd "$(dirname "$0")" && pwd)
MAN=$FLOW/material/handoff/combined/checkpoints.json
PY=${PY:-python3}
"$PY" "$FLOW/../tools/fetch_checkpoints.py" "$MAN" "$DEST"
"$PY" "$FLOW/material/handoff/combined/verify_checkpoints.py" --dir "$DEST" --manifest "$MAN" ${DEEP:+--deep}
