#!/usr/bin/env bash
# Compile the mathematical documentation to rd-math.pdf (needs tectonic: `brew install tectonic`).
set -euo pipefail
cd "$(dirname "$0")"
tectonic -X compile main.tex --outdir . && mv -f main.pdf rd-math.pdf
echo "wrote $(pwd)/rd-math.pdf"
