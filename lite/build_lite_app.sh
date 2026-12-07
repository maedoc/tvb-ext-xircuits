#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_BIN="/Users/mw/src/.venv-xircuits-lite/bin"

echo "=== 1. Regenerating static Lite manifests ==="
"$VENV_BIN/python" "$REPO_ROOT/lite/generate_lite_assets.py"

echo "=== 2. Building production federated labextension ==="
(
  cd "$REPO_ROOT"
  PATH="$VENV_BIN:$PATH" "$VENV_BIN/jlpm" build:prod
)

echo "=== 3. Staging labextension and example/walkthrough files ==="
LABEXT_STAGE="$REPO_ROOT/lite/_build/labextensions/tvb-ext-xircuits"
rm -rf "$LABEXT_STAGE"
mkdir -p "$LABEXT_STAGE"
cp -R "$REPO_ROOT/tvbextxircuits/labextension/." "$LABEXT_STAGE/"

FILES_STAGE="$REPO_ROOT/lite/app/files"
rm -rf "$FILES_STAGE"
mkdir -p "$FILES_STAGE/examples" "$FILES_STAGE/walkthroughs/mosaic_sweep"
cp "$REPO_ROOT/examples/MosaicSimulation.xircuits" "$FILES_STAGE/examples/"
cp "$REPO_ROOT/examples/MosaicSBI_Montbrio.xircuits" "$FILES_STAGE/examples/"
cp "$REPO_ROOT/examples/MosaicSBI_WholeBrainBOLD.xircuits" "$FILES_STAGE/examples/"

WALKTHROUGH_SRC="/Users/mw/src/tvb-ext-xircuits/walkthroughs/mosaic_sweep/w1_step3_sweep.xircuits"
if [ -f "$REPO_ROOT/walkthroughs/mosaic_sweep/w1_step3_sweep.xircuits" ]; then
  WALKTHROUGH_SRC="$REPO_ROOT/walkthroughs/mosaic_sweep/w1_step3_sweep.xircuits"
fi
cp "$WALKTHROUGH_SRC" "$FILES_STAGE/walkthroughs/mosaic_sweep/"

echo "=== 4. Building JupyterLite app ==="
(
  cd "$REPO_ROOT/lite/app"
  rm -rf _output
  PATH="/Users/mw/.local/bin:$VENV_BIN:$PATH" "$VENV_BIN/jupyter" lite build
)

echo "=== 5. Verifying output bundle ==="
ls -la "$REPO_ROOT/lite/app/_output/extensions/tvb-ext-xircuits/"
"$VENV_BIN/python" - <<EOF
import json
d = json.load(open("$REPO_ROOT/lite/app/_output/jupyter-lite.json"))
cfg = d.get("jupyter-config-data", {})
exts = [e.get("name") for e in cfg.get("federated_extensions", [])]
print("contentsAllJsonFile:", cfg.get("contentsAllJsonFile"))
print("federated_extensions:", exts)
assert cfg.get("contentsAllJsonFile") == "all.json"
assert "tvb-ext-xircuits" in exts
EOF
