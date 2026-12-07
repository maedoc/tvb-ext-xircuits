#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_PY="/Users/mw/src/.venv-xircuits-lite/bin/python"
TVB_LIB_SRC="/Users/mw/src/tvb-sbi/tvb_library"
QA_TVB_DATA="/Users/mw/src/.venv-mosaic-qa/lib/python3.12/site-packages/tvb_data"

PREGEN_DIR="$REPO_ROOT/lite/_build/pregenerated_dfuns"
DATA_LITE_SRC="$REPO_ROOT/lite/_build/tvb-data-lite-src"
WASM_CHANNEL="$REPO_ROOT/lite/_build/wasm-channel"

mkdir -p "$PREGEN_DIR" "$DATA_LITE_SRC/tvb_data/connectivity" "$WASM_CHANNEL"

echo "=== 1. Pre-generating dfungen C++ sources ==="
PYTHONPATH="$TVB_LIB_SRC" "$VENV_PY" \
  "$TVB_LIB_SRC/tvb/simulator/backend/cpp/dfungen.py" \
  --emit "$PREGEN_DIR/models_gen.cpp" \
  --meta "$PREGEN_DIR/models_gen.json" \
  --emit-kernels "$PREGEN_DIR/models_kernels_gen.hpp" \
  --emit-meta-cpp "$PREGEN_DIR/models_meta_gen.cpp" \
  --manifest "$PREGEN_DIR/models_manifest.json" \
  --entry-name tvb_builtin_dfun \
  --strict --only-supported --hermetic

echo "=== 2. Staging tvb-data-lite connectivity subset ==="
touch "$DATA_LITE_SRC/tvb_data/__init__.py"
touch "$DATA_LITE_SRC/tvb_data/connectivity/__init__.py"
for f in connectivity_68.zip connectivity_76.zip connectivity_96.zip connectivity_192.zip; do
  if [ -f "$QA_TVB_DATA/connectivity/$f" ]; then
    cp "$QA_TVB_DATA/connectivity/$f" "$DATA_LITE_SRC/tvb_data/connectivity/$f"
  fi
done
ls -lh "$DATA_LITE_SRC/tvb_data/connectivity/"

echo "=== 3. Building noarch packages (tvb-data-lite, tvb-numba-shim, tvb-xircuits-components) ==="
rm -rf "$WASM_CHANNEL/noarch"
/Users/mw/.local/bin/micromamba run -n embuild rattler-build build \
  --recipe "$REPO_ROOT/lite/recipes/tvb-data-lite/recipe.yaml" \
  -c conda-forge \
  --output-dir "$WASM_CHANNEL"

/Users/mw/.local/bin/micromamba run -n embuild rattler-build build \
  --recipe "$REPO_ROOT/lite/recipes/tvb-numba-shim/recipe.yaml" \
  -c conda-forge \
  --output-dir "$WASM_CHANNEL"

/Users/mw/.local/bin/micromamba run -n embuild rattler-build build \
  --recipe "$REPO_ROOT/lite/recipes/tvb-xircuits-components/recipe.yaml" \
  -c conda-forge \
  --output-dir "$WASM_CHANNEL"

echo "=== 4. Building tvb-library (emscripten-wasm32) ==="
export TVB_PREGENERATED_DIR="$PREGEN_DIR"
/Users/mw/.local/bin/micromamba run -n embuild rattler-build build \
  --recipe "$REPO_ROOT/lite/recipes/tvb-library/recipe.yaml" \
  --target-platform emscripten-wasm32 \
  -c https://repo.prefix.dev/emscripten-forge-4x \
  -c conda-forge \
  --output-dir "$WASM_CHANNEL"

echo "=== 5. Verifying channel index ==="
/Users/mw/.local/bin/micromamba repoquery search --platform emscripten-wasm32 -c "file://$WASM_CHANNEL" tvb-library tvb-data-lite tvb-numba-shim tvb-xircuits-components
