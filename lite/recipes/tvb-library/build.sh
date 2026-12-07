#!/usr/bin/env bash
set -euo pipefail

echo "=== Emscripten build environment ==="
which em++ emcmake cmake ninja python3 || true
em++ --version | head -n 3
echo "CFLAGS=${CFLAGS:-}"
echo "CXXFLAGS=${CXXFLAGS:-}"
echo "LDFLAGS=${LDFLAGS:-}"
echo "PREFIX=$PREFIX"
echo "BUILD_PREFIX=$BUILD_PREFIX"
echo "RECIPE_DIR=$RECIPE_DIR"

TVB_PREGENERATED_DIR="$(cd "$RECIPE_DIR/../../_build/pregenerated_dfuns" && pwd)"
echo "TVB_PREGENERATED_DIR=$TVB_PREGENERATED_DIR"

HOST_PYTHON="${BUILD_PREFIX}/bin/python"
if [ ! -x "$HOST_PYTHON" ]; then
  HOST_PYTHON="$(command -v python3)"
fi

SP_DIR="$PREFIX/lib/python3.13/site-packages"
mkdir -p "$SP_DIR"

# 1. Copy pure-Python tvb package tree, excluding native build artifacts/caches
"$HOST_PYTHON" -c "
import shutil
ignore = shutil.ignore_patterns(
    '*.so', '*.dylib', '*.pyd', '*.o', '*.bak',
    '__pycache__', 'build', '_tvb_gen', '*.md',
)
shutil.copytree('tvb', '$SP_DIR/tvb', ignore=ignore, dirs_exist_ok=True)
"

# 2. Configure & build _cpp WASM SIDE_MODULE via CMakeLists.txt EMSCRIPTEN target
NANOBIND_CMAKE_DIR="$SP_DIR/nanobind/cmake"
if [ ! -d "$NANOBIND_CMAKE_DIR" ]; then
  NANOBIND_CMAKE_DIR="$("$HOST_PYTHON" -c 'import nanobind, os; print(os.path.join(os.path.dirname(nanobind.__file__), "cmake"))')"
fi
echo "Using nanobind cmake dir: $NANOBIND_CMAKE_DIR"

PY_INC_DIR="$PREFIX/include/python3.13"
if [ ! -d "$PY_INC_DIR" ]; then
  PY_INC_DIR="$(ls -d "$PREFIX"/include/python3.13* | head -n 1)"
fi
echo "Using Python include dir: $PY_INC_DIR"

emcmake cmake -S . -B _wasm_build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$SP_DIR" \
  -DCMAKE_FIND_FRAMEWORK=NEVER \
  -DPython_EXECUTABLE="$HOST_PYTHON" \
  -DPython_INCLUDE_DIR="$PY_INC_DIR" \
  -DPython_VERSION="3.13.1" \
  -DPython_SOABI="cpython-313-wasm32-emscripten" \
  -DPython_SOSABI="abi3" \
  -DSKBUILD_SOABI="cpython-313-wasm32-emscripten" \
  -DSKBUILD_SOSABI="abi3" \
  -Dnanobind_DIR="$NANOBIND_CMAKE_DIR" \
  -DTVB_CPP_PREGENERATED_DIR="$TVB_PREGENERATED_DIR" \
  -DCMAKE_PROJECT_INCLUDE="$RECIPE_DIR/emscripten_shared.cmake"

# emscripten_emscripten-wasm32 defines a shell function `cmake() { emcmake cmake "$@"; }`.
# Unset it after configure so `cmake --build` / `cmake --install` do not get wrapped by emcmake.
unset -f cmake 2>/dev/null || true

cmake --build _wasm_build --target _cpp -j "${CPU_COUNT:-4}"
cmake --install _wasm_build

# 3. Verify _cpp WASM module exists, has WASM magic header, size > 200KB, and exports PyInit__cpp
CPP_OUT="$SP_DIR/tvb/simulator/backend/cpp/_cpp.cpython-313-wasm32-emscripten.so"
ls -lh "$SP_DIR/tvb/simulator/backend/cpp/"
if [ ! -f "$CPP_OUT" ]; then
  echo "ERROR: expected $CPP_OUT not found!"
  exit 1
fi
file "$CPP_OUT" || true
"$HOST_PYTHON" -c "
import os
sz = os.path.getsize('$CPP_OUT')
print('WASM size bytes:', sz)
assert sz > 200_000, f'Unexpectedly small WASM module: {sz} bytes'
with open('$CPP_OUT', 'rb') as f:
    magic = f.read(4)
print('Magic bytes:', magic)
assert magic == b'\\x00asm', f'Not a WASM binary: {magic!r}'
"
NODE_BIN="${BUILD_PREFIX}/bin/node"
if [ ! -x "$NODE_BIN" ]; then
  NODE_BIN="$(command -v node)"
fi
"$NODE_BIN" -e "
const fs = require('fs');
const buf = fs.readFileSync('$CPP_OUT');
const mod = new WebAssembly.Module(buf);
const exps = WebAssembly.Module.exports(mod).map(e => e.name);
const imps = WebAssembly.Module.imports(mod);
console.log('WASM exports count:', exps.length, 'imports count:', imps.length);
console.log('Sample exports:', exps.slice(0, 15));
if (!exps.includes('PyInit__cpp')) {
  throw new Error('PyInit__cpp missing from WASM exports!');
}
"

# 4. Write minimal dist-info metadata so importlib.metadata works
DIST_INFO="$SP_DIR/tvb_library-3.0.0a1.dist-info"
mkdir -p "$DIST_INFO"
cat > "$DIST_INFO/METADATA" <<'EOF'
Metadata-Version: 2.1
Name: tvb-library
Version: 3.0.0a1
Summary: A package for performing whole brain simulations
EOF
cat > "$DIST_INFO/INSTALLER" <<'EOF'
conda
EOF
