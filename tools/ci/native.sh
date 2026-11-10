#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=tools/ci/common.sh
source "$(dirname "$0")/common.sh"

uv sync --project packages/vessel-inference --frozen --group native --group test
packages/vessel-inference/.venv/bin/python -m pytest -q packages/vessel-inference/tests --junitxml=build/backend/inference-tests.xml

# Compile the pinned host bridge and patched provider
cmake -S packages/vessel-inference/native -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/packages/vessel-inference/.venv/bin/python" -DCMAKE_INSTALL_PREFIX="$PWD/build/native/assets" \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build build/native --parallel "$CMAKE_BUILD_PARALLEL_LEVEL"
cmake --install build/native


software_vulkan
# Bundle and test relocated native libraries
python tools/packaging/bundle_native.py --build build/native --output build/backend/native
packages/vessel-inference/.venv/bin/python tests/integration/backend/native_bundle.py build/backend/native/*.zip --output build/backend/native/report.json
require_software_adapter build/backend/native/report.json


# Bundle the isolated desktop Python runtime
uv build packages/vessel-inference --out-dir build/backend/dist
python tools/packaging/bundle_desktop.py --native-archive build/backend/native/dawn-ort-linux-x86_64.zip \
  --wheel build/backend/dist/vessel_inference-0.1.0-py3-none-any.whl --output build/desktop-runtime
tar -czf build/desktop-runtime.tar.gz -C build/desktop-runtime/desktop-linux-x86_64 .


