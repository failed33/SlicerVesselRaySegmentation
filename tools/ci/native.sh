#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=tools/ci/common.sh
source "$(dirname "$0")/common.sh"

uv sync --frozen --package vessel-calcium-cleanup --package vessel-gpu --package vessel-inference --group native --group test
.venv/bin/python -m pytest -q --benchmark-disable packages/vessel-rays/tests packages/vessel-calcium-cleanup/tests packages/vessel-gpu/tests packages/vessel-inference/tests --junitxml=build/backend/inference-tests.xml

# Compile the pinned host bridge and patched provider
cmake -S packages/vessel-gpu/native -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DCMAKE_INSTALL_PREFIX="$PWD/build/native/assets" \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
cmake --build build/native --parallel "$CMAKE_BUILD_PARALLEL_LEVEL"
cmake --install build/native


software_vulkan
# Bundle and test relocated native libraries
python tools/packaging/bundle_native.py --build build/native --output build/backend/native
.venv/bin/python tests/integration/backend/native_bundle.py build/backend/native/*.zip --output build/backend/native/report.json
require_software_adapter build/backend/native/report.json
# Compare the shared Slang ray kernels with the CPU reference on the software adapter
export DAWN_ORT_NATIVE_ASSETS="$PWD/build/native/assets"
.venv/bin/python -m pytest -q packages/vessel-gpu/tests/test_raw_sampling_parity.py
.venv/bin/python -m unittest discover -s tests/integration/runtime -p test_patch_parity.py -v
.venv/bin/python -m unittest discover -s tests/integration/runtime -p test_model_p_kernels.py -v
# Record which ModelP operator patterns the provider runs without CPU fallback
.venv/bin/python -m unittest discover -s tests/integration/runtime -p test_model_p_operators.py -v
unset DAWN_ORT_NATIVE_ASSETS


# Bundle the isolated desktop Python runtime
uv build packages/vessel-rays --out-dir build/backend/dist
uv build packages/vessel-gpu --out-dir build/backend/dist
uv build packages/vessel-inference --out-dir build/backend/dist
python tools/packaging/bundle_desktop.py --native-archive build/backend/native/dawn-ort-linux-x86_64.zip \
  --wheel build/backend/dist/vessel_rays-0.1.0-py3-none-any.whl --wheel build/backend/dist/vessel_gpu-0.1.0-py3-none-any.whl --wheel build/backend/dist/vessel_inference-0.1.0-py3-none-any.whl --output build/desktop-runtime
tar -czf build/desktop-runtime.tar.gz -C build/desktop-runtime/desktop-linux-x86_64 .


