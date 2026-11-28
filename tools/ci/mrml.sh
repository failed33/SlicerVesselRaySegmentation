#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=tools/ci/common.sh
source "$(dirname "$0")/common.sh"

# The real MONAI Label test endpoint runs in its own environment, as for desktop and web.
# Its imports are compiled at install: compiling them at startup outlasts the endpoint's
# start deadline on CPU-limited runners.
UV_PROJECT_ENVIRONMENT="$PWD/build/workflow-endpoint" uv sync --frozen --package monai-label-service --group dev --compile-bytecode
export VRS_TEST_ENDPOINT_PYTHON="$PWD/build/workflow-endpoint/bin/python"

# Accept the workflow library in a host with the slicer-core wheel and without Qt
uv build VesselRaySegmentation --out-dir build/mrml/dist
uv venv --python 3.13 build/mrml/env
# The workspace lock constraints do not apply to this independent host.
uv pip install --no-config --python build/mrml/env/bin/python \
  build/mrml/dist/vessel_ray_segmentation-0.1.0-py3-none-any.whl \
  slicer-core==5.13.31053.0 vtk==9.6.2 vmtk==1.5.2
build/mrml/env/bin/python -I tests/integration/mrml/host.py --output build/mrml/report.json
