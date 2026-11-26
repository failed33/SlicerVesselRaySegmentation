#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=tools/ci/common.sh
source "$(dirname "$0")/common.sh"

# The real MONAI Label test endpoint runs in the workspace environment.
uv sync --frozen --all-packages --all-extras
export VRS_TEST_ENDPOINT_PYTHON="$PWD/.venv/bin/python"

# Accept the workflow library in a host with the slicer-core wheel and without Qt
uv build VesselRaySegmentation --out-dir build/mrml/dist
uv venv --python 3.13 build/mrml/env
# The workspace lock constraints do not apply to this independent host.
uv pip install --no-config --python build/mrml/env/bin/python \
  build/mrml/dist/vessel_ray_segmentation-0.1.0-py3-none-any.whl \
  slicer-core==5.13.31053.0 vtk==9.6.2 vmtk==1.5.2
build/mrml/env/bin/python -I tests/integration/mrml/host.py --output build/mrml/report.json
