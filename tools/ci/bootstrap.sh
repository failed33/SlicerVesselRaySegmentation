#!/usr/bin/env bash
# Ubuntu 24.04 matches the public hosted acceptance environment. System packages
# come from apt; mise.toml pins the standalone tools.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl git python-is-python3 \
  make g++ patch pkg-config
case "$1" in
  native)
    apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers libegl1 libxext6 ;;
  wasm|web)
    apt-get install -y --no-install-recommends xz-utils ;;
  desktop)
    apt-get install -y --no-install-recommends wget xvfb libglu1-mesa libopengl0 libpulse-mainloop-glib0 \
      libnss3 libasound2t64 qt5dxcb-plugin libsm6 libxcb-cursor0 libvulkan1 mesa-vulkan-drivers libegl1 libxext6 \
      libxcomposite1 libxcursor1 libxdamage1 libxfixes3 libxtst6 ;;
  packages)
    apt-get install -y --no-install-recommends docker.io docker-buildx libgomp1 ;;
  mrml)
    apt-get install -y --no-install-recommends libgomp1 ;;
  shared-python|shaders) ;;
  *) echo "Unknown acceptance environment: $1" >&2; exit 2 ;;
esac
