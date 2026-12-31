# Keep binary/source identities together; archive checksums come from the
# release.
set(DAWN_COMMIT f63db59722e8c1c0da9a3bcea0e40fb5c817a059)
set(ORT_COMMIT fab30a46491a40f5e4c968b80e8a59acbbb91b53)
set(ORT_REPOSITORY https://github.com/microsoft/onnxruntime.git)
set(DAWN_RELEASE v20261013.193955)
set(DAWN_RELEASE_URL
    https://github.com/google/dawn/releases/download/${DAWN_RELEASE})
set(DAWN_HEADERS_ARCHIVE dawn-headers-${DAWN_COMMIT}.tar.gz)

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _dawn_architecture)
if(_dawn_architecture STREQUAL "amd64")
  set(_dawn_architecture x86_64)
elseif(_dawn_architecture STREQUAL "aarch64")
  set(_dawn_architecture arm64)
endif()
set(DAWN_BUILD_FROM_SOURCE OFF)

if(APPLE)
  set(DAWN_ARCHIVE dawn-apple-${DAWN_COMMIT}.xcframework.tar.gz)
  set(DAWN_STATIC_LIBRARY macos-arm64_x86_64/libwebgpu_dawn.a)
  set(DAWN_ARCHITECTURES arm64 x86_64)
  set(DAWN_SYSTEM_LIBRARIES
      "-framework CoreFoundation"
      "-framework Foundation"
      "-framework IOSurface"
      "-framework QuartzCore"
      "-framework Cocoa"
      "-framework IOKit"
      "-framework Metal")
elseif(WIN32)
  set(DAWN_ARCHIVE Dawn-${DAWN_COMMIT}-windows-latest-Release.tar.gz)
  set(DAWN_STATIC_LIBRARY lib/webgpu_dawn.lib)
  set(DAWN_ARCHITECTURES x86_64)
  set(DAWN_SYSTEM_LIBRARIES d3d12 dxgi dxguid user32 advapi32)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(DAWN_ARCHITECTURES x86_64 arm64)
  # The pinned Linux x86-64 archive failed the procedure-table identity gate;
  # the release has no ARM64 archive. Build both from the exact source commit.
  set(DAWN_BUILD_FROM_SOURCE ON)
else()
  message(FATAL_ERROR "No pinned Dawn archive for ${CMAKE_SYSTEM_NAME}")
endif()

if(NOT _dawn_architecture IN_LIST DAWN_ARCHITECTURES)
  message(
    FATAL_ERROR
      "No pinned Dawn archive for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}"
  )
endif()
