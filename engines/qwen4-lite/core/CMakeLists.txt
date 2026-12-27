# qwen4-lite, processor reference path.
#
#   cmake -S core -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#
# Gives the shared library libq4.so (C interface: q4.h) and the tool q4cli. C++17 and the standard library only.
cmake_minimum_required(VERSION 3.16)
project(q4 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

option(Q4_SANITIZE "Build with the address and undefined-behaviour sanitizers" OFF)

add_library(q4 SHARED
  q4_api.cpp
  q4_engine.cpp
  q4_file.cpp
  q4_model.cpp
  q4_mtp.cpp
  q4_ops.cpp
  q4_rowtable.cpp
  q4_state.cpp
  q4_tensor.cpp)
target_compile_definitions(q4 PRIVATE Q4_BUILD _FILE_OFFSET_BITS=64)
target_include_directories(q4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# -ffp-contract=off: no fused multiply-add, so that x86-64 and aarch64 builds round the same way.
target_compile_options(q4 PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wno-sign-conversion -ffp-contract=off)

add_executable(q4cli q4_cli.cpp)
target_link_libraries(q4cli PRIVATE q4)
target_compile_options(q4cli PRIVATE -Wall -Wextra -Wpedantic)

if(Q4_SANITIZE)
  target_compile_options(q4 PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(q4 PRIVATE -fsanitize=address,undefined)
  target_compile_options(q4cli PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(q4cli PRIVATE -fsanitize=address,undefined)
endif()
