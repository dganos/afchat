# qwen4-lite/gpu: CUDA kernels and processor emulator.
#
#   cmake -S gpu -B gpu/build
#   cmake --build gpu/build -j
#   ctest --test-dir gpu/build --output-on-failure
#
# Options:
#   -DQ4G_SANITIZE=ON             address and undefined-behaviour sanitizers (use another build directory)
#   -DQ4G_CUDA_ROOT=<directory>   a CUDA toolkit (bin/nvcc): adds the test that compiles the kernels for sm_87
#   -DQ4G_LEAD_EMU=<file>         emu_i4_mma.py of the first prototype: adds the cross-check against it
# The device build is not made here: nvcc compiles q4g_host.cu and q4g_rt_cuda.cu (see tools/check_sass.sh).
cmake_minimum_required(VERSION 3.16)
project(q4g LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(Q4G_SANITIZE "Build with the address and undefined-behaviour sanitizers" OFF)
set(Q4G_CUDA_ROOT "" CACHE PATH "CUDA toolkit directory (bin/nvcc) for the compile-only check of the kernels")
set(Q4G_LEAD_EMU "" CACHE FILEPATH "emu_i4_mma.py of the first prototype, for the cross-check of the 4-bit operation")

# -ffp-contract=off: only an explicit fmaf fuses, as on the device with nvcc --fmad=false.
# -fno-strict-aliasing: kernel code reads device memory through typed pointers, as CUDA code does.
add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off -fno-strict-aliasing)
if(Q4G_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# Everything for the emulator in one library. q4g_host.cu is the kernel translation unit: C++ here.
set_source_files_properties(q4g_host.cu PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
# q4g_wide_kernels.cu: the kernels of the wide prompt step, a kernel translation unit of its own (C++ here).
set_source_files_properties(q4g_wide_kernels.cu PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
set_source_files_properties(q4g_dflash2_kernels.cu PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
add_library(q4g_cpu STATIC emu/q4g_emu.cpp q4g_host.cu q4g_nodes_twin.cpp q4g_state.cpp q4g_step.cpp q4g_tiles.cpp q4g_twin.cpp
            q4g_wide.cpp q4g_wide_kernels.cu q4g_fread.cpp q4g_dread.cpp q4g_dflash2_kernels.cu)
target_compile_definitions(q4g_cpu PUBLIC Q4G_EMU)
target_include_directories(q4g_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

enable_testing()

function(q4g_test name source)
  add_executable(${source} tests/${source}.cpp)
  target_link_libraries(${source} PRIVATE q4g_cpu)
  add_test(NAME ${name} COMMAND ${source})
endfunction()

q4g_test(t0_emulator test_emu)
q4g_test(t1_mma test_mma)
q4g_test(t2_tiles test_tiles)
q4g_test(t3_planes test_planes)
q4g_test(t4_lin_tc4 test_lin_tc4)
q4g_test(t5_lin_tc8 test_lin_tc8)
q4g_test(t5m_lin_multi test_lin_multi)
q4g_test(t6_lin_f16 test_lin_f16)
q4g_test(t7_schedule test_schedule)
q4g_test(t9_math test_math)
q4g_test(t10_nodes test_nodes)
q4g_test(t12_step test_step)
q4g_test(t14_state test_state)
q4g_test(t19_wide test_wide)
q4g_test(t19_gemm test_gemm)
# The float read path (q4g_fread.h): on the emulator its launch runs the twin; the kernel is checked on the device.
q4g_test(t20_fread test_fread)
q4g_test(t20_fread_step test_fread_step)
# The narrow float decode path (q4g_dread.h): on the emulator its launch runs the twin; the kernel is checked on the device.
q4g_test(t21_dread test_dread)

# The processor reference of ../core, built from its sources as they are, for the test that compares the
# operations of the step with it.
set(Q4G_CORE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../core)
add_library(q4_reference STATIC ${Q4G_CORE_DIR}/q4_ops.cpp ${Q4G_CORE_DIR}/q4_tensor.cpp ${Q4G_CORE_DIR}/q4_file.cpp)
target_include_directories(q4_reference PUBLIC ${Q4G_CORE_DIR})
target_compile_definitions(q4_reference PRIVATE _FILE_OFFSET_BITS=64)
q4g_test(t11_ops_reference test_ops_ref)
target_link_libraries(test_ops_ref PRIVATE q4_reference)
q4g_test(t15_attn test_attn)
target_link_libraries(test_attn PRIVATE q4_reference)

# The row and column counts of the model: 2 GB of memory. Left out of the much slower sanitizer build.
if(NOT Q4G_SANITIZE)
  q4g_test(t13_real_sizes test_real_sizes)
endif()

add_executable(testcli tests/testcli.cpp)
target_link_libraries(testcli PRIVATE q4g_cpu)

find_package(Python3 COMPONENTS Interpreter)
set(Q4G_NUMPY FALSE)
if(Python3_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy" RESULT_VARIABLE q4g_no_numpy OUTPUT_QUIET ERROR_QUIET)
  if(q4g_no_numpy EQUAL 0)
    set(Q4G_NUMPY TRUE)
  endif()
endif()

if(Q4G_NUMPY)
  add_test(NAME t2_tiles_numpy
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tiles_numpy.py --cli $<TARGET_FILE:testcli>)
  if(Q4G_LEAD_EMU)
    add_test(NAME t1_mma_lead_crosscheck
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/crosscheck_lead.py
                     --cli $<TARGET_FILE:testcli> --lead ${Q4G_LEAD_EMU})
  else()
    message(STATUS "q4g: no Q4G_LEAD_EMU: the cross-check against the first prototype is left out")
  endif()
else()
  message(STATUS "q4g: no Python with numpy: the numpy tests are left out")
endif()

if(Q4G_CUDA_ROOT)
  add_test(NAME t8_check_sass
           COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_sass.sh ${Q4G_CUDA_ROOT} ${CMAKE_CURRENT_BINARY_DIR}/sass)
else()
  message(STATUS "q4g: no Q4G_CUDA_ROOT: the nvcc compile check of the kernels is left out")
endif()

# The whole model from its two files (q4g_model.cpp): the rest of ../core (loader, row tables, state, forward
# pass, C interface) beside q4_reference; the test makes a small model with ../convert (numpy) and compares the
# GPU path with the C interface of ../core.
add_library(q4_reference_model STATIC ${Q4G_CORE_DIR}/q4_api.cpp ${Q4G_CORE_DIR}/q4_engine.cpp ${Q4G_CORE_DIR}/q4_model.cpp
            ${Q4G_CORE_DIR}/q4_rowtable.cpp ${Q4G_CORE_DIR}/q4_state.cpp)
target_include_directories(q4_reference_model PUBLIC ${Q4G_CORE_DIR})
target_compile_definitions(q4_reference_model PRIVATE _FILE_OFFSET_BITS=64)
target_link_libraries(q4_reference_model PUBLIC q4_reference)
add_library(q4g_model STATIC q4g_model.cpp q4g_decode.cpp)
target_compile_definitions(q4g_model PRIVATE _FILE_OFFSET_BITS=64)
target_link_libraries(q4g_model PUBLIC q4g_cpu q4_reference_model q4_reference)
add_executable(test_model tests/test_model.cpp)
target_link_libraries(test_model PRIVATE q4g_model)
# Draft-and-verify decoding and the lookup source (q4g_decode.cpp): without a model (index, policy, known texts),
# and on the small model below.
add_executable(test_decode tests/test_decode.cpp)
target_link_libraries(test_decode PRIVATE q4g_model)
add_test(NAME t17_decode COMMAND test_decode)
# Teacher-forced acceptance of the lookup source on a token-id file and the simulated speed (tools/lookup_sim.cpp).
add_executable(lookup_sim tools/lookup_sim.cpp)
target_link_libraries(lookup_sim PRIVATE q4g_model)
# board/run_model.cpp on the emulator: compiled here so that it stays in step with q4g_model.h, q4g_mtp.h, and q4g_dflash2.h (no
# test; q4g_dflash2 and q4g_mtp are defined below).
add_executable(run_model_emu ${CMAKE_CURRENT_SOURCE_DIR}/../board/run_model.cpp)
target_link_libraries(run_model_emu PRIVATE q4g_dflash2 q4g_mtp q4g_model)
if(Q4G_NUMPY)
  add_test(NAME t16_model_files
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/make_model_files.py
                   --out-weights ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4w --out-tables ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4t)
  set_tests_properties(t16_model_files PROPERTIES FIXTURES_SETUP model16)
  add_test(NAME t16_model
           COMMAND test_model ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4w ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4t)
  set_tests_properties(t16_model PROPERTIES FIXTURES_REQUIRED model16)
  add_test(NAME t16_model_prefix
           COMMAND test_model ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4w ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4t prefix)
  set_tests_properties(t16_model_prefix PROPERTIES FIXTURES_REQUIRED model16)
  foreach(q right wrong random)
    add_test(NAME t16_model_draft_${q}
             COMMAND test_model ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4w ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4t draft ${q})
    set_tests_properties(t16_model_draft_${q} PROPERTIES FIXTURES_REQUIRED model16)
  endforeach()
  add_test(NAME t17_decode_model
           COMMAND test_decode ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4w ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4t)
  set_tests_properties(t17_decode_model PROPERTIES FIXTURES_REQUIRED model16)
endif()

# The draft module (MTP) on the GPU nodes (q4g_mtp.h): its norm kernel (q4g_mtp_kernels.cu, a kernel translation unit of
# its own: C++ here), the module and MtpSource, with the processor reference core/q4_mtp.cpp (in q4_reference_model). The test makes a
# small model with a draft module (tests/make_mtp_files.py) and compares kernels, twins and ../core.
set_source_files_properties(q4g_mtp_kernels.cu PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
# core/q4_api.cpp (in q4_reference_model) calls the draft module of core: its source joins that library.
target_sources(q4_reference_model PRIVATE ${Q4G_CORE_DIR}/q4_mtp.cpp)
add_library(q4g_mtp STATIC q4g_mtp_kernels.cu q4g_mtp.cpp)
target_compile_definitions(q4g_mtp PRIVATE _FILE_OFFSET_BITS=64)
target_link_libraries(q4g_mtp PUBLIC q4g_model)
add_library(q4g_dflash2 STATIC q4g_dflash2.cpp)
target_compile_definitions(q4g_dflash2 PRIVATE _FILE_OFFSET_BITS=64)
target_link_libraries(q4g_dflash2 PUBLIC q4g_mtp)
add_executable(test_dflash2 tests/test_dflash2.cpp)
target_link_libraries(test_dflash2 PRIVATE q4g_dflash2)
add_test(NAME t22_dflash2 COMMAND test_dflash2)
add_executable(test_mtp tests/test_mtp.cpp)
target_link_libraries(test_mtp PRIVATE q4g_mtp)
if(Q4G_NUMPY)
  add_test(NAME t18_mtp_files
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/make_mtp_files.py --out-dir ${CMAKE_CURRENT_BINARY_DIR}/mtp18)
  set_tests_properties(t18_mtp_files PROPERTIES FIXTURES_SETUP mtp18)
  add_test(NAME t18_mtp COMMAND test_mtp ${CMAKE_CURRENT_BINARY_DIR}/mtp18)
  set_tests_properties(t18_mtp PROPERTIES FIXTURES_REQUIRED mtp18)
endif()
# The draft module wired to the model (KeptRowsHook): decoding with MtpSource, the module's drafts against core.
add_executable(test_mtp_wired tests/test_mtp_wired.cpp)
target_link_libraries(test_mtp_wired PRIVATE q4g_mtp)
if(Q4G_NUMPY)
  add_test(NAME t18_mtp_wired COMMAND test_mtp_wired ${CMAKE_CURRENT_BINARY_DIR}/mtp18)
  set_tests_properties(t18_mtp_wired PROPERTIES FIXTURES_REQUIRED mtp18)
endif()
# The wide prompt steps in q4g::Model (q4g_wide.h) against the steps of 8: the small model, and with the draft module.
add_executable(test_wide_model tests/test_wide_model.cpp)
target_link_libraries(test_wide_model PRIVATE q4g_mtp)
if(Q4G_NUMPY)
  add_test(NAME t19_wide_model
           COMMAND test_wide_model ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4w ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4t)
  set_tests_properties(t19_wide_model PROPERTIES FIXTURES_REQUIRED model16)
  add_test(NAME t19_wide_snap
           COMMAND test_wide_model snap ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4w ${CMAKE_CURRENT_BINARY_DIR}/model16/m.q4t)
  set_tests_properties(t19_wide_snap PROPERTIES FIXTURES_REQUIRED model16)
  add_test(NAME t19_wide_mtp COMMAND test_wide_model mtp ${CMAKE_CURRENT_BINARY_DIR}/mtp18)
  set_tests_properties(t19_wide_mtp PROPERTIES FIXTURES_REQUIRED mtp18)
endif()

# libq4gpu.so: the C interface of ../core/q4.h on q4g::Model (q4g_capi.cpp), for the server (../server). Built from
# the sources (position-independent code) for the emulator; the device build is build-device/libq4gpu.so of
# ../board/Makefile. ../core/q4_api.cpp is not part of it: q4g_capi.cpp defines the same functions. Only the q4_*
# and q4gpu_* functions are exported. The drafts (q4gpu_draft*) bring the lookup source and the policy (q4g_decode.cpp)
# and the draft module (q4g_mtp.cpp, q4g_mtp_kernels.cu, ../core/q4_mtp.cpp).
add_library(q4gpu SHARED q4g_capi.cpp q4g_model.cpp emu/q4g_emu.cpp q4g_host.cu q4g_nodes_twin.cpp q4g_state.cpp
            q4g_step.cpp q4g_tiles.cpp q4g_twin.cpp q4g_decode.cpp q4g_mtp.cpp q4g_mtp_kernels.cu q4g_dflash2.cpp
            q4g_dflash2_kernels.cu q4g_wide.cpp q4g_wide_kernels.cu q4g_fread.cpp q4g_dread.cpp
            ${Q4G_CORE_DIR}/q4_engine.cpp ${Q4G_CORE_DIR}/q4_model.cpp ${Q4G_CORE_DIR}/q4_rowtable.cpp ${Q4G_CORE_DIR}/q4_mtp.cpp
            ${Q4G_CORE_DIR}/q4_state.cpp ${Q4G_CORE_DIR}/q4_ops.cpp ${Q4G_CORE_DIR}/q4_tensor.cpp ${Q4G_CORE_DIR}/q4_file.cpp)
target_compile_definitions(q4gpu PRIVATE Q4G_EMU _FILE_OFFSET_BITS=64)
target_include_directories(q4gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${Q4G_CORE_DIR})
set_target_properties(q4gpu PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_link_options(q4gpu PRIVATE -Wl,--no-undefined)
find_package(Threads REQUIRED)
target_link_libraries(q4gpu PRIVATE Threads::Threads)
