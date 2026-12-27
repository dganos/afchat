# board/Makefile: the device build of ../gpu (kernels, tests) and the two measurement programs, for the
# Jetson AGX Orin (ARCH=sm_87, default) and Hopper H100 / MIG (ARCH=sm_90). Run it from this folder:
#
#   make -j4                  the library objects, the test programs, bench_lin and bench_step
#   make ARCH=sm_90 -j4       build for Hopper H100 / MIG
#   make ARCH=sm_90 sass      compile-only SASS & resource verification via ../gpu/tools/check_sass.sh
#   make ARCH=sm_90 tests     builds, then runs every device test; prints "<name> PASS|FAIL", exit 1 on any failure
#   make bench                builds, then runs bench_lin and bench_step (arguments: BENCH_LIN_ARGS, BENCH_STEP_ARGS)
#   make clean
#
# Variables: CUDA (toolkit directory, bin/nvcc), BUILD (output directory), ARCH (nvcc -arch).
# Arithmetic as in ../gpu/README.md "The arithmetic": --fmad=false for nvcc, -ffp-contract=off for all host
# code. Q4G_EMU is not defined: this is the device build.

SHELL := /bin/bash

CUDA  ?= /usr/local/cuda
BUILD ?= build-device
ARCH  ?= sm_87

RT_BOARD_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
HERE ?= $(RT_BOARD_DIR)
GPU  ?= $(RT_BOARD_DIR)/../gpu
CORE ?= $(RT_BOARD_DIR)/../core
GPU_TESTS ?= $(GPU)/tests
GPU_TOOLS ?= $(GPU)/tools

NVCC ?= $(CUDA)/bin/nvcc
CXX  ?= g++

GPU_TESTS_PARENT := $(patsubst %/,%,$(dir $(abspath $(GPU_TESTS))))
NVFLAGS  := -arch=$(ARCH) -O3 -std=c++17 --fmad=false -Xcompiler -ffp-contract=off -Xcompiler -fno-strict-aliasing \
            -I$(GPU) -I$(GPU)/emu -I$(GPU_TESTS_PARENT) -MMD -MP
CXXFLAGS := -O2 -std=c++17 -ffp-contract=off -fno-strict-aliasing -Wall -Wextra -I$(GPU) -I$(GPU)/emu -I$(GPU_TESTS_PARENT) -MMD -MP

# libcudart: lib64, then lib, then targets/*/lib; the unversioned name first, else a versioned one (a toolkit
# from pip has only libcudart.so.<major>). Linked by its path, found at run time through the rpath.
CUDART := $(firstword $(wildcard \
            $(CUDA)/lib64/libcudart.so $(CUDA)/lib/libcudart.so $(CUDA)/targets/*/lib/libcudart.so \
            $(CUDA)/lib64/libcudart.so.[0-9]* $(CUDA)/lib/libcudart.so.[0-9]* $(CUDA)/targets/*/lib/libcudart.so.[0-9]*))
ifeq ($(CUDART)$(filter clean,$(MAKECMDGOALS)),)
$(error no libcudart.so in $(CUDA)/lib64, $(CUDA)/lib or $(CUDA)/targets/*/lib; set CUDA=<toolkit directory>)
endif
CUDART_DIR := $(patsubst %/,%,$(dir $(CUDART)))
LDLIBS := $(CUDART) -Wl,-rpath,$(CUDART_DIR) -ldl -lpthread -lrt

# The library: the kernel translation unit and device memory (nvcc), the host code (g++).
LIB_CU  := q4g_host q4g_rt_cuda q4g_wide_kernels q4g_fread_kernels q4g_dread_kernels q4g_dflash2_kernels
LIB_CPP := q4g_tiles q4g_twin q4g_nodes_twin q4g_state q4g_step q4g_wide q4g_fread q4g_dread
LIB_OBJ := $(LIB_CU:%=$(BUILD)/%.o) $(LIB_CPP:%=$(BUILD)/%.o)

# Test programs (optional; require gpu/tests/ if invoked).
TEST_CU   := test_mma test_math testcli
TEST_CPP  := test_tiles test_planes test_lin_tc4 test_lin_tc8 test_lin_multi test_lin_f16 test_nodes test_state test_step test_real_sizes \
             test_ops_ref test_attn test_wide test_gemm test_fread test_fread_step test_dread \
             test_model test_decode test_mtp test_mtp_wired test_wide_model test_dflash2
CORE_SRC  := q4_ops q4_tensor q4_file
CORE_OBJ  := $(CORE_SRC:%=$(BUILD)/core_%.o)
TESTS     := test_mma test_tiles test_planes test_lin_tc4 test_lin_tc8 test_lin_multi test_lin_f16 test_math test_nodes \
             test_ops_ref test_state test_step test_attn test_real_sizes test_wide test_gemm test_fread test_fread_step test_dread test_decode test_dflash2
BENCHES   := bench_lin bench_step

BENCH_LIN_ARGS  ?=
BENCH_STEP_ARGS ?=
PYTHON ?= python3

.PHONY: all tests bench sass clean
all: $(BUILD)/libq4gpu.so $(BUILD)/run_model

$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: $(GPU)/%.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(BUILD)/%.o: $(GPU)/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_CU:%=$(BUILD)/%.o): $(BUILD)/%.o: $(GPU_TESTS)/%.cpp | $(BUILD)
	$(NVCC) $(NVFLAGS) -x cu -c $< -o $@

$(TEST_CPP:%=$(BUILD)/%.o): $(BUILD)/%.o: $(GPU_TESTS)/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(CORE) -D_FILE_OFFSET_BITS=64 -c $< -o $@

$(BENCHES:%=$(BUILD)/%.o): $(BUILD)/%.o: $(HERE)/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/core_%.o: $(CORE)/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -D_FILE_OFFSET_BITS=64 -I$(CORE) -c $< -o $@

$(BUILD)/test_ops_ref: $(BUILD)/test_ops_ref.o $(CORE_OBJ) $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD)/test_attn: $(BUILD)/test_attn.o $(CORE_OBJ) $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)

MODEL_CORE_SRC := q4_api q4_engine q4_model q4_mtp q4_rowtable q4_state
MODEL_CORE_OBJ := $(MODEL_CORE_SRC:%=$(BUILD)/core_%.o)
$(BUILD)/q4g_model.o: CXXFLAGS += -I$(CORE) -D_FILE_OFFSET_BITS=64
$(BUILD)/q4g_mtp.o: CXXFLAGS += -I$(CORE) -D_FILE_OFFSET_BITS=64
$(BUILD)/q4g_dflash2.o: CXXFLAGS += -I$(CORE) -D_FILE_OFFSET_BITS=64
MTP_OBJ := $(BUILD)/q4g_mtp.o $(BUILD)/q4g_mtp_kernels.o
DFLASH2_OBJ := $(BUILD)/q4g_dflash2.o

$(BUILD)/test_model: $(BUILD)/test_model.o $(BUILD)/q4g_model.o $(BUILD)/q4g_decode.o $(MODEL_CORE_OBJ) $(CORE_OBJ) $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD)/test_decode: $(BUILD)/test_decode.o $(BUILD)/q4g_model.o $(BUILD)/q4g_decode.o $(MODEL_CORE_OBJ) $(CORE_OBJ) $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD)/test_mtp: $(BUILD)/test_mtp.o $(BUILD)/q4g_model.o $(BUILD)/q4g_decode.o $(MTP_OBJ) $(MODEL_CORE_OBJ) $(CORE_OBJ) $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD)/test_mtp_wired: $(BUILD)/test_mtp_wired.o $(BUILD)/q4g_model.o $(BUILD)/q4g_decode.o $(MTP_OBJ) $(MODEL_CORE_OBJ) $(CORE_OBJ) $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD)/test_wide_model: $(BUILD)/test_wide_model.o $(BUILD)/q4g_model.o $(BUILD)/q4g_decode.o $(MTP_OBJ) $(MODEL_CORE_OBJ) $(CORE_OBJ) $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD)/test_dflash2: $(BUILD)/test_dflash2.o $(BUILD)/q4g_model.o $(BUILD)/q4g_decode.o $(MTP_OBJ) $(DFLASH2_OBJ) $(MODEL_CORE_OBJ) $(CORE_OBJ) $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD)/%: $(BUILD)/%.o $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)

# Every test alone; its output goes to $(BUILD)/<name>.log, the last lines are shown when it fails. The numpy
# test of the tile layouts and the small-model / MTP tests run when python3 has numpy.
tests: $(addprefix $(BUILD)/,$(TESTS) testcli test_model test_mtp test_mtp_wired test_wide_model)
	@failed=0; \
	for t in $(TESTS); do \
	    start=$$(date +%s); \
	    env_vars=""; \
	    if [ $$t != test_dread ]; then env_vars="Q4G_DECODE_PATH=int"; fi; \
	    if env $$env_vars $(BUILD)/$$t > $(BUILD)/$$t.log 2>&1; then r=PASS; else r=FAIL; failed=1; fi; \
	    printf '%-22s %s  (%ss, log %s)\n' $$t $$r $$(( $$(date +%s) - start )) $(BUILD)/$$t.log; \
	    if [ $$r = FAIL ]; then tail -n 20 $(BUILD)/$$t.log | sed 's/^/    /'; fi; \
	done; \
	if $(PYTHON) -c 'import numpy' > /dev/null 2>&1; then \
	    if $(PYTHON) $(GPU_TESTS)/test_tiles_numpy.py --cli $(BUILD)/testcli > $(BUILD)/test_tiles_numpy.log 2>&1; \
	    then r=PASS; else r=FAIL; failed=1; fi; \
	    printf '%-22s %s  (log %s)\n' test_tiles_numpy $$r $(BUILD)/test_tiles_numpy.log; \
	    if $(PYTHON) $(GPU_TESTS)/make_model_files.py --out-weights $(BUILD)/model16/m.q4w --out-tables $(BUILD)/model16/m.q4t > $(BUILD)/model16.log 2>&1 \
	       && $(PYTHON) $(GPU_TESTS)/make_mtp_files.py --out-dir $(BUILD)/mtp18 > $(BUILD)/mtp18.log 2>&1; then \
	        for spec in \
	            "test_model:Q4G_READ_PATH=int $(BUILD)/test_model $(BUILD)/model16/m.q4w $(BUILD)/model16/m.q4t" \
	            "test_model_prefix:Q4G_READ_PATH=int $(BUILD)/test_model $(BUILD)/model16/m.q4w $(BUILD)/model16/m.q4t prefix" \
	            "test_model_draft:Q4G_READ_PATH=int $(BUILD)/test_model $(BUILD)/model16/m.q4w $(BUILD)/model16/m.q4t draft right" \
	            "test_decode_model:Q4G_READ_PATH=int $(BUILD)/test_decode $(BUILD)/model16/m.q4w $(BUILD)/model16/m.q4t" \
	            "test_wide_model:Q4G_READ_PATH=int $(BUILD)/test_wide_model $(BUILD)/model16/m.q4w $(BUILD)/model16/m.q4t" \
	            "test_wide_snap:Q4G_READ_PATH=int $(BUILD)/test_wide_model snap $(BUILD)/model16/m.q4w $(BUILD)/model16/m.q4t" \
	            "test_wide_mtp:Q4G_READ_PATH=int $(BUILD)/test_wide_model mtp $(BUILD)/mtp18" \
	            "test_mtp:Q4G_DECODE_PATH=int $(BUILD)/test_mtp $(BUILD)/mtp18" \
	            "test_mtp_wired:Q4G_DECODE_PATH=int $(BUILD)/test_mtp_wired $(BUILD)/mtp18"; do \
	            name=$${spec%%:*}; cmd=$${spec#*:}; \
	            start=$$(date +%s); \
	            if eval "$$cmd" > $(BUILD)/$$name.log 2>&1; then r=PASS; else r=FAIL; failed=1; fi; \
	            printf '%-22s %s  (%ss, log %s)\n' $$name $$r $$(( $$(date +%s) - start )) $(BUILD)/$$name.log; \
	            if [ $$r = FAIL ]; then tail -n 20 $(BUILD)/$$name.log | sed 's/^/    /'; fi; \
	        done; \
	    else \
	        printf '%-22s FAIL  (model fixture setup failed)\n' model_fixtures; failed=1; \
	    fi; \
	else \
	    printf '%-22s SKIP  (no python3 with numpy)\n' test_tiles_numpy; \
	    printf '%-22s SKIP  (no python3 with numpy)\n' model_tests; \
	fi; \
	if [ $$failed -ne 0 ]; then echo "tests: FAILED"; exit 1; fi; \
	echo "tests: all passed"

bench: $(addprefix $(BUILD)/,$(BENCHES))
	$(BUILD)/bench_lin $(BENCH_LIN_ARGS) 2>&1 | tee $(BUILD)/bench_lin.log; test $${PIPESTATUS[0]} -eq 0
	$(BUILD)/bench_step $(BENCH_STEP_ARGS) 2>&1 | tee $(BUILD)/bench_step.log; test $${PIPESTATUS[0]} -eq 0

sass:
	GPU="$(GPU)" GPU_TESTS="$(GPU_TESTS)" $(GPU_TOOLS)/check_sass.sh $(CUDA) $(BUILD)/sass $(ARCH)

clean:
	rm -rf $(BUILD)

.SECONDARY:
-include $(wildcard $(BUILD)/*.d)

# run_model: the whole model from the converted files (../gpu/q4g_model.cpp), draft-and-verify decoding
# (../gpu/q4g_decode.cpp), with the loader, row tables, forward pass and C interface of ../core (the reference of
# --check-ref).
#   make -j4 build-device/run_model
#   build-device/run_model --weights W.q4w --tables W.q4t --tokens "id id ..." --gen N [--check-ref K]
$(BUILD)/run_model.o: $(HERE)/run_model.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(CORE) -I$(CUDA)/include -c $< -o $@
$(BUILD)/run_model: $(BUILD)/run_model.o $(BUILD)/q4g_model.o $(BUILD)/q4g_decode.o $(MTP_OBJ) $(DFLASH2_OBJ) $(MODEL_CORE_OBJ) $(CORE_OBJ) $(LIB_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)
all: $(BUILD)/run_model

# libq4gpu.so: the C interface of ../core/q4.h on q4g::Model (../gpu/q4g_capi.cpp), for the server (../server):
#   make -j4 build-device/libq4gpu.so
#   python -m server ... --library board/build-device/libq4gpu.so --weights W.q4w --tables W.q4t
# Its objects are position-independent and only the q4_* and q4gpu_* functions are exported, so they are built apart
# ($(BUILD)/pic). ../core/q4_api.cpp is not part of it (q4g_capi.cpp defines the same functions).
# The drafts of q4gpu_draft: the lookup source and the policy (q4g_decode), the draft module (q4g_mtp, its kernel
# translation unit q4g_mtp_kernels, ../core/q4_mtp.cpp). The wide prompt steps: q4g_wide, q4g_wide_kernels.
PIC_CU   := q4g_host q4g_rt_cuda q4g_mtp_kernels q4g_wide_kernels q4g_fread_kernels q4g_dread_kernels q4g_dflash2_kernels
PIC_CPP  := q4g_tiles q4g_twin q4g_nodes_twin q4g_state q4g_step q4g_wide q4g_fread q4g_dread q4g_model q4g_decode q4g_mtp q4g_dflash2 q4g_capi
PIC_CORE := q4_engine q4_model q4_rowtable q4_state q4_ops q4_tensor q4_file q4_mtp
PIC_OBJ  := $(PIC_CU:%=$(BUILD)/pic/%.o) $(PIC_CPP:%=$(BUILD)/pic/%.o) $(PIC_CORE:%=$(BUILD)/pic/core_%.o)
$(BUILD)/pic:
	mkdir -p $@
$(BUILD)/pic/%.o: $(GPU)/%.cu | $(BUILD)/pic
	$(NVCC) $(NVFLAGS) -Xcompiler -fPIC -Xcompiler -fvisibility=hidden -c $< -o $@
$(BUILD)/pic/%.o: $(GPU)/%.cpp | $(BUILD)/pic
	$(CXX) $(CXXFLAGS) -fPIC -fvisibility=hidden -I$(CORE) -D_FILE_OFFSET_BITS=64 -c $< -o $@
$(BUILD)/pic/core_%.o: $(CORE)/%.cpp | $(BUILD)/pic
	$(CXX) $(CXXFLAGS) -fPIC -fvisibility=hidden -D_FILE_OFFSET_BITS=64 -I$(CORE) -c $< -o $@
$(BUILD)/libq4gpu.so: $(PIC_OBJ)
	$(CXX) -shared $^ -o $@ -Wl,--no-undefined $(LDLIBS)
all: $(BUILD)/libq4gpu.so
-include $(wildcard $(BUILD)/pic/*.d)
