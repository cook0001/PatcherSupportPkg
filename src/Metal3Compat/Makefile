# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.
# Build & test system for libMetal3Compat.dylib

CC := clang
SDKROOT ?= $(shell xcrun --show-sdk-path)
BUILD_DIR := build
VERSION := 0.1.0
INSTALL_NAME ?= @rpath/libMetal3Compat.dylib

COMMON_FLAGS := \
	-arch x86_64 \
	-isysroot "$(SDKROOT)" \
	-mmacosx-version-min=13.0 \
	-Iinclude -Isrc \
	-DM3C_VERSION='"$(VERSION)"' \
	-fstack-protector-strong \
	-Wall -Wextra -Werror

CFLAGS := $(COMMON_FLAGS) -std=c11 -fvisibility=hidden -O2 -DNDEBUG
OBJCFLAGS := $(COMMON_FLAGS) -fobjc-arc -fvisibility=hidden -O2 -DNDEBUG
LDFLAGS := \
	-arch x86_64 \
	-isysroot "$(SDKROOT)" \
	-mmacosx-version-min=13.0 \
	-dynamiclib \
	-install_name "$(INSTALL_NAME)" \
	-current_version "$(VERSION)" \
	-compatibility_version "0.1.0" \
	-framework Foundation -framework Metal -framework MetalFX \
	-lcompression -lobjc

SANITIZE_FLAGS := \
	-arch x86_64 \
	-isysroot "$(SDKROOT)" \
	-mmacosx-version-min=13.0 \
	-O1 -g -fno-omit-frame-pointer \
	-fsanitize=address,undefined \
	-Iinclude -Isrc \
	-Wall -Wextra -Werror

DYLIB := $(BUILD_DIR)/libMetal3Compat.dylib

.PHONY: all test test-hw test-stress analyze clean

all: $(DYLIB)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/m3c_policy.o: src/m3c_policy.c src/m3c_policy.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/m3c_shader.o: src/m3c_shader.c src/m3c_shader.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/m3c_io_queue.o: src/m3c_io_queue.m src/m3c_io_queue.h | $(BUILD_DIR)
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(BUILD_DIR)/m3c_metalfx.o: src/m3c_metalfx.m src/m3c_metalfx.h | $(BUILD_DIR)
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(BUILD_DIR)/m3c_runtime.o: src/m3c_runtime.m include/metal3_compat.h src/m3c_policy.h src/m3c_shader.h src/m3c_io_queue.h src/m3c_metalfx.h | $(BUILD_DIR)
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(DYLIB): $(BUILD_DIR)/m3c_policy.o $(BUILD_DIR)/m3c_shader.o $(BUILD_DIR)/m3c_io_queue.o $(BUILD_DIR)/m3c_metalfx.o $(BUILD_DIR)/m3c_runtime.o
	$(CC) $(LDFLAGS) $^ -o $@
	codesign -f -s - -i org.patchcraft.libMetal3Compat $@

test: $(DYLIB)
	$(CC) $(SANITIZE_FLAGS) -std=c11 src/m3c_policy.c src/m3c_shader.c tests/test_unit.c -o $(BUILD_DIR)/test_unit
	$(BUILD_DIR)/test_unit
	$(CC) $(SANITIZE_FLAGS) -fno-objc-arc -Wno-deprecated-declarations \
		tests/test_runtime.m $(DYLIB) -Wl,-rpath,@executable_path \
		-framework Foundation -framework Metal -framework MetalFX -lcompression -lobjc \
		-o $(BUILD_DIR)/test_runtime
	$(BUILD_DIR)/test_runtime

test-hw: $(DYLIB)
	$(CC) -arch x86_64 -isysroot "$(SDKROOT)" -mmacosx-version-min=14.0 -O2 -fobjc-arc \
		-Iinclude -Isrc -Wall -Wextra -Werror -Wno-deprecated-declarations \
		tests/test_dual_gpu_hw.m $(DYLIB) -Wl,-rpath,@executable_path \
		-framework Foundation -framework Metal -framework MetalFX -framework IOSurface -lcompression \
		-o $(BUILD_DIR)/test_dual_gpu_hw
	$(BUILD_DIR)/test_dual_gpu_hw

test-stress: $(DYLIB)
	$(CC) -arch x86_64 -isysroot "$(SDKROOT)" -mmacosx-version-min=14.0 -O2 -fobjc-arc \
		-Iinclude -Isrc -Wall -Wextra -Werror -Wno-deprecated-declarations \
		tests/test_comprehensive_stress.m $(DYLIB) -Wl,-rpath,@executable_path \
		-framework Foundation -framework Metal -framework MetalFX -lcompression \
		-o $(BUILD_DIR)/test_comprehensive_stress
	$(BUILD_DIR)/test_comprehensive_stress

analyze:
	$(CC) --analyze -Xanalyzer -analyzer-output=text -Xanalyzer -analyzer-werror $(CFLAGS) src/m3c_policy.c
	$(CC) --analyze -Xanalyzer -analyzer-output=text -Xanalyzer -analyzer-werror $(CFLAGS) src/m3c_shader.c
	$(CC) --analyze -Xanalyzer -analyzer-output=text -Xanalyzer -analyzer-werror $(OBJCFLAGS) src/m3c_io_queue.m
	$(CC) --analyze -Xanalyzer -analyzer-output=text -Xanalyzer -analyzer-werror $(OBJCFLAGS) src/m3c_metalfx.m
	$(CC) --analyze -Xanalyzer -analyzer-output=text -Xanalyzer -analyzer-werror $(OBJCFLAGS) src/m3c_runtime.m

clean:
	rm -rf $(BUILD_DIR)
