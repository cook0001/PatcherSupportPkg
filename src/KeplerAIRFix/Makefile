# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.

CC := clang
ARCH_FLAGS := -arch x86_64 -mmacosx-version-min=13.0
WARN_FLAGS := -Wall -Wextra -Werror -Wno-unused-parameter

BUILD_DIR := build
PSP_ROOT := ../..
UPSTREAM_BUNDLE := $(PSP_ROOT)/Universal-Binaries/12.0 Beta 6-3802/System/Library/Extensions/GeForceAIRPlugin.bundle/Contents/MacOS
STUB_UPSTREAM := $(BUILD_DIR)/GeForceAIRPlugin_upstream.dylib
INTERPOSER := $(BUILD_DIR)/GeForceAIRPlugin
TEST_BIN := $(BUILD_DIR)/test_kepler_air_fix

INSTALL_ID := /System/Library/Extensions/GeForceAIRPlugin.bundle/Contents/MacOS/GeForceAIRPlugin
UPSTREAM_ID := /System/Library/Extensions/GeForceAIRPlugin.bundle/Contents/MacOS/GeForceAIRPlugin_upstream.dylib

.PHONY: all test clean

all: $(INTERPOSER)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# Prepare a local link-time copy of the upstream wrapper with its re-exported install_name.
$(STUB_UPSTREAM): | $(BUILD_DIR)
	@if [ -f "$(UPSTREAM_BUNDLE)/GeForceAIRPlugin_upstream.dylib" ]; then \
		cp "$(UPSTREAM_BUNDLE)/GeForceAIRPlugin_upstream.dylib" "$@"; \
	else \
		cp "$(UPSTREAM_BUNDLE)/GeForceAIRPlugin" "$@"; \
		install_name_tool -id "$(UPSTREAM_ID)" "$@"; \
		codesign -f -s - "$@" >/dev/null 2>&1; \
	fi

$(INTERPOSER): GeForceAIRPluginInterposer.c KeplerNoInlineReroll.c KeplerNoInlineReroll.h $(STUB_UPSTREAM) | $(BUILD_DIR)
	$(CC) $(ARCH_FLAGS) $(WARN_FLAGS) -O2 -fvisibility=hidden -dynamiclib \
		-install_name "$(INSTALL_ID)" \
		-compatibility_version 0.0.0 -current_version 0.0.0 \
		-Wl,-reexport_library,$(STUB_UPSTREAM) \
		GeForceAIRPluginInterposer.c KeplerNoInlineReroll.c -o $@
	codesign -f -s - --identifier com.apple.GeForceAIRPlugin $@

$(TEST_BIN): tests/test_kepler_air_fix.c KeplerNoInlineReroll.c KeplerNoInlineReroll.h | $(BUILD_DIR)
	$(CC) $(ARCH_FLAGS) $(WARN_FLAGS) -O2 \
		tests/test_kepler_air_fix.c KeplerNoInlineReroll.c -o $@

test: $(INTERPOSER) $(TEST_BIN)
	./$(TEST_BIN) "$(PSP_ROOT)"

clean:
	rm -rf $(BUILD_DIR)
