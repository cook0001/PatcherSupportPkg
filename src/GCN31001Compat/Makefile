# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.

CC := clang
ARCH_FLAGS := -arch x86_64 -mmacosx-version-min=12.0
WARN_FLAGS := -Wall -Wextra -Werror
OBJC_FLAGS := -fobjc-arc -framework Foundation -framework Metal

BUILD_DIR := build
DYLIB := $(BUILD_DIR)/GCN31001Compat.dylib
TEST_BIN := $(BUILD_DIR)/test_gcn31001_compat

.PHONY: all test clean

all: $(DYLIB)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(DYLIB): GCN31001Compat.m | $(BUILD_DIR)
	$(CC) $(ARCH_FLAGS) $(WARN_FLAGS) -O2 -dynamiclib \
		-install_name @loader_path/GCN31001Compat.dylib \
		-compatibility_version 1.0.0 -current_version 1.0.0 \
		$(OBJC_FLAGS) $< -o $@

$(TEST_BIN): tests/test_gcn31001_compat.m | $(BUILD_DIR)
	$(CC) $(ARCH_FLAGS) $(WARN_FLAGS) -O2 \
		$(OBJC_FLAGS) -framework IOSurface $< -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
