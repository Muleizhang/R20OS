# R20 Operating System Makefile
# Pure-Rust, zero-external-dependency monolithic Linux-ABI OS
# Architectures: x86_64, aarch64, riscv64, loongarch64

CARGO        ?= cargo
RUSTC        ?= rustc
PYTHON       ?= python3
RUST_SYSROOT := $(shell $(RUSTC) --print sysroot)
RUST_HOST    := $(shell $(RUSTC) -vV | awk '/host:/ {print $$2}')
OBJCOPY      ?= LD_LIBRARY_PATH="$(RUST_SYSROOT)/lib" "$(RUST_SYSROOT)/lib/rustlib/$(RUST_HOST)/bin/rust-objcopy"
TARGET_DIR   ?= $(if $(CARGO_TARGET_DIR),$(CARGO_TARGET_DIR),target)
BUILD_DIR    ?= build
PROFILE      ?= release
ARCH         ?= x86_64
SMP          ?= 4
GUI_DISPLAY  ?= auto
MEMORY       ?=
MEMORY_FLAG  := $(if $(MEMORY),--memory $(MEMORY),)

ifeq ($(PROFILE),release)
CARGO_PROFILE_FLAG := --release
CARGO_OUT_DIR      := release
else
CARGO_PROFILE_FLAG :=
CARGO_OUT_DIR      := debug
endif

TARGET_x86_64      := x86_64-unknown-none
TARGET_aarch64     := aarch64-unknown-none
TARGET_riscv64     := riscv64gc-unknown-none-elf
TARGET_loongarch64 := loongarch64-unknown-none

HOST_CRATES := r20-core r20-mm r20-sched r20-vfs r20-drivers r20-net r20-abi \
               r20-arch-x86_64 r20-arch-aarch64 r20-arch-riscv64 r20-arch-loongarch64 r20-kernel

.PHONY: all test-host check-all build-x86_64 build-aarch64 build-riscv64 build-loongarch64 \
        build-all run run-gui desktop-image run-desktop verify-desktop smoke-all bench images clean

all: build-all

test-host:
	@for c in $(HOST_CRATES); do \
		echo "==> cargo test -p $$c"; \
		CARGO_TARGET_DIR=$(TARGET_DIR) $(CARGO) test -p $$c || exit 1; \
	done

check-all:
	@for t in $(TARGET_x86_64) $(TARGET_aarch64) $(TARGET_riscv64) $(TARGET_loongarch64); do \
		echo "==> cargo check -p r20-core --target $$t"; \
		CARGO_TARGET_DIR=$(TARGET_DIR) $(CARGO) check -p r20-core --target $$t || exit 1; \
	done

build-x86_64:
	@mkdir -p $(BUILD_DIR)
	CARGO_TARGET_DIR=$(TARGET_DIR) $(CARGO) build -p r20-kernel $(CARGO_PROFILE_FLAG) --target $(TARGET_x86_64)
	cp $(TARGET_DIR)/$(TARGET_x86_64)/$(CARGO_OUT_DIR)/r20-kernel $(BUILD_DIR)/r20-x86_64.elf

build-aarch64:
	@mkdir -p $(BUILD_DIR)
	CARGO_TARGET_DIR=$(TARGET_DIR) $(CARGO) build -p r20-kernel $(CARGO_PROFILE_FLAG) --target $(TARGET_aarch64)
	cp $(TARGET_DIR)/$(TARGET_aarch64)/$(CARGO_OUT_DIR)/r20-kernel $(BUILD_DIR)/r20-aarch64.elf
	$(OBJCOPY) -O binary $(BUILD_DIR)/r20-aarch64.elf $(BUILD_DIR)/r20-aarch64.bin

build-riscv64:
	@mkdir -p $(BUILD_DIR)
	CARGO_TARGET_DIR=$(TARGET_DIR) $(CARGO) build -p r20-kernel $(CARGO_PROFILE_FLAG) --target $(TARGET_riscv64)
	cp $(TARGET_DIR)/$(TARGET_riscv64)/$(CARGO_OUT_DIR)/r20-kernel $(BUILD_DIR)/r20-riscv64.elf

build-loongarch64:
	@mkdir -p $(BUILD_DIR)
	CARGO_TARGET_DIR=$(TARGET_DIR) $(CARGO) build -p r20-kernel $(CARGO_PROFILE_FLAG) --target $(TARGET_loongarch64)
	cp $(TARGET_DIR)/$(TARGET_loongarch64)/$(CARGO_OUT_DIR)/r20-kernel $(BUILD_DIR)/r20-loongarch64.elf

build-all: build-x86_64 build-aarch64 build-riscv64 build-loongarch64

images:
	$(PYTHON) tools/mk_initramfs.py
	$(PYTHON) tools/mk_test_disks.py

run:
	@test -f $(BUILD_DIR)/r20-$(ARCH).elf || $(MAKE) build-$(ARCH)
	@test -f $(BUILD_DIR)/initramfs-$(ARCH).cpio -a -f $(BUILD_DIR)/ext4.img -a -f $(BUILD_DIR)/fat32.img || $(MAKE) images
	$(PYTHON) tools/run_qemu.py --arch $(ARCH) --smp $(SMP) $(MEMORY_FLAG) --mode interactive

run-gui:
	@test -f $(BUILD_DIR)/r20-$(ARCH).elf || $(MAKE) build-$(ARCH)
	@test -f $(BUILD_DIR)/initramfs-$(ARCH).cpio -a -f $(BUILD_DIR)/ext4.img -a -f $(BUILD_DIR)/fat32.img || $(MAKE) images
	$(PYTHON) tools/run_qemu.py --arch $(ARCH) --smp $(SMP) $(MEMORY_FLAG) --mode gui --display $(GUI_DISPLAY)

desktop-image:
	$(PYTHON) tools/mk_desktop_rootfs.py

run-desktop:
	@test -f $(BUILD_DIR)/r20-$(ARCH).elf || $(MAKE) build-$(ARCH)
	@test -f $(BUILD_DIR)/initramfs-$(ARCH).cpio || $(PYTHON) tools/mk_initramfs.py
	@test -f $(BUILD_DIR)/desktop-$(ARCH).img || $(MAKE) desktop-image
	$(PYTHON) tools/run_qemu.py --arch $(ARCH) --smp $(SMP) $(MEMORY_FLAG) --mode desktop --display $(GUI_DISPLAY)

verify-desktop: build-x86_64
	@test -f $(BUILD_DIR)/initramfs-x86_64.cpio || $(PYTHON) tools/mk_initramfs.py
	@test -f $(BUILD_DIR)/desktop-x86_64.img || $(MAKE) desktop-image
	$(PYTHON) tools/verify_desktop_and_net.py

smoke-all: build-all images
	$(PYTHON) tools/qemu_smoke.py --arches x86_64,aarch64,riscv64,loongarch64 --mode smoke --smp 4 --with-disks --with-net --with-gpu --require-persist --require-wayland --parallel --kernel-dir $(BUILD_DIR)

bench: build-all images
	$(PYTHON) tools/qemu_smoke.py --arches x86_64,aarch64,riscv64,loongarch64 --mode bench --smp 4 --with-disks --with-net --with-gpu --kernel-dir $(BUILD_DIR)
	$(PYTHON) tools/bench_compare.py

clean:
	rm -rf $(TARGET_DIR) $(BUILD_DIR)
