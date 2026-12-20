# R20 OS

**R20** is a pure-Rust, **zero-external-crate-dependency** (`no_std` + `alloc`) monolithic Linux-ABI operating system targeting **four 64-bit architectures** (`x86_64`, `aarch64`, `riscv64`, and `loongarch64`) under QEMU.

## Architecture & Workspace Layout

All 12 kernel workspace crates depend only on `core`, `alloc`, and `r20-core` (strictly zero crates.io / third-party dependencies). Cross-subsystem calls flow through lock-rank-ordered traits and atomic vtables in `r20-core::services::KernelServices`.

```text
r20/
├── crates/
│   ├── r20-core/            # Frozen contracts: addr, errno, sync (LockRank), time/vDSO, HAL, ELF64, FDT, traits
│   ├── r20-mm/              # Per-CPU Buddy + 2 MiB THP + Slab allocator, VMA/mmap/COW/demand paging, memfd
│   ├── r20-sched/           # SMP EEVDF + RT (FIFO/RR) scheduler, work-stealing, futex, POSIX signals, wait4/clone
│   ├── r20-vfs/             # Dentry/page cache, tmpfs, procfs, sysfs, devfs, initramfs, read/write ext4 & FAT32, pipes
│   ├── r20-drivers/         # VirtIO PCI + MMIO (Modern/Legacy), Multi-Queue blk & net, VirtIO GPU/DRM-KMS, evdev, VT
│   ├── r20-net/             # Zero-unsafe IPv4/IPv6 stack, ARP/NDP, ICMP, UDP, TCP-CUBIC, AF_UNIX + SCM_RIGHTS, AF_NETLINK
│   ├── r20-abi/             # 150+ Linux 64-bit syscalls (x86_64 & asm-generic), ELF64/PT_INTERP loader, epoll, io_uring, signalfd, inotify
│   ├── r20-arch-x86_64/     # Multiboot2/PVH, 4-level paging, APIC/IOAPIC/TSC/SMP, SYSCALL/SYSRET, FXSAVE, vDSO
│   ├── r20-arch-aarch64/    # Linux Image header, 48-bit TTBR0/TTBR1, GICv2/v3, PSCI SMP, NEON/FP, vDSO
│   ├── r20-arch-riscv64/    # OpenSBI HSM SMP, Sv39 paging, PLIC, SBI timer/RFENCE, RV64GC FP, vDSO
│   ├── r20-arch-loongarch64/# DMW + 4-level PGDL/PGDH, EIOINTC/PCH-PIC/IPI SMP, LSX SIMD, vDSO
│   └── r20-kernel/          # Thin kernel entry, cmdline, disk/devfs wiring, SMP userspace runtime & PID 1 launch
├── user/
│   ├── r20-probe/           # Standalone no_std userspace verification & microbenchmark binary (4 arches)
│   └── r20-wayland/         # Standalone no_std Wayland wire-protocol compositor & SHM client (4 arches)
└── tools/                   # Automated QEMU 11.1.3 runner, initramfs/disk builders, benchmark reporter
```

## 4-Architecture Support Matrix

| Architecture | Rust Target | Boot / Firmware | Kernel PA / HHDM | Interrupts & SMP | Userspace ABI |
| --- | --- | --- | --- | --- | --- |
| `x86_64` | `x86_64-unknown-none` | Multiboot2 / PVH | `0x0200_0000` / `0xFFFF_8000_0000_0000` | xAPIC/IOAPIC, INIT-SIPI-SIPI | `SYSCALL`/`SYSRET`, `IA32_FS_BASE`, x86_64 syscall table |
| `aarch64` | `aarch64-unknown-none` | Linux ARM64 `Image` + FDT | `0x4008_0000` / `0xFFFF_8000_0000_0000` | GICv2/v3, PSCI `CPU_ON` | `SVC #0`, `TPIDR_EL0`, asm-generic syscall table |
| `riscv64` | `riscv64gc-unknown-none-elf` | OpenSBI + FDT | `0x8020_0000` / `0xFFFF_FFC0_0000_0000` | PLIC + SBI timer/RFENCE, HSM | `ECALL`, `tp`, asm-generic syscall table |
| `loongarch64` | `loongarch64-unknown-none` | Direct ELF + FDT | `0x8000_0000` / `0x9000_0000_0000_0000` | EIOINTC/PCH-PIC, IOCSR IPI | `SYSCALL 0`, `$tp`, asm-generic syscall table |

## Key Design & Performance Highlights

- **Strict Lock Hierarchy (`r20_core::sync::LockRank`)**: Enforceable lock ordering (`Vfs(10) < Mount(20) < Inode(30) < File(40) < Socket(50) < AddressSpace(60) < PageTable(70) < Process(80) < Sched(90) < WaitQueue(100) < Heap(110) < FrameAlloc(120) < Driver(130) < Console(140) < Irq(150)`) with IRQ-safe spinlocks, seqlocks, and tokenized `WaitQueue` wakeups eliminating lost wakeups.
- **Memory Management (`r20-mm`)**: Per-CPU order-0 Buddy magazines + 2 MiB Transparent Huge Pages (THP) with automatic 2 MiB -> 4 KiB split on partial `mprotect`/`munmap`/COW, per-CPU Slab caches, and reference-counted `FrameRef`s with exact zero-leak invariants.
- **SMP Scheduler & Userspace Runtime (`r20-sched`, `r20-kernel`)**:
  - EEVDF fair scheduling + `SCHED_FIFO`/`SCHED_RR` real-time queues + non-blocking cross-CPU work stealing.
  - Lock-free per-CPU `CURRENT_EXEC_PTR` syscall fast path and bounded recycled 64 KiB `KSTACK_CACHE` pool for low-latency `fork`/`clone`.
  - Race-free SMP stack handoff (`on_cpu` + deadlock-free per-CPU bounce stack) and per-CPU hardware page-table pinning with IRQ-enabled deferred `AddressSpace` reclamation.
- **Linux ABI, I/O, Wayland Desktop & Virtualization (`r20-abi`, `r20-vfs`, `r20-drivers`, `r20-net`)**:
  - Embedded per-arch ELF64 vDSO (`clock_gettime` via `vvar` seqlock: 15–35× faster than syscall) + `__vdso_rt_sigreturn`, plus real `PT_INTERP` PIE dynamic ELF loading (`/lib/r20-ld.so` + `/bin/r20-dyn-hello`).
  - `epoll`, `eventfd`, `timerfd`, `signalfd4`, `inotify`, `flock`, `PR_SET_PDEATHSIG`, `memfd`, true zero-copy page-chunked `splice`/`sendfile`/`tee`, and full `io_uring` SQ/CQ ring operations.
  - Full Wayland/wlroots/libdrm/libudev/seatd kernel stack: VirtIO PCI & MMIO drivers (Multi-Queue block `num-queues=4` and net `mq=on`), DRM/KMS (`/dev/dri/card0` `226:0` & `/dev/dri/renderD128` `226:128` with planes, atomic modesetting, EDID, page-flip vblank events, dumb buffers, PRIME), `evdev` (`/dev/input/eventN` `13:64+N`), VT console (`/dev/tty0..7` `4:0..7` with `VT_*`/`KD*`/`KDGKBMODE`), full `/sys/dev/char` + `/sys/class/{drm,input}` + `/sys/devices/pci*` sysfs topology, and `AF_NETLINK` `NETLINK_KOBJECT_UEVENT` coldplug/hotplug.
  - Standalone zero-libc pure-Rust Wayland wire-protocol compositor & SHM client (`user/r20-wayland`: `/bin/r20-wl-compositor` + `/bin/r20-wl-client`) running end-to-end across all 4 architectures.
  - Zero-`unsafe` IPv4/IPv6 network stack (65535 loopback MTU / 32 KiB MSS, TCP-CUBIC, UDP, ICMP, ARP/NDP, SLIRP, `AF_UNIX` + `SCM_RIGHTS`/`MSG_CMSG_CLOEXEC`/`SO_PEERCRED`) and persistent ext4 + FAT32 filesystems (`e2fsck -fn` and `fsck.fat -n` clean).

## Building, Testing & Benchmarking

Requires Rust toolchain `1.96.0` (configured in `rust-toolchain.toml` with bare-metal `rust-std` targets and sysroot `rust-lld`/`rust-objcopy`), Python 3, and QEMU (`qemu-system-{x86_64,aarch64,riscv64,loongarch64}`).

```bash
cd r20

# Run all 12 crates' host unit tests
make test-host

# Build release kernel images for all 4 architectures -> build/r20-<arch>.elf (+ r20-aarch64.bin)
make build-all

# Build a single architecture
make build-x86_64      # or build-aarch64, build-riscv64, build-loongarch64

# Generate initramfs (BusyBox + r20-probe + PT_INTERP dynamic ELF pair + r20-wl-compositor/client) and ext4/FAT32 test disks
make images

# Launch interactive text-mode QEMU shell (x86_64 / aarch64 / riscv64 / loongarch64)
make run ARCH=x86_64

# Launch GUI desktop QEMU window (VirtIO-GPU + Wayland compositor + serial shell)
make run-gui ARCH=x86_64
# Optional display override: make run-gui ARCH=x86_64 GUI_DISPLAY=gtk   (or sdl, vnc, auto)

# Build and launch full 1080p Alpine Linux Wayland + XWayland desktop (seatd + labwc + foot + Firefox 136 + SLIRP net)
make desktop-image
make run-desktop ARCH=x86_64

# Run full 4-architecture SMP QEMU smoke suite (BusyBox + PT_INTERP + 15 r20-probe suites + Wayland desktop + MQ/SLIRP/GPU + host fsck)
make smoke-all

# Run 4-architecture 14-metric microbenchmark suite -> build/bench_report.{md,json}
make bench

# Run custom QEMU matrix directly
python3 tools/qemu_smoke.py --arches x86_64,aarch64,riscv64,loongarch64 \
    --mode smoke --smp 4 --with-disks --with-net --with-gpu --require-persist --require-wayland --parallel
```

Latest 4-architecture microbenchmark results are written to `build/bench_report.md` and `build/bench_report.json`.
