# R20 OS

**R20** is a pure-Rust, **zero-external-crate-dependency** (`no_std` + `alloc`) monolithic Linux 64-bit ABI operating system targeting **four 64-bit architectures** (`x86_64`, `aarch64`, `riscv64`, and `loongarch64`) under QEMU.

Built around three goals — **efficiency, simplicity, and reliability** — R20 runs an unmodified **Debian 13 (`trixie`, `glibc 2.41`)** zero-systemd Wayland + XWayland 1080p desktop (`seatd` + `labwc` + `foot` + `yambar` + `fuzzel` + **Firefox ESR 153**), persistent read/write ext4 root storage, QEMU SLIRP host-inherited networking, and native `apt` / `.deb` / rootless `AppImage` package management.

## Architecture & Workspace Layout

All 12 kernel workspace crates depend only on `core`, `alloc`, and `r20-core` (**strictly zero crates.io / third-party dependencies**). Cross-subsystem calls flow through lock-rank-ordered traits and atomic vtables in `r20-core::services::KernelServices`.

```text
R20OS/
├── crates/
│   ├── r20-core/             # Contracts: addr, errno, sync (LockRank), time/vDSO, HAL, ELF64, FDT, traits
│   ├── r20-mm/               # Per-CPU Buddy + 2 MiB THP + Slab, VMA/mmap/mremap/COW/demand paging, memfd
│   ├── r20-sched/            # SMP EEVDF + RT (FIFO/RR) scheduler, work-stealing, futex, POSIX signals, clone/wait4
│   ├── r20-vfs/              # Dentry/page cache, O_PATH, tmpfs, procfs, sysfs, devfs/devpts, initramfs, RW ext4 & FAT32
│   ├── r20-drivers/          # VirtIO PCI & MMIO (MQ blk/net, GPU 2D + cursorq, input), DRM/KMS, evdev, PTY, VT
│   ├── r20-net/              # Zero-unsafe IPv4/IPv6, ARP/NDP, ICMP, UDP, TCP-CUBIC, AF_UNIX (SCM_RIGHTS/CRED), AF_NETLINK
│   ├── r20-abi/              # 160+ Linux 64-bit syscalls (x86_64 & asm-generic), ELF64/PT_INTERP, epoll, io_uring, POSIX timers
│   ├── r20-arch-x86_64/      # Multiboot2/PVH, 4-level paging, APIC/IOAPIC/TSC/SMP, SYSCALL/SYSRET, FXSAVE, vDSO
│   ├── r20-arch-aarch64/     # Linux Image header, 48-bit TTBR0/TTBR1, GICv2/v3, PSCI SMP, NEON/FP, vDSO
│   ├── r20-arch-riscv64/     # OpenSBI HSM SMP, Sv39 paging, PLIC, SBI timer/RFENCE, RV64GC FP, vDSO
│   ├── r20-arch-loongarch64/ # DMW + 4-level PGDL/PGDH, EIOINTC/PCH-PIC/IPI SMP, LSX SIMD, vDSO
│   └── r20-kernel/           # Thin kernel entry, cmdline, device wiring, SMP userspace runtime & PID 1 launch
├── user/
│   ├── r20-probe/            # Standalone no_std verification & 14-metric microbenchmark suite (4 arches)
│   └── r20-wayland/          # Standalone no_std Wayland wire-protocol compositor & SHM client (4 arches)
└── tools/                    # QEMU runner, Debian 13 desktop ext4 builder, 4-arch smoke & desktop verifiers
```

## 4-Architecture Support Matrix

| Architecture | Rust Target | Boot / Firmware | Kernel PA / HHDM | Interrupts & SMP | Userspace ABI |
| --- | --- | --- | --- | --- | --- |
| `x86_64` | `x86_64-unknown-none` | Multiboot2 / PVH | `0x0200_0000` / `0xFFFF_8000_0000_0000` | xAPIC/IOAPIC, INIT-SIPI-SIPI | `SYSCALL`/`SYSRET`, `IA32_FS_BASE`, x86_64 table |
| `aarch64` | `aarch64-unknown-none` | Linux ARM64 `Image` + FDT | `0x4008_0000` / `0xFFFF_8000_0000_0000` | GICv2/v3, PSCI `CPU_ON` | `SVC #0`, `TPIDR_EL0`, asm-generic table |
| `riscv64` | `riscv64gc-unknown-none-elf` | OpenSBI + FDT | `0x8020_0000` / `0xFFFF_FFC0_0000_0000` | PLIC + SBI timer/RFENCE, HSM | `ECALL`, `tp`, asm-generic table |
| `loongarch64` | `loongarch64-unknown-none` | Direct ELF + FDT | `0x8000_0000` / `0x9000_0000_0000_0000` | EIOINTC/PCH-PIC, IOCSR IPI | `SYSCALL 0`, `$tp`, asm-generic table |

## Key Design & Performance Highlights

- **Strict Lock Hierarchy (`LockRank`)**: Enforceable lock ordering (`Vfs(10) < Mount(20) < Inode(30) < File(40) < Socket(50) < AddressSpace(60) < PageTable(70) < Process(80) < Sched(90) < WaitQueue(100) < Heap(110) < FrameAlloc(120) < Driver(130) < Console(140) < Irq(150)`) with IRQ-safe spinlocks, seqlocks, and tokenized `WaitQueue` wakeups.
- **Memory Management (`r20-mm` & 4-Arch Paging)**:
  - Per-CPU order-0 Buddy magazines + **2 MiB Transparent Huge Pages (THP)** with automatic 2 MiB → 4 KiB split on partial `mprotect`/`munmap`/COW and automatic reclamation of empty 4 KiB L1/L3/L0 page tables in `map_2m` across all 4 architectures.
  - Per-CPU Slab caches, batched SMP TLB shootdowns with stale-CPU pruning, and reference-counted `FrameRef`s with verified zero-leak invariants.
- **SMP Scheduler & Userspace Runtime (`r20-sched`, `r20-kernel`)**:
  - EEVDF fair scheduling + `SCHED_FIFO`/`SCHED_RR` real-time queues + non-blocking cross-CPU work stealing.
  - Lock-free per-CPU `CURRENT_EXEC_PTR` syscall fast path, bounded 64 KiB `KSTACK_CACHE` recycling, race-free SMP stack handoff (`on_cpu` + bounce stack), and IRQ-enabled deferred `AddressSpace` teardown.
- **Linux ABI, Graphics, Desktop & Networking (`r20-abi`, `r20-vfs`, `r20-drivers`, `r20-net`)**:
  - Embedded per-arch ELF64 vDSO (`clock_gettime` via `vvar` seqlock + `__vdso_rt_sigreturn`), real `PT_INTERP` dynamic ELF loading (`glibc 2.41` & `musl`), canonical `/proc/self/exe`, and clean 4-arch GPR reset on `execve`.
  - Full `epoll`, `eventfd`, `timerfd`, `signalfd4`, `inotify`, `flock`, `PR_SET_PDEATHSIG`, per-thread `PR_SET_NAME`, POSIX process timers (`timer_create`/`timer_settime`/`timer_gettime`/`timer_getoverrun`/`timer_delete`), `getitimer`/`setitimer`, `alarm`, `rt_sigsuspend` (`TIF_RESTORE_SIGMASK`), `memfd`, zero-copy `splice`/`sendfile`/`tee`, and `io_uring`.
  - Upstream Wayland/wlroots/libdrm/libudev1/libinput/seatd stack: VirtIO PCI & MMIO (Multi-Queue block `num-queues=4` & net `mq=on`), VirtIO-GPU persistent scanout + `cursorq` hardware cursor + GTK OpenGL display, DRM/KMS (`/dev/dri/card0` `226:0` & `renderD128` `226:128` with atomic modesetting, planes, EDID, page-flip vblank FIFO, dumb buffers, PRIME/dma-buf), `evdev`, `/dev/ptmx` & `/dev/pts/*` PTYs, VT console, `O_PATH | O_NOFOLLOW` + `/proc/<pid>/fd/N` `fd_reopen` preserving canonical sysfs mounts, and `AF_NETLINK` (`NETLINK_ROUTE` + `NETLINK_KOBJECT_UEVENT`).
  - Zero-`unsafe` IPv4/IPv6 network stack (TCP-CUBIC, UDP, ICMP, ARP/NDP, SLIRP, `AF_UNIX` + `SCM_RIGHTS`/`SCM_CREDENTIALS`/`SO_PEERCRED`) and persistent read/write ext4 + FAT32 (`e2fsck -fn` and `fsck.fat -n` clean).

## Debian 13 Desktop & Software Ecosystem (`r20-pkg`)

The `x86_64` desktop image (`build/desktop-x86_64.img`, 6 GiB sparse ext4, ~872 MiB base payload, >5.2 GiB free) ships a minimal zero-systemd **Debian 13 (`trixie`, `glibc 2.41`)** environment:

- **Desktop stack**: `seatd` + `labwc 0.8.3` + `XWayland 24.1.6` + `Mesa 25.0.7` (`llvmpipe`/`swrast`) + `swaybg` + `yambar` + `fuzzel` + `foot` + `firefox-esr 153` + `galculator` + `xclock`/`xeyes`/`xdpyinfo`.
- **Persistent storage by default**: `make run-desktop` boots with **8 GiB RAM** and attaches `build/desktop-x86_64.img` **read-write** so installed `.deb` packages, AppImages, and user files persist across reboots (pass `--snapshot` to `tools/run_qemu.py` for an ephemeral session).
- **Host-inherited SLIRP networking**: Guest IP `10.0.2.15/24`, gateway `10.0.2.2`, DNS `10.0.2.3`; supports `--inherit-proxy` and repeatable `--hostfwd` rules.
- **Unified package helper (`r20-pkg`)** inside the desktop terminal:
  ```bash
  r20-pkg update                              # Refresh Debian trixie apt index
  r20-pkg search <keyword>                    # Search Debian repositories
  r20-pkg install vim python3 nodejs          # Install Debian apt packages
  r20-pkg install ./package.deb               # Install a local .deb (resolves deps via apt)
  r20-pkg install https://example.com/app.deb # Download and install a remote .deb
  r20-pkg install ./Tool.AppImage             # Rootless AppImage extract -> /opt/appimages + /usr/local/bin
  r20-pkg build-tools                         # Opt-in gcc/g++/make/cmake/ninja/git toolchain
  r20-pkg media                               # Opt-in mpv + ffmpeg + yt-dlp
  ```
- **Default `labwc` keybindings**: `Alt+Enter` / `Super+Enter` (Terminal `foot`), `Alt+B` / `Super+B` (Firefox ESR), `Alt+D` / `Super+D` (Launcher `fuzzel`), `Alt+F4` / `Super+Q` (Close window), `Super+Esc` (Exit desktop), right-click root menu.

## Building, Running & Testing

Requires Rust toolchain `1.96.0` (pinned in `rust-toolchain.toml` with bare-metal `rust-std` targets and sysroot `rust-lld`/`rust-objcopy`), Python 3, QEMU (`qemu-system-{x86_64,aarch64,riscv64,loongarch64}`), plus `podman`/`docker`, `fakeroot`, and `e2fsprogs` (`mkfs.ext4`/`e2fsck`) when building the Debian desktop image.

```bash
# 1. Run all 12 crates' host unit tests (0 external crates)
make test-host

# 2. Build release kernel images for all 4 architectures -> build/r20-<arch>.elf (+ r20-aarch64.bin)
make build-all
# Or build a single architecture:
make build-x86_64          # or build-aarch64, build-riscv64, build-loongarch64

# 3. Build initramfs (BusyBox + r20-probe + PT_INTERP dynamic ELF pair + r20-wl-compositor/client) & test disks
make images

# 4. Build & launch 1080p Debian 13 Wayland + XWayland desktop (8 GiB RAM, persistent RW ext4, KVM auto)
make desktop-image
make run-desktop ARCH=x86_64
# Optional ephemeral desktop session (discards disk writes on exit):
python3 tools/run_qemu.py --arch x86_64 --mode desktop --snapshot

# 5. Launch interactive text shell or built-in pure-Rust Wayland GUI (all 4 architectures)
make run ARCH=x86_64       # or aarch64, riscv64, loongarch64
make run-gui ARCH=x86_64   # optional: GUI_DISPLAY=gtk|sdl|vnc|auto

# 6. Full automated verification gates
make smoke-all             # 4-arch SMP QEMU smoke (Wayland + ext4/FAT32 persist + e2fsck/fsck.fat CLEAN)
make verify-desktop        # End-to-end 1080p Debian 13 desktop + QMP input + apt/.deb + Firefox ESR + e2fsck CLEAN
make bench                 # 4-arch 14-metric microbenchmark suite -> build/bench_report.{md,json}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
