//! Global kernel service registry (`KernelServices`).
//!
//! All subsystem crates (`r20-mm`, `r20-sched`, `r20-vfs`, `r20-drivers`, `r20-net`, `r20-abi`)
//! depend ONLY on `r20-core` and communicate through these registered trait vtables and device
//! lists, allowing full parallel compilation and unit testing.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use crate::addr::{PhysAddr, VirtAddr};
use crate::dev_iface::{BlockDevice, CharDevice, GpuDevice, InputDevice, NetDevice};
use crate::errno::{Errno, SysResult};
use crate::hal::{ArchHalOps, BootInfo, PageFaultInfo, TrapFrame, TrapRegs};
use crate::mm_iface::{AddressSpaceOps, FrameAllocatorOps};
use crate::net_iface::NetOps;
use crate::sched_iface::{Pid, SchedOps, TaskId};
use crate::sync::{IrqSpinLock, LockRank, SeqLock, WaitQueue};
use crate::time::{VdsoData, VdsoPage};
use crate::vfs_iface::{FileOps, OpenFlags, VfsOps};

const SLOT_EMPTY: u8 = 0;
const SLOT_INITING: u8 = 1;
const SLOT_READY: u8 = 2;

/// Lock-free once-initialized global slot suitable for hot IRQ/syscall service lookups.
struct OnceSlot<T: Copy> {
    state: AtomicU8,
    val: UnsafeCell<MaybeUninit<T>>,
}

unsafe impl<T: Copy + Send + Sync> Sync for OnceSlot<T> {}

impl<T: Copy> OnceSlot<T> {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(SLOT_EMPTY),
            val: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    fn set(&self, v: T) -> bool {
        if self
            .state
            .compare_exchange(SLOT_EMPTY, SLOT_INITING, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        unsafe {
            (*self.val.get()).write(v);
        }
        self.state.store(SLOT_READY, Ordering::Release);
        true
    }

    #[inline]
    fn get(&self) -> Option<T> {
        if self.state.load(Ordering::Acquire) == SLOT_READY {
            Some(unsafe { (*self.val.get()).assume_init() })
        } else {
            None
        }
    }
}

/// Callback type for dispatching syscalls from arch trap handlers into `r20-abi`.
pub type SyscallHandlerFn = fn(&mut dyn TrapFrame);

/// Callback type for dispatching page faults from arch trap handlers into `r20-mm`.
pub type PageFaultHandlerFn = fn(PageFaultInfo) -> SysResult<()>;

/// Callback type for creating a new user address space (registered by `r20-mm`).
pub type AddressSpaceFactoryFn = fn() -> SysResult<Arc<dyn AddressSpaceOps>>;

/// Callback invoked by `r20-sched` during `clone`/`fork` BEFORE enqueueing the child task,
/// allowing `r20-kernel` to allocate the child's kernel stack & clone full arch trap registers.
pub type CloneTaskHookFn = fn(parent_id: TaskId, child_id: TaskId, child_regs: &TrapRegs);

/// Callback invoked right before returning to userspace from traps/IRQs/syscalls to deliver
/// pending signals and honor kernel preemption (`need_resched`).
pub type UserReturnHookFn = fn(&mut dyn TrapFrame);

/// Callback invoked by `r20-abi` on `rt_sigreturn` to restore full arch signal frames.
pub type SigreturnHookFn = fn(&mut dyn TrapFrame) -> SysResult<()>;

/// Per-process FD table bridge hooks so drivers (`PRIME_HANDLE_TO_FD`) share `r20-abi`'s FD table.
pub type FdGetHookFn = fn(fd: i32) -> Option<Arc<dyn FileOps>>;
pub type FdInsertHookFn = fn(file: Arc<dyn FileOps>, cloexec: bool) -> SysResult<i32>;
pub type FdCloseHookFn = fn(fd: i32) -> SysResult<()>;

/// Global hotplug uevent broadcast callback (registered by `r20-net`'s `AF_NETLINK` kobject uevent).
pub type UeventEmitFn =
    fn(action: &str, subsystem: &str, devpath: &str, devname: &str, major: u32, minor: u32);

/// Global filesystem notification callback (registered by `r20-abi`'s `inotify` watcher registry).
pub type FsNotifyFn = fn(parent_path: &str, name: &str, mask: u32);

/// PTY registry hooks (registered by `r20-drivers` so `r20-vfs` `devfs` opens real POSIX PTYs).
pub type OpenPtmxHookFn = fn(OpenFlags) -> SysResult<Arc<dyn FileOps>>;
pub type OpenPtsHookFn = fn(u32, OpenFlags) -> SysResult<Arc<dyn FileOps>>;
pub type ListPtsHookFn = fn() -> Vec<u32>;
/// Controlling-terminal (`/dev/tty`) resolver hook (registered by `r20-drivers`).
pub type OpenCttyHookFn = fn(OpenFlags) -> SysResult<Option<Arc<dyn FileOps>>>;

/// Live per-process metadata snapshot exported by `r20-abi` for `procfs` (`/proc/<pid>/*`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ProcInfo {
    pub pid: Pid,
    pub ppid: Pid,
    pub pgid: Pid,
    pub comm: String,
    pub exe: String,
    pub cwd: String,
    pub cmdline: Vec<u8>,
    pub maps: String,
    pub fds: Vec<(i32, String)>,
}

/// Live `procfs` process inspector callbacks (registered by `r20-abi`).
pub type ProcInspectHookFn = fn(Pid) -> Option<ProcInfo>;
pub type ProcListPidsHookFn = fn() -> Vec<Pid>;
pub type ProcGetFdFileHookFn = fn(Pid, i32) -> Option<Arc<dyn FileOps>>;

/// Periodic driver polling callback (registered by `r20-drivers::poll_all_devices`).
pub type DriverPollHookFn = fn();

/// Process exit cleanup callback (registered by `r20-abi` so fatal traps close FDs/pipes/locks).
pub type ProcessExitHookFn = fn(Pid);

static HAL_SLOT: OnceSlot<&'static dyn ArchHalOps> = OnceSlot::new();
static FRAME_ALLOC_SLOT: OnceSlot<&'static dyn FrameAllocatorOps> = OnceSlot::new();
static SCHED_SLOT: OnceSlot<&'static dyn SchedOps> = OnceSlot::new();
static VFS_SLOT: OnceSlot<&'static dyn VfsOps> = OnceSlot::new();
static NET_SLOT: OnceSlot<&'static dyn NetOps> = OnceSlot::new();

static SYSCALL_HANDLER: AtomicUsize = AtomicUsize::new(0);
static PAGE_FAULT_HANDLER: AtomicUsize = AtomicUsize::new(0);
static ASPACE_FACTORY: AtomicUsize = AtomicUsize::new(0);
static CLONE_TASK_HOOK: AtomicUsize = AtomicUsize::new(0);
static USER_RETURN_HOOK: AtomicUsize = AtomicUsize::new(0);
static SIGRETURN_HOOK: AtomicUsize = AtomicUsize::new(0);
static FD_GET_HOOK: AtomicUsize = AtomicUsize::new(0);
static FD_INSERT_HOOK: AtomicUsize = AtomicUsize::new(0);
static FD_CLOSE_HOOK: AtomicUsize = AtomicUsize::new(0);
static UEVENT_EMIT_HOOK: AtomicUsize = AtomicUsize::new(0);
static FS_NOTIFY_HOOK: AtomicUsize = AtomicUsize::new(0);
static OPEN_PTMX_HOOK: AtomicUsize = AtomicUsize::new(0);
static OPEN_PTS_HOOK: AtomicUsize = AtomicUsize::new(0);
static LIST_PTS_HOOK: AtomicUsize = AtomicUsize::new(0);
static OPEN_CTTY_HOOK: AtomicUsize = AtomicUsize::new(0);
/// Global event-driven wait queue woken whenever pollable I/O objects (sockets, pipes, PTYs,
/// evdev, DRM flip events, eventfd, signalfd, inotify) transition to a ready state.
static IO_EVENT_WAITQ: WaitQueue = WaitQueue::new();
/// Dedicated wait queue for `signalfd` readiness wakeups (rare signal events, decoupled from
/// high-frequency IPC/socket traffic).
static SIGNAL_EVENT_WAITQ: WaitQueue = WaitQueue::new();
static PROC_INSPECT_HOOK: AtomicUsize = AtomicUsize::new(0);
static PROC_LIST_PIDS_HOOK: AtomicUsize = AtomicUsize::new(0);
static PROC_GET_FD_HOOK: AtomicUsize = AtomicUsize::new(0);
static DRIVER_POLL_HOOK: AtomicUsize = AtomicUsize::new(0);
static PROCESS_EXIT_HOOK: AtomicUsize = AtomicUsize::new(0);
const POLL_MASK_DRIVER: u8 = 1 << 0;
const POLL_MASK_NET: u8 = 1 << 1;
static DEFERRED_POLL_MASK: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);
static DEFERRED_POLL_ACTIVE: AtomicBool = AtomicBool::new(false);
static REAL_EPOCH_SEC: AtomicU64 = AtomicU64::new(0);
static VDSO_PAGE_PA_OVERRIDE: AtomicU64 = AtomicU64::new(0);

static BOOT_INFO: IrqSpinLock<Option<BootInfo>> = IrqSpinLock::with_rank(None, LockRank::Driver);
static VDSO_DATA: SeqLock<VdsoData> = SeqLock::new(VdsoData::new(1_000_000_000));

struct VdsoPageCell(UnsafeCell<VdsoPage>);
unsafe impl Sync for VdsoPageCell {}

/// Dedicated 4 KiB-aligned page holding ONLY `VdsoData` + zero padding for safe read-only
/// userspace mapping. Synchronized via `VDSO_PAGE_LOCK` and atomic `VdsoData.seq` seqlock.
static VDSO_PAGE: VdsoPageCell = VdsoPageCell(UnsafeCell::new(VdsoPage::new(1_000_000_000)));
static VDSO_PAGE_LOCK: IrqSpinLock<()> = IrqSpinLock::with_rank((), LockRank::Irq);

static BLOCK_DEVICES: IrqSpinLock<Vec<Arc<dyn BlockDevice>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Driver);
static NET_DEVICES: IrqSpinLock<Vec<Arc<dyn NetDevice>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Driver);
static GPU_DEVICES: IrqSpinLock<Vec<Arc<dyn GpuDevice>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Driver);
static INPUT_DEVICES: IrqSpinLock<Vec<Arc<dyn InputDevice>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Driver);
static CHAR_DEVICES: IrqSpinLock<Vec<Arc<dyn CharDevice>>> =
    IrqSpinLock::with_rank(Vec::new(), LockRank::Driver);
static DRM_RENDER_DEV: IrqSpinLock<Option<Arc<dyn CharDevice>>> =
    IrqSpinLock::with_rank(None, LockRank::Driver);

fn hal_irq_save_trampoline() -> usize {
    match HAL_SLOT.get() {
        Some(h) => h.irq_save_disable(),
        None => 0,
    }
}

fn hal_irq_restore_trampoline(flags: usize) {
    if let Some(h) = HAL_SLOT.get() {
        h.irq_restore(flags);
    }
}

fn hal_cpu_id_trampoline() -> usize {
    match HAL_SLOT.get() {
        Some(h) => h.cpu_id(),
        None => 0,
    }
}

/// Namespace facade exposing all global kernel service registrations and lookups.
pub struct KernelServices;

impl KernelServices {
    /// Register the architecture HAL implementation and wire `sync` IRQ/CPU hooks.
    pub fn register_hal(hal: &'static dyn ArchHalOps) -> bool {
        let ok = HAL_SLOT.set(hal);
        if ok {
            crate::sync::register_irq_hooks(hal_irq_save_trampoline, hal_irq_restore_trampoline);
            crate::sync::register_cpu_id_hook(hal_cpu_id_trampoline);
            let freq = hal.ticks_per_sec();
            if freq > 0 {
                let epoch = REAL_EPOCH_SEC.load(Ordering::Acquire);
                Self::update_vdso(|d| {
                    *d = VdsoData::new(freq);
                    if epoch > 0 {
                        d.real_sec = epoch as i64;
                    }
                });
            }
        }
        ok
    }

    #[inline]
    pub fn hal() -> Option<&'static dyn ArchHalOps> {
        HAL_SLOT.get()
    }

    pub fn register_frame_alloc(fa: &'static dyn FrameAllocatorOps) -> bool {
        FRAME_ALLOC_SLOT.set(fa)
    }

    #[inline]
    pub fn frame_alloc() -> Option<&'static dyn FrameAllocatorOps> {
        FRAME_ALLOC_SLOT.get()
    }

    pub fn register_sched(sched: &'static dyn SchedOps) -> bool {
        SCHED_SLOT.set(sched)
    }

    #[inline]
    pub fn sched() -> Option<&'static dyn SchedOps> {
        SCHED_SLOT.get()
    }

    pub fn register_vfs(vfs: &'static dyn VfsOps) -> bool {
        VFS_SLOT.set(vfs)
    }

    #[inline]
    pub fn vfs() -> Option<&'static dyn VfsOps> {
        VFS_SLOT.get()
    }

    pub fn register_net(net: &'static dyn NetOps) -> bool {
        NET_SLOT.set(net)
    }

    #[inline]
    pub fn net() -> Option<&'static dyn NetOps> {
        NET_SLOT.get()
    }

    pub fn set_boot_info(info: BootInfo) {
        *BOOT_INFO.lock() = Some(info);
    }

    pub fn boot_info() -> Option<BootInfo> {
        BOOT_INFO.lock().clone()
    }

    #[inline]
    pub fn vdso_data() -> &'static SeqLock<VdsoData> {
        &VDSO_DATA
    }

    /// Return the 4 KiB-aligned virtual address of the dedicated userspace-mappable [`VdsoPage`].
    #[inline]
    pub fn vdso_page_va() -> VirtAddr {
        VirtAddr::from_ptr(VDSO_PAGE.0.get() as *const u8)
    }

    /// Record the exact physical address of [`VDSO_PAGE`] (required on arches like x86_64 where
    /// kernel `.bss` uses a top-2GiB link delta distinct from `hhdm_offset`).
    #[inline]
    pub fn set_vdso_page_pa(pa: PhysAddr) {
        VDSO_PAGE_PA_OVERRIDE.store(pa.as_u64(), Ordering::Release);
    }

    /// Return the physical address of the dedicated 4 KiB [`VdsoPage`].
    #[inline]
    pub fn vdso_page_pa() -> PhysAddr {
        let ov = VDSO_PAGE_PA_OVERRIDE.load(Ordering::Acquire);
        if ov != 0 {
            return PhysAddr::new(ov);
        }
        let hhdm = Self::hal().map(|h| h.hhdm_offset()).unwrap_or(0);
        Self::vdso_page_va().to_phys(hhdm)
    }

    /// Atomically update both the dedicated 4 KiB [`VdsoPage`] (bumping `VdsoData.seq` odd->even
    /// for lock-free userspace vDSO readers) and the kernel `VDSO_DATA` `SeqLock`.
    pub fn update_vdso<F: FnOnce(&mut VdsoData)>(f: F) {
        let _guard = VDSO_PAGE_LOCK.lock();
        // SAFETY: `VDSO_PAGE_LOCK` serializes all writers; `VdsoData.seq` is updated atomically
        // odd before field mutations and even after release fence.
        let page_ptr = VDSO_PAGE.0.get();
        let data_ptr = unsafe { core::ptr::addr_of_mut!((*page_ptr).data) };
        let seq_atomic = unsafe { AtomicU32::from_ptr(core::ptr::addr_of_mut!((*data_ptr).seq)) };

        let old_seq = seq_atomic.load(Ordering::Relaxed);
        let mut copy = unsafe { core::ptr::read(data_ptr) };
        f(&mut copy);
        copy.seq = old_seq.wrapping_add(2);

        seq_atomic.store(old_seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        unsafe {
            core::ptr::write_volatile(core::ptr::addr_of_mut!((*data_ptr).mono_sec), copy.mono_sec);
            core::ptr::write_volatile(core::ptr::addr_of_mut!((*data_ptr).mono_nsec), copy.mono_nsec);
            core::ptr::write_volatile(core::ptr::addr_of_mut!((*data_ptr).real_sec), copy.real_sec);
            core::ptr::write_volatile(core::ptr::addr_of_mut!((*data_ptr).real_nsec), copy.real_nsec);
            core::ptr::write_volatile(core::ptr::addr_of_mut!((*data_ptr).cycle_last), copy.cycle_last);
            core::ptr::write_volatile(core::ptr::addr_of_mut!((*data_ptr).mult), copy.mult);
            core::ptr::write_volatile(core::ptr::addr_of_mut!((*data_ptr).shift), copy.shift);
            core::ptr::write_volatile(core::ptr::addr_of_mut!((*data_ptr).freq_hz), copy.freq_hz);
        }
        seq_atomic.store(copy.seq, Ordering::Release);
        VDSO_DATA.write(copy);
    }

    /// Lock-free read of the dedicated 4 KiB [`VdsoPage`] using the userspace `VdsoData.seq` protocol.
    pub fn read_vdso() -> VdsoData {
        let page_ptr = VDSO_PAGE.0.get();
        let data_ptr = unsafe { core::ptr::addr_of!((*page_ptr).data) };
        let seq_atomic =
            unsafe { AtomicU32::from_ptr(core::ptr::addr_of!((*data_ptr).seq) as *mut u32) };
        loop {
            let s1 = seq_atomic.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let snap = unsafe { core::ptr::read_volatile(data_ptr as *const MaybeUninit<VdsoData>) };
            fence(Ordering::Acquire);
            let s2 = seq_atomic.load(Ordering::Relaxed);
            if s1 == s2 {
                return unsafe { snap.assume_init() };
            }
            core::hint::spin_loop();
        }
    }

    /// Register the address space factory (typically installed by `r20-mm::init`).
    pub fn register_address_space_factory(factory: AddressSpaceFactoryFn) {
        ASPACE_FACTORY.store(factory as usize, Ordering::Release);
    }

    /// Create a fresh user [`AddressSpaceOps`] via the registered factory or `FrameAllocatorOps`.
    pub fn new_address_space() -> SysResult<Arc<dyn AddressSpaceOps>> {
        let f = ASPACE_FACTORY.load(Ordering::Acquire);
        if f != 0 {
            let func: AddressSpaceFactoryFn = unsafe { core::mem::transmute(f) };
            return func();
        }
        if let Some(fa) = Self::frame_alloc() {
            return fa.new_address_space();
        }
        Err(Errno::ENOSYS)
    }

    /// Register hook invoked by `r20-sched` during `clone`/`fork` BEFORE enqueueing the child.
    pub fn register_clone_task_hook(hook: CloneTaskHookFn) {
        CLONE_TASK_HOOK.store(hook as usize, Ordering::Release);
    }

    /// Notify `r20-kernel` that `child_id` was cloned from `parent_id` (before child is runnable).
    #[inline]
    pub fn notify_task_cloned(parent_id: TaskId, child_id: TaskId, child_regs: &TrapRegs) {
        let f = CLONE_TASK_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: CloneTaskHookFn = unsafe { core::mem::transmute(f) };
            func(parent_id, child_id, child_regs);
        }
    }

    /// Register hook called before returning to user mode (signals + preemption).
    pub fn register_user_return_hook(hook: UserReturnHookFn) {
        USER_RETURN_HOOK.store(hook as usize, Ordering::Release);
    }

    /// Run user-return hook (signal delivery + preemption check) before exiting to userspace.
    #[inline]
    pub fn on_user_return(frame: &mut dyn TrapFrame) {
        let f = USER_RETURN_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: UserReturnHookFn = unsafe { core::mem::transmute(f) };
            func(frame);
        }
    }

    /// Register arch-native `rt_sigreturn` handler restoring full register frames.
    pub fn register_sigreturn_hook(hook: SigreturnHookFn) {
        SIGRETURN_HOOK.store(hook as usize, Ordering::Release);
    }

    /// Dispatch `rt_sigreturn` to the registered arch-native hook, if installed.
    #[inline]
    pub fn dispatch_sigreturn(frame: &mut dyn TrapFrame) -> Option<SysResult<()>> {
        let f = SIGRETURN_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: SigreturnHookFn = unsafe { core::mem::transmute(f) };
            Some(func(frame))
        } else {
            None
        }
    }

    /// Register process exit cleanup hook (installed by `r20-abi::init`).
    pub fn register_process_exit_hook(hook: ProcessExitHookFn) {
        PROCESS_EXIT_HOOK.store(hook as usize, Ordering::Release);
    }

    /// Invoke process exit cleanup (closes FDs/pipes/sockets/locks and sends `PDEATHSIG`).
    #[inline]
    pub fn on_process_exit(pid: Pid) {
        let f = PROCESS_EXIT_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: ProcessExitHookFn = unsafe { core::mem::transmute(f) };
            func(pid);
        }
    }

    /// Register process FD table bridge hooks (installed by `r20-abi::init`).
    pub fn register_fd_hooks(
        get_fn: FdGetHookFn,
        insert_fn: FdInsertHookFn,
        close_fn: FdCloseHookFn,
    ) {
        FD_GET_HOOK.store(get_fn as usize, Ordering::Release);
        FD_INSERT_HOOK.store(insert_fn as usize, Ordering::Release);
        FD_CLOSE_HOOK.store(close_fn as usize, Ordering::Release);
    }

    #[inline]
    pub fn fd_get(fd: i32) -> Option<Option<Arc<dyn FileOps>>> {
        let f = FD_GET_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: FdGetHookFn = unsafe { core::mem::transmute(f) };
            Some(func(fd))
        } else {
            None
        }
    }

    #[inline]
    pub fn fd_insert(file: Arc<dyn FileOps>, cloexec: bool) -> Option<SysResult<i32>> {
        let f = FD_INSERT_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: FdInsertHookFn = unsafe { core::mem::transmute(f) };
            Some(func(file, cloexec))
        } else {
            None
        }
    }

    #[inline]
    pub fn fd_close(fd: i32) -> Option<SysResult<()>> {
        let f = FD_CLOSE_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: FdCloseHookFn = unsafe { core::mem::transmute(f) };
            Some(func(fd))
        } else {
            None
        }
    }

    /// Register global `NETLINK_KOBJECT_UEVENT` broadcaster (installed by `r20-net`).
    pub fn register_uevent_emitter(hook: UeventEmitFn) {
        UEVENT_EMIT_HOOK.store(hook as usize, Ordering::Release);
    }

    /// Emit a Linux kobject uevent (`ACTION`, `SUBSYSTEM`, `DEVPATH`, `DEVNAME`, `MAJOR`, `MINOR`).
    #[inline]
    pub fn emit_uevent(
        action: &str,
        subsystem: &str,
        devpath: &str,
        devname: &str,
        major: u32,
        minor: u32,
    ) {
        let f = UEVENT_EMIT_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: UeventEmitFn = unsafe { core::mem::transmute(f) };
            func(action, subsystem, devpath, devname, major, minor);
        }
    }

    /// Register global `inotify` filesystem event dispatcher (installed by `r20-abi`).
    pub fn register_fs_notify(hook: FsNotifyFn) {
        FS_NOTIFY_HOOK.store(hook as usize, Ordering::Release);
    }

    /// Broadcast a filesystem event (`parent_path`, `name`, `IN_*` mask) to active `inotify` watches.
    #[inline]
    pub fn emit_fs_notify(parent_path: &str, name: &str, mask: u32) {
        let f = FS_NOTIFY_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: FsNotifyFn = unsafe { core::mem::transmute(f) };
            func(parent_path, name, mask);
        }
    }

    pub fn register_syscall_handler(handler: SyscallHandlerFn) {
        SYSCALL_HANDLER.store(handler as usize, Ordering::Release);
    }

    #[inline]
    pub fn dispatch_syscall(frame: &mut dyn TrapFrame) {
        let f = SYSCALL_HANDLER.load(Ordering::Acquire);
        if f != 0 {
            // SAFETY: only written by `register_syscall_handler` with a valid `SyscallHandlerFn`.
            let func: SyscallHandlerFn = unsafe { core::mem::transmute(f) };
            func(frame);
        } else {
            frame.set_ret(Errno::ENOSYS.to_isize() as usize);
        }
    }

    pub fn register_page_fault_handler(handler: PageFaultHandlerFn) {
        PAGE_FAULT_HANDLER.store(handler as usize, Ordering::Release);
    }

    #[inline]
    pub fn dispatch_page_fault(info: PageFaultInfo) -> SysResult<()> {
        let f = PAGE_FAULT_HANDLER.load(Ordering::Acquire);
        if f != 0 {
            let func: PageFaultHandlerFn = unsafe { core::mem::transmute(f) };
            func(info)
        } else {
            Err(Errno::EFAULT)
        }
    }

    // --- Device Registries ---

    pub fn register_block_device(dev: Arc<dyn BlockDevice>) {
        BLOCK_DEVICES.lock().push(dev);
    }

    pub fn block_devices() -> Vec<Arc<dyn BlockDevice>> {
        BLOCK_DEVICES.lock().clone()
    }

    pub fn block_device(idx: usize) -> Option<Arc<dyn BlockDevice>> {
        BLOCK_DEVICES.lock().get(idx).cloned()
    }

    pub fn block_device_by_name(name: &str) -> Option<Arc<dyn BlockDevice>> {
        BLOCK_DEVICES
            .lock()
            .iter()
            .find(|d| d.name() == name)
            .cloned()
    }

    pub fn register_net_device(dev: Arc<dyn NetDevice>) {
        NET_DEVICES.lock().push(dev);
    }

    pub fn net_devices() -> Vec<Arc<dyn NetDevice>> {
        NET_DEVICES.lock().clone()
    }

    pub fn net_device(idx: usize) -> Option<Arc<dyn NetDevice>> {
        NET_DEVICES.lock().get(idx).cloned()
    }

    pub fn register_gpu_device(dev: Arc<dyn GpuDevice>) {
        GPU_DEVICES.lock().push(dev);
    }

    pub fn gpu_devices() -> Vec<Arc<dyn GpuDevice>> {
        GPU_DEVICES.lock().clone()
    }

    pub fn gpu_device(idx: usize) -> Option<Arc<dyn GpuDevice>> {
        GPU_DEVICES.lock().get(idx).cloned()
    }

    pub fn register_input_device(dev: Arc<dyn InputDevice>) {
        INPUT_DEVICES.lock().push(dev);
    }

    pub fn input_devices() -> Vec<Arc<dyn InputDevice>> {
        INPUT_DEVICES.lock().clone()
    }

    pub fn input_device(idx: usize) -> Option<Arc<dyn InputDevice>> {
        INPUT_DEVICES.lock().get(idx).cloned()
    }

    pub fn register_char_device(dev: Arc<dyn CharDevice>) {
        CHAR_DEVICES.lock().push(dev);
    }

    pub fn char_devices() -> Vec<Arc<dyn CharDevice>> {
        CHAR_DEVICES.lock().clone()
    }

    pub fn char_device_by_name(name: &str) -> Option<Arc<dyn CharDevice>> {
        CHAR_DEVICES
            .lock()
            .iter()
            .find(|d| d.name() == name)
            .cloned()
    }

    /// Seed the boot wall-clock Unix epoch in seconds (typically from hardware RTC:
    /// x86 CMOS, ARM PL031, RISC-V Goldfish, or LoongArch LS7A) and synchronize `VdsoData.real_sec`.
    pub fn set_real_epoch_sec(epoch_sec: u64) {
        REAL_EPOCH_SEC.store(epoch_sec, Ordering::Release);
        Self::update_vdso(|d| {
            let mono = d.mono_sec.max(0) as u64;
            d.real_sec = epoch_sec.saturating_add(mono) as i64;
        });
    }

    /// Return the seeded boot wall-clock Unix epoch in seconds (`0` if not yet initialized).
    #[inline]
    pub fn real_epoch_sec() -> u64 {
        REAL_EPOCH_SEC.load(Ordering::Acquire)
    }

    /// Register PTY master/slave open & list callbacks (installed by `r20-drivers`).
    pub fn register_pty_hooks(
        open_ptmx: OpenPtmxHookFn,
        open_pts: OpenPtsHookFn,
        list_pts: ListPtsHookFn,
    ) {
        OPEN_PTMX_HOOK.store(open_ptmx as usize, Ordering::Release);
        OPEN_PTS_HOOK.store(open_pts as usize, Ordering::Release);
        LIST_PTS_HOOK.store(list_pts as usize, Ordering::Release);
    }

    /// Open `/dev/ptmx` through the registered driver PTY hook, if installed.
    #[inline]
    pub fn open_ptmx(flags: OpenFlags) -> Option<SysResult<Arc<dyn FileOps>>> {
        let f = OPEN_PTMX_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: OpenPtmxHookFn = unsafe { core::mem::transmute(f) };
            Some(func(flags))
        } else {
            None
        }
    }

    /// Open `/dev/pts/<id>` through the registered driver PTY hook, if installed.
    #[inline]
    pub fn open_pts(id: u32, flags: OpenFlags) -> Option<SysResult<Arc<dyn FileOps>>> {
        let f = OPEN_PTS_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: OpenPtsHookFn = unsafe { core::mem::transmute(f) };
            Some(func(id, flags))
        } else {
            None
        }
    }

    /// List active `/dev/pts/N` slave indices through the registered driver PTY hook, if installed.
    #[inline]
    pub fn list_pts() -> Option<Vec<u32>> {
        let f = LIST_PTS_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: ListPtsHookFn = unsafe { core::mem::transmute(f) };
            Some(func())
        } else {
            None
        }
    }

    /// Register the controlling-terminal (`/dev/tty`) opener hook (installed by `r20-drivers`).
    pub fn register_ctty_hook(open_ctty: OpenCttyHookFn) {
        OPEN_CTTY_HOOK.store(open_ctty as usize, Ordering::Release);
    }

    /// Resolve `/dev/tty` to the current session's controlling terminal, if one is bound.
    #[inline]
    pub fn open_controlling_tty(flags: OpenFlags) -> SysResult<Option<Arc<dyn FileOps>>> {
        let f = OPEN_CTTY_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: OpenCttyHookFn = unsafe { core::mem::transmute(f) };
            func(flags)
        } else {
            Ok(None)
        }
    }

    /// Global I/O readiness wait queue used by `epoll_wait` / `poll` / `select` for microsecond
    /// event-driven wakeups instead of fixed timer polling.
    #[inline]
    pub fn io_event_waitq() -> &'static WaitQueue {
        &IO_EVENT_WAITQ
    }

    /// Wake tasks parked in `epoll_wait` / `poll` / `select` after any pollable object becomes ready.
    /// Zero-allocation and IRQ-safe (fast no-op when no legacy fallback waiters are queued).
    #[inline]
    pub fn notify_io_event() {
        if !IO_EVENT_WAITQ.has_waiters() {
            return;
        }
        let woken = IO_EVENT_WAITQ.wake_all();
        crate::perf::PERF
            .io_wake_calls
            .fetch_add(1, Ordering::Relaxed);
        if woken > 0 {
            crate::perf::PERF
                .io_wake_tasks
                .fetch_add(woken as u64, Ordering::Relaxed);
        }
    }

    /// Dedicated wait queue woken whenever a POSIX signal is posted to any task/process
    /// (subscribed by `SignalfdFile` so `signalfd` watchers wake instantly with zero IPC noise).
    #[inline]
    pub fn signal_event_waitq() -> &'static WaitQueue {
        &SIGNAL_EVENT_WAITQ
    }

    /// Notify `signalfd` watchers that a signal has been queued (IRQ-safe, lock-free when empty).
    #[inline]
    pub fn notify_signal_event() {
        let _ = SIGNAL_EVENT_WAITQ.wake_all();
    }

    /// Register live `procfs` process inspector callbacks (installed by `r20-abi`).
    pub fn register_proc_inspector(
        inspect: ProcInspectHookFn,
        list_pids: ProcListPidsHookFn,
        get_fd_file: ProcGetFdFileHookFn,
    ) {
        PROC_INSPECT_HOOK.store(inspect as usize, Ordering::Release);
        PROC_LIST_PIDS_HOOK.store(list_pids as usize, Ordering::Release);
        PROC_GET_FD_HOOK.store(get_fd_file as usize, Ordering::Release);
    }

    /// Inspect live process metadata for `pid` (`/proc/<pid>/*`), if the inspector is registered.
    #[inline]
    pub fn inspect_proc(pid: Pid) -> Option<ProcInfo> {
        let f = PROC_INSPECT_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: ProcInspectHookFn = unsafe { core::mem::transmute(f) };
            func(pid)
        } else {
            None
        }
    }

    /// List active PIDs for `/proc` readdir, if the inspector is registered.
    #[inline]
    pub fn list_proc_pids() -> Option<Vec<Pid>> {
        let f = PROC_LIST_PIDS_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: ProcListPidsHookFn = unsafe { core::mem::transmute(f) };
            Some(func())
        } else {
            None
        }
    }

    /// Resolve an open file description for `/proc/<pid>/fd/<fd>`, if the inspector is registered.
    #[inline]
    pub fn get_proc_fd_file(pid: Pid, fd: i32) -> Option<Arc<dyn FileOps>> {
        let f = PROC_GET_FD_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: ProcGetFdFileHookFn = unsafe { core::mem::transmute(f) };
            func(pid, fd)
        } else {
            None
        }
    }

    /// Register the periodic driver polling hook (typically `r20_drivers::poll_all_devices`).
    pub fn register_driver_poller(hook: DriverPollHookFn) {
        DRIVER_POLL_HOOK.store(hook as usize, Ordering::Release);
    }

    /// Invoke the registered driver polling hook directly (draining VirtIO-Input & serial RX).
    #[inline]
    pub fn poll_drivers() {
        let f = DRIVER_POLL_HOOK.load(Ordering::Acquire);
        if f != 0 {
            let func: DriverPollHookFn = unsafe { core::mem::transmute(f) };
            func();
        }
    }

    /// Lock-free IRQ-safe signal requesting a deferred `NetOps::poll_network()` sweep outside IRQ context.
    #[inline]
    pub fn request_net_poll() {
        DEFERRED_POLL_MASK.fetch_or(POLL_MASK_NET, Ordering::Release);
    }

    /// Lock-free IRQ-safe signal requesting a deferred `poll_drivers()` sweep outside IRQ context.
    #[inline]
    pub fn request_driver_poll() {
        DEFERRED_POLL_MASK.fetch_or(POLL_MASK_DRIVER, Ordering::Release);
    }

    /// Fast lock-free check whether any deferred network or driver poll is pending (1 relaxed byte load).
    #[inline(always)]
    pub fn has_pending_deferred_polls() -> bool {
        DEFERRED_POLL_MASK.load(Ordering::Relaxed) != 0
    }

    /// Service any pending deferred network/driver polls safely outside IRQ spinlocks.
    /// Non-reentrant: concurrent callers return immediately while another CPU services the batch.
    pub fn service_deferred_polls() {
        if !Self::has_pending_deferred_polls() {
            return;
        }
        if DEFERRED_POLL_ACTIVE
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        struct ResetGuard;
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                DEFERRED_POLL_ACTIVE.store(false, Ordering::Release);
            }
        }
        let _guard = ResetGuard;

        let mask = DEFERRED_POLL_MASK.swap(0, Ordering::AcqRel);
        if (mask & POLL_MASK_DRIVER) != 0 {
            Self::poll_drivers();
        }
        if (mask & POLL_MASK_NET) != 0 {
            if let Some(net) = Self::net() {
                net.poll_network();
            }
        }
    }

    /// Register the primary DRM render node (`/dev/dri/renderD128`, `226:128`).
    pub fn register_render_dev(dev: Arc<dyn CharDevice>) {
        *DRM_RENDER_DEV.lock() = Some(dev);
    }

    /// Return the registered DRM render node char device, if present.
    pub fn drm_render_dev() -> Option<Arc<dyn CharDevice>> {
        DRM_RENDER_DEV.lock().clone()
    }
}

// Convenient free-function re-exports for concise call sites (`r20_core::services::hal()`).

#[inline]
pub fn register_hal(hal: &'static dyn ArchHalOps) -> bool {
    KernelServices::register_hal(hal)
}

#[inline]
pub fn hal() -> Option<&'static dyn ArchHalOps> {
    KernelServices::hal()
}

#[inline]
pub fn register_frame_alloc(fa: &'static dyn FrameAllocatorOps) -> bool {
    KernelServices::register_frame_alloc(fa)
}

#[inline]
pub fn frame_alloc() -> Option<&'static dyn FrameAllocatorOps> {
    KernelServices::frame_alloc()
}

#[inline]
pub fn register_sched(sched: &'static dyn SchedOps) -> bool {
    KernelServices::register_sched(sched)
}

#[inline]
pub fn sched() -> Option<&'static dyn SchedOps> {
    KernelServices::sched()
}

#[inline]
pub fn register_vfs(vfs: &'static dyn VfsOps) -> bool {
    KernelServices::register_vfs(vfs)
}

#[inline]
pub fn vfs() -> Option<&'static dyn VfsOps> {
    KernelServices::vfs()
}

#[inline]
pub fn register_net(net: &'static dyn NetOps) -> bool {
    KernelServices::register_net(net)
}

#[inline]
pub fn net() -> Option<&'static dyn NetOps> {
    KernelServices::net()
}

#[inline]
pub fn set_boot_info(info: BootInfo) {
    KernelServices::set_boot_info(info)
}

#[inline]
pub fn boot_info() -> Option<BootInfo> {
    KernelServices::boot_info()
}

#[inline]
pub fn vdso_data() -> &'static SeqLock<VdsoData> {
    KernelServices::vdso_data()
}

#[inline]
pub fn vdso_page_va() -> VirtAddr {
    KernelServices::vdso_page_va()
}

#[inline]
pub fn update_vdso<F: FnOnce(&mut VdsoData)>(f: F) {
    KernelServices::update_vdso(f)
}

#[inline]
pub fn read_vdso() -> VdsoData {
    KernelServices::read_vdso()
}

#[inline]
pub fn register_address_space_factory(factory: AddressSpaceFactoryFn) {
    KernelServices::register_address_space_factory(factory)
}

#[inline]
pub fn new_address_space() -> SysResult<Arc<dyn AddressSpaceOps>> {
    KernelServices::new_address_space()
}

#[inline]
pub fn register_syscall_handler(handler: SyscallHandlerFn) {
    KernelServices::register_syscall_handler(handler)
}

#[inline]
pub fn dispatch_syscall(frame: &mut dyn TrapFrame) {
    KernelServices::dispatch_syscall(frame)
}

#[inline]
pub fn register_page_fault_handler(handler: PageFaultHandlerFn) {
    KernelServices::register_page_fault_handler(handler)
}

#[inline]
pub fn dispatch_page_fault(info: PageFaultInfo) -> SysResult<()> {
    KernelServices::dispatch_page_fault(info)
}

#[inline]
pub fn register_block_device(dev: Arc<dyn BlockDevice>) {
    KernelServices::register_block_device(dev)
}

#[inline]
pub fn block_devices() -> Vec<Arc<dyn BlockDevice>> {
    KernelServices::block_devices()
}

#[inline]
pub fn register_net_device(dev: Arc<dyn NetDevice>) {
    KernelServices::register_net_device(dev)
}

#[inline]
pub fn net_devices() -> Vec<Arc<dyn NetDevice>> {
    KernelServices::net_devices()
}

#[inline]
pub fn register_gpu_device(dev: Arc<dyn GpuDevice>) {
    KernelServices::register_gpu_device(dev)
}

#[inline]
pub fn gpu_devices() -> Vec<Arc<dyn GpuDevice>> {
    KernelServices::gpu_devices()
}

#[inline]
pub fn register_input_device(dev: Arc<dyn InputDevice>) {
    KernelServices::register_input_device(dev)
}

#[inline]
pub fn input_devices() -> Vec<Arc<dyn InputDevice>> {
    KernelServices::input_devices()
}

#[inline]
pub fn register_char_device(dev: Arc<dyn CharDevice>) {
    KernelServices::register_char_device(dev)
}

#[inline]
pub fn char_devices() -> Vec<Arc<dyn CharDevice>> {
    KernelServices::char_devices()
}

#[inline]
pub fn register_uevent_emitter(hook: UeventEmitFn) {
    KernelServices::register_uevent_emitter(hook)
}

#[inline]
pub fn emit_uevent(
    action: &str,
    subsystem: &str,
    devpath: &str,
    devname: &str,
    major: u32,
    minor: u32,
) {
    KernelServices::emit_uevent(action, subsystem, devpath, devname, major, minor)
}

#[inline]
pub fn register_fs_notify(hook: FsNotifyFn) {
    KernelServices::register_fs_notify(hook)
}

#[inline]
pub fn emit_fs_notify(parent_path: &str, name: &str, mask: u32) {
    KernelServices::emit_fs_notify(parent_path, name, mask)
}

#[inline]
pub fn register_render_dev(dev: Arc<dyn CharDevice>) {
    KernelServices::register_render_dev(dev)
}

#[inline]
pub fn drm_render_dev() -> Option<Arc<dyn CharDevice>> {
    KernelServices::drm_render_dev()
}

#[inline]
pub fn set_real_epoch_sec(epoch_sec: u64) {
    KernelServices::set_real_epoch_sec(epoch_sec)
}

#[inline]
pub fn real_epoch_sec() -> u64 {
    KernelServices::real_epoch_sec()
}

#[inline]
pub fn register_pty_hooks(
    open_ptmx: OpenPtmxHookFn,
    open_pts: OpenPtsHookFn,
    list_pts: ListPtsHookFn,
) {
    KernelServices::register_pty_hooks(open_ptmx, open_pts, list_pts)
}

#[inline]
pub fn open_ptmx(flags: OpenFlags) -> Option<SysResult<Arc<dyn FileOps>>> {
    KernelServices::open_ptmx(flags)
}

#[inline]
pub fn open_pts(id: u32, flags: OpenFlags) -> Option<SysResult<Arc<dyn FileOps>>> {
    KernelServices::open_pts(id, flags)
}

#[inline]
pub fn list_pts() -> Option<Vec<u32>> {
    KernelServices::list_pts()
}

#[inline]
pub fn register_ctty_hook(open_ctty: OpenCttyHookFn) {
    KernelServices::register_ctty_hook(open_ctty)
}

#[inline]
pub fn open_controlling_tty(flags: OpenFlags) -> SysResult<Option<Arc<dyn FileOps>>> {
    KernelServices::open_controlling_tty(flags)
}

#[inline]
pub fn io_event_waitq() -> &'static WaitQueue {
    KernelServices::io_event_waitq()
}

#[inline]
pub fn notify_io_event() {
    KernelServices::notify_io_event()
}

#[inline]
pub fn register_proc_inspector(
    inspect: ProcInspectHookFn,
    list_pids: ProcListPidsHookFn,
    get_fd_file: ProcGetFdFileHookFn,
) {
    KernelServices::register_proc_inspector(inspect, list_pids, get_fd_file)
}

#[inline]
pub fn inspect_proc(pid: Pid) -> Option<ProcInfo> {
    KernelServices::inspect_proc(pid)
}

#[inline]
pub fn list_proc_pids() -> Option<Vec<Pid>> {
    KernelServices::list_proc_pids()
}

#[inline]
pub fn get_proc_fd_file(pid: Pid, fd: i32) -> Option<Arc<dyn FileOps>> {
    KernelServices::get_proc_fd_file(pid, fd)
}

#[inline]
pub fn register_driver_poller(hook: DriverPollHookFn) {
    KernelServices::register_driver_poller(hook)
}

#[inline]
pub fn poll_drivers() {
    KernelServices::poll_drivers()
}

#[inline]
pub fn request_net_poll() {
    KernelServices::request_net_poll()
}

#[inline]
pub fn request_driver_poll() {
    KernelServices::request_driver_poll()
}

#[inline]
pub fn service_deferred_polls() {
    KernelServices::service_deferred_polls()
}
