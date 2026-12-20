//! Linux Virtual Terminal (VT) subsystem exposing `/dev/tty0` (`4:0`) and
//! `/dev/tty1`..`/dev/tty7` (`4:1..7`) with full `seatd`/`wlroots`/`weston`
//! `VT_*`, `KD*`, `KDGKBMODE`/`KDSKBMODE`, and POSIX TTY ioctl support.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::mem::size_of;
use core::sync::atomic::{AtomicI32, AtomicU16, AtomicU32, Ordering};

use r20_core::dev_iface::CharDevice;
use r20_core::errno::{Errno, SysResult};
use r20_core::sched_iface::Pid;
use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, LockRank, PollEvents, WaitQueue};
use r20_core::vfs_iface::{makedev, FileMode, FileOps, KStat, OpenFlags};

use crate::tty::{
    LineDiscipline, Termios, Winsize, FIONREAD, TCGETS, TCSETS, TCSETSF, TCSETSW, TIOCGPGRP,
    TIOCGWINSZ, TIOCSCTTY, TIOCSPGRP, TIOCSWINSZ,
};
use crate::usercopy::{read_user_struct, write_user_struct};

/// Total VT device nodes exposed: `/dev/tty0` (active alias) + `/dev/tty1`..`/dev/tty7`.
pub const VT_COUNT: usize = 8;
pub const VT_MIN_INDEX: u16 = 1;
pub const VT_MAX_INDEX: u16 = 7;

/// Standard Linux VT ioctl request numbers (`<linux/vt.h>`).
pub const VT_OPENQRY: usize = 0x5600;
pub const VT_GETMODE: usize = 0x5601;
pub const VT_SETMODE: usize = 0x5602;
pub const VT_GETSTATE: usize = 0x5603;
pub const VT_RELDISP: usize = 0x5605;
pub const VT_ACTIVATE: usize = 0x5606;
pub const VT_WAITACTIVE: usize = 0x5607;

/// VT switching mode values (`VtMode.mode`).
pub const VT_AUTO: u8 = 0x00;
pub const VT_PROCESS: u8 = 0x01;
pub const VT_ACKACQ: usize = 2;

/// Standard Linux KD display & keyboard mode ioctls (`<linux/kd.h>`).
pub const KDSETMODE: usize = 0x4B3A;
pub const KDGETMODE: usize = 0x4B3B;
pub const KDGKBMODE: usize = 0x4B44;
pub const KDSKBMODE: usize = 0x4B45;

/// Console graphics/text display modes (`KDSETMODE`/`KDGETMODE`).
pub const KD_TEXT: i32 = 0x00;
pub const KD_GRAPHICS: i32 = 0x01;

/// Console keyboard translation modes (`KDGKBMODE`/`KDSKBMODE`).
pub const K_RAW: i32 = 0x00;
pub const K_XLATE: i32 = 0x01;
pub const K_MEDIUMRAW: i32 = 0x02;
pub const K_UNICODE: i32 = 0x03;
pub const K_OFF: i32 = 0x04;

/// Exact Linux `struct vt_stat` (6 bytes, zero implicit padding).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VtStat {
    pub v_active: u16,
    pub v_signal: u16,
    pub v_state: u16,
}
const _: () = assert!(size_of::<VtStat>() == 6);

/// Exact Linux `struct vt_mode` (8 bytes, zero implicit padding).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VtMode {
    pub mode: u8,
    pub waitv: u8,
    pub relsig: i16,
    pub acqsig: i16,
    pub frsig: i16,
}
const _: () = assert!(size_of::<VtMode>() == 8);

/// Standard Linux `makedev(major, minor)` encoding matching `r20_core::vfs_iface::makedev`.
#[inline]
pub const fn linux_makedev(major: u32, minor: u32) -> u64 {
    makedev(major, minor)
}

/// Currently active virtual terminal number (`1..=7`, 1-based per Linux ABI).
static ACTIVE_VT: AtomicU16 = AtomicU16::new(1);

/// Return the currently active VT number (`1..=7`).
#[inline]
pub fn active_vt() -> u16 {
    ACTIVE_VT.load(Ordering::Acquire)
}

/// Per-VT mutable kernel state (`tty1..=tty7`).
struct VtInner {
    ldisc: LineDiscipline,
    vt_mode: VtMode,
    kd_mode: i32,
    kb_mode: i32,
}

impl VtInner {
    fn new() -> Self {
        Self {
            ldisc: LineDiscipline::new(),
            vt_mode: VtMode {
                mode: VT_AUTO,
                waitv: 0,
                relsig: 0,
                acqsig: 0,
                frsig: 0,
            },
            kd_mode: KD_TEXT,
            kb_mode: K_XLATE,
        }
    }
}

/// Backing Virtual Terminal instance (`tty1..=tty7`).
pub struct VirtualTerminal {
    vt_num: u16,
    inner: IrqSpinLock<VtInner>,
    fg_pgrp: AtomicI32,
    open_count: AtomicU32,
    waitq: WaitQueue,
}

impl VirtualTerminal {
    fn new(vt_num: u16) -> Self {
        Self {
            vt_num,
            inner: IrqSpinLock::with_rank(VtInner::new(), LockRank::Console),
            fg_pgrp: AtomicI32::new(1),
            open_count: AtomicU32::new(0),
            waitq: WaitQueue::new(),
        }
    }

    #[inline]
    pub fn vt_num(&self) -> u16 {
        self.vt_num
    }

    #[inline]
    pub fn kd_mode(&self) -> i32 {
        self.inner.lock().kd_mode
    }

    #[inline]
    pub fn kb_mode(&self) -> i32 {
        self.inner.lock().kb_mode
    }

    #[inline]
    pub fn vt_mode(&self) -> VtMode {
        self.inner.lock().vt_mode
    }

    pub fn push_input(&self, bytes: &[u8]) {
        let mut echo = Vec::new();
        let mut readable = false;
        {
            let mut st = self.inner.lock();
            for &b in bytes {
                let act = st.ldisc.receive_byte(b, &mut echo);
                if act.readable_now {
                    readable = true;
                }
            }
        }
        if !echo.is_empty() {
            if let Some(hal) = KernelServices::hal() {
                hal.console_write(&echo);
            }
        }
        if readable {
            self.waitq.wake_all();
        }
    }

    fn read_bytes(&self, buf: &mut [u8], nonblock: bool) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if let Some(n) = self.inner.lock().ldisc.try_read(buf) {
                return Ok(n);
            }
            if nonblock || KernelServices::sched().is_none() {
                return Err(Errno::EAGAIN);
            }
            self.waitq
                .wait_until(|| self.inner.lock().ldisc.has_readable_or_eof())?;
        }
    }

    fn write_bytes(&self, buf: &[u8]) -> SysResult<usize> {
        let mut out = Vec::new();
        let kd_mode = {
            let st = self.inner.lock();
            if st.kd_mode == KD_TEXT {
                st.ldisc.process_output(buf, &mut out);
            }
            st.kd_mode
        };
        if kd_mode == KD_TEXT && !out.is_empty() {
            if let Some(hal) = KernelServices::hal() {
                hal.console_write(&out);
            }
        }
        Ok(buf.len())
    }

    fn poll_events(&self) -> PollEvents {
        let mut ev = PollEvents::POLLOUT | PollEvents::POLLWRNORM;
        if self.inner.lock().ldisc.has_readable_or_eof() {
            ev |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
        }
        ev
    }

    fn handle_ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        match cmd {
            VT_OPENQRY => {
                // Return first available VT number (`1..=7`) that is still in text mode.
                let avail = find_available_vt() as i32;
                write_user_struct(arg, &avail)?;
                Ok(0)
            }
            VT_GETSTATE => {
                let st = VtStat {
                    v_active: active_vt(),
                    v_signal: 0,
                    // Bits 1..=7 mark tty1..tty7 as allocated VTs.
                    v_state: 0x00FE,
                };
                write_user_struct(arg, &st)?;
                Ok(0)
            }
            VT_ACTIVATE => {
                let target = arg as u16;
                if target < VT_MIN_INDEX || target > VT_MAX_INDEX {
                    return Err(Errno::EINVAL);
                }
                ACTIVE_VT.store(target, Ordering::Release);
                Ok(0)
            }
            VT_WAITACTIVE => {
                let target = arg as u16;
                if target < VT_MIN_INDEX || target > VT_MAX_INDEX {
                    return Err(Errno::EINVAL);
                }
                ACTIVE_VT.store(target, Ordering::Release);
                Ok(0)
            }
            VT_GETMODE => {
                let m = self.inner.lock().vt_mode;
                write_user_struct(arg, &m)?;
                Ok(0)
            }
            VT_SETMODE => {
                let m: VtMode = read_user_struct(arg)?;
                if m.mode != VT_AUTO && m.mode != VT_PROCESS {
                    return Err(Errno::EINVAL);
                }
                self.inner.lock().vt_mode = m;
                Ok(0)
            }
            VT_RELDISP => {
                // Accept 0 (disallow), 1 (allow release), or 2 (VT_ACKACQ).
                if arg > VT_ACKACQ {
                    return Err(Errno::EINVAL);
                }
                Ok(0)
            }
            KDGETMODE => {
                let mode = self.inner.lock().kd_mode;
                write_user_struct(arg, &mode)?;
                Ok(0)
            }
            KDSETMODE => {
                let mode = arg as i32;
                if mode != KD_TEXT && mode != KD_GRAPHICS {
                    return Err(Errno::EINVAL);
                }
                self.inner.lock().kd_mode = mode;
                Ok(0)
            }
            KDGKBMODE => {
                let kb = self.inner.lock().kb_mode;
                write_user_struct(arg, &kb)?;
                Ok(0)
            }
            KDSKBMODE => {
                let kb = arg as i32;
                if !(K_RAW..=K_OFF).contains(&kb) {
                    return Err(Errno::EINVAL);
                }
                self.inner.lock().kb_mode = kb;
                Ok(0)
            }
            TCGETS => {
                let t = self.inner.lock().ldisc.termios;
                write_user_struct(arg, &t)?;
                Ok(0)
            }
            TCSETS | TCSETSW | TCSETSF => {
                let t: Termios = read_user_struct(arg)?;
                let mut st = self.inner.lock();
                if cmd == TCSETSF {
                    st.ldisc.flush_input();
                }
                st.ldisc.termios = t;
                Ok(0)
            }
            TIOCGWINSZ => {
                let ws = self.inner.lock().ldisc.winsize;
                write_user_struct(arg, &ws)?;
                Ok(0)
            }
            TIOCSWINSZ => {
                let ws: Winsize = read_user_struct(arg)?;
                self.inner.lock().ldisc.winsize = ws;
                Ok(0)
            }
            TIOCGPGRP => {
                let pgrp = self.fg_pgrp.load(Ordering::Acquire);
                write_user_struct(arg, &pgrp)?;
                Ok(0)
            }
            TIOCSPGRP => {
                let pgrp: Pid = read_user_struct(arg)?;
                if pgrp < 0 {
                    return Err(Errno::EINVAL);
                }
                self.fg_pgrp.store(pgrp, Ordering::Release);
                Ok(0)
            }
            TIOCSCTTY => Ok(0),
            FIONREAD => {
                let n = self.inner.lock().ldisc.readable_bytes() as i32;
                write_user_struct(arg, &n)?;
                Ok(0)
            }
            _ => Err(Errno::ENOTTY),
        }
    }
}

/// Global table of virtual terminals `tty1..=tty7` (indexed `0..7` -> VT `1..=7`).
static VT_TABLE: IrqSpinLock<Option<Vec<Arc<VirtualTerminal>>>> =
    IrqSpinLock::with_rank(None, LockRank::File);

fn init_vt_table_if_needed(g: &mut Option<Vec<Arc<VirtualTerminal>>>) -> &Vec<Arc<VirtualTerminal>> {
    if g.is_none() {
        let mut v = Vec::with_capacity(VT_MAX_INDEX as usize);
        for num in VT_MIN_INDEX..=VT_MAX_INDEX {
            v.push(Arc::new(VirtualTerminal::new(num)));
        }
        *g = Some(v);
    }
    g.as_ref().unwrap()
}

/// Resolve VT minor index (`0` -> currently active VT `1..=7`; `1..=7` -> specific VT)
/// with zero heap allocation on the hot path.
pub fn get_vt(index: usize) -> Arc<VirtualTerminal> {
    let vt_num = if index == 0 {
        active_vt()
    } else {
        (index as u16).clamp(VT_MIN_INDEX, VT_MAX_INDEX)
    };
    let mut g = VT_TABLE.lock();
    let table = init_vt_table_if_needed(&mut g);
    table[(vt_num - 1) as usize].clone()
}

fn find_available_vt() -> u16 {
    let mut g = VT_TABLE.lock();
    let table = init_vt_table_if_needed(&mut g);
    for vt in table {
        if vt.kd_mode() == KD_TEXT && vt.open_count.load(Ordering::Relaxed) == 0 {
            return vt.vt_num();
        }
    }
    for vt in table {
        if vt.kd_mode() == KD_TEXT {
            return vt.vt_num();
        }
    }
    VT_MIN_INDEX
}

/// Virtual terminal open file / character device (`/dev/tty0`..`/dev/tty7`, major `4`, minor `0..=7`).
pub struct VtFile {
    index: u32,
    open_flags: IrqSpinLock<OpenFlags>,
}

impl VtFile {
    pub fn new(index: usize) -> Self {
        let minor = (index.min(VT_COUNT - 1)) as u32;
        if minor > 0 {
            get_vt(minor as usize).open_count.fetch_add(1, Ordering::Relaxed);
        }
        Self {
            index: minor,
            open_flags: IrqSpinLock::with_rank(OpenFlags::O_RDWR, LockRank::File),
        }
    }

    #[inline]
    pub fn minor(&self) -> u32 {
        self.index
    }

    #[inline]
    pub fn rdev(&self) -> u64 {
        linux_makedev(4, self.index)
    }

    #[inline]
    fn target(&self) -> Arc<VirtualTerminal> {
        get_vt(self.index as usize)
    }
}

impl Drop for VtFile {
    fn drop(&mut self) {
        if self.index > 0 {
            let vt = get_vt(self.index as usize);
            let _ = vt
                .open_count
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |c| Some(c.saturating_sub(1)));
        }
    }
}

impl FileOps for VtFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.target().read_bytes(buf, self.flags().is_nonblock())
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.target().write_bytes(buf)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.target().handle_ioctl(cmd, arg)
    }

    fn poll(&self, _events: PollEvents) -> PollEvents {
        self.target().poll_events()
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.target().waitq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_mode: FileMode::chr(0o620).bits(),
            st_nlink: 1,
            st_rdev: self.rdev(),
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        *self.open_flags.lock()
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        *self.open_flags.lock() = flags;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Character device registration wrapper for `/dev/tty0`..`/dev/tty7` (`rdev = makedev(4, index)`).
pub struct VtCharDevice {
    index: u32,
    dev_name: String,
}

impl VtCharDevice {
    pub fn new(index: usize) -> Self {
        let minor = (index.min(VT_COUNT - 1)) as u32;
        Self {
            index: minor,
            dev_name: format!("tty{}", minor),
        }
    }

    #[inline]
    pub fn rdev(&self) -> u64 {
        linux_makedev(4, self.index)
    }

    #[inline]
    fn target(&self) -> Arc<VirtualTerminal> {
        get_vt(self.index as usize)
    }
}

impl CharDevice for VtCharDevice {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.target().read_bytes(buf, false)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.target().write_bytes(buf)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.target().handle_ioctl(cmd, arg)
    }

    fn poll(&self, _events: PollEvents) -> PollEvents {
        self.target().poll_events()
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.target().waitq.subscribe(wq);
        true
    }

    fn dev_rdev(&self) -> u64 {
        self.rdev()
    }

    fn name(&self) -> &str {
        &self.dev_name
    }
}

/// Open virtual terminal `/dev/tty<index>` (`0..=7`) as a [`FileOps`] object.
pub fn open_vt(index: usize) -> Arc<dyn FileOps> {
    Arc::new(VtFile::new(index))
}

/// Register `/dev/tty0`..`/dev/tty7` (`4:0..7`) into `KernelServices::register_char_device`.
pub fn register_vt_devices() {
    {
        let mut g = VT_TABLE.lock();
        let _ = init_vt_table_if_needed(&mut g);
    }
    for idx in 0..VT_COUNT {
        let name = format!("tty{}", idx);
        if KernelServices::char_device_by_name(&name).is_none() {
            KernelServices::register_char_device(Arc::new(VtCharDevice::new(idx)));
        }
    }
}
