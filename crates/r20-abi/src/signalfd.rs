//! Linux `signalfd` / `signalfd4` subsystem (`FileOps` + `epoll` / `poll` integration).
//!
//! Provides exact 128-byte UAPI `struct signalfd_siginfo` records, live integration with
//! `KernelServices::sched()` pending signal sets, local queued delivery for unit tests and
//! direct notifications, `SFD_NONBLOCK` / `SFD_CLOEXEC` handling, and mask updates via
//! `signalfd4(existing_fd, ...)`.

use alloc::collections::VecDeque;
use alloc::sync::Arc;
use core::any::Any;
use core::mem::size_of;
use core::sync::atomic::{AtomicBool, Ordering};

use r20_core::errno::{Errno, SysResult};
use r20_core::sched_iface::{sig, SignalSet};
use r20_core::services::KernelServices;
use r20_core::sync::{LockRank, PollEvents, SpinLock, WaitQueue};
use r20_core::vfs_iface::{FileMode, FileOps, KStat, OpenFlags};

use crate::process::{current_process, next_anon_ino};
use crate::types::{Pod, SIG_BLOCK};

/// `signalfd4` non-blocking file status flag (`O_NONBLOCK`).
pub const SFD_NONBLOCK: u32 = 0o4000;
/// `signalfd4` close-on-exec descriptor flag (`O_CLOEXEC`).
pub const SFD_CLOEXEC: u32 = 0o2000000;

/// Allowed flag bits for `signalfd4`.
const SFD_VALID_FLAGS: u32 = SFD_NONBLOCK | SFD_CLOEXEC;

/// Signals that can never be caught or received via `signalfd` (`SIGKILL | SIGSTOP`).
const UNWATCHABLE_SIGNALS: u64 =
    SignalSet::from_sig(sig::SIGKILL).bits() | SignalSet::from_sig(sig::SIGSTOP).bits();

/// Maximum number of locally queued `SignalfdSiginfo` records per instance.
const MAX_LOCAL_QUEUE: usize = 256;

/// Standard Linux `SI_USER` `ssi_code` value.
pub const SI_USER: i32 = 0;

/// Exact 128-byte Linux UAPI `struct signalfd_siginfo` (`include/uapi/linux/signalfd.h`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SignalfdSiginfo {
    pub ssi_signo: u32,
    pub ssi_errno: i32,
    pub ssi_code: i32,
    pub ssi_pid: u32,
    pub ssi_uid: u32,
    pub ssi_fd: i32,
    pub ssi_tid: u32,
    pub ssi_band: u32,
    pub ssi_overrun: u32,
    pub ssi_trapno: u32,
    pub ssi_status: i32,
    pub ssi_int: i32,
    pub ssi_ptr: u64,
    pub ssi_utime: u64,
    pub ssi_stime: u64,
    pub ssi_addr: u64,
    pub ssi_addr_lsb: u16,
    pub __pad2: u16,
    pub ssi_syscall: i32,
    pub ssi_call_addr: u64,
    pub ssi_arch: u32,
    pub __pad: [u8; 28],
}

const _: () = assert!(size_of::<SignalfdSiginfo>() == 128);
unsafe impl Pod for SignalfdSiginfo {}

impl Default for SignalfdSiginfo {
    #[inline]
    fn default() -> Self {
        Self::zeroed()
    }
}

impl SignalfdSiginfo {
    /// Create an all-zero `SignalfdSiginfo`.
    #[inline]
    pub const fn zeroed() -> Self {
        Self {
            ssi_signo: 0,
            ssi_errno: 0,
            ssi_code: 0,
            ssi_pid: 0,
            ssi_uid: 0,
            ssi_fd: 0,
            ssi_tid: 0,
            ssi_band: 0,
            ssi_overrun: 0,
            ssi_trapno: 0,
            ssi_status: 0,
            ssi_int: 0,
            ssi_ptr: 0,
            ssi_utime: 0,
            ssi_stime: 0,
            ssi_addr: 0,
            ssi_addr_lsb: 0,
            __pad2: 0,
            ssi_syscall: 0,
            ssi_call_addr: 0,
            ssi_arch: 0,
            __pad: [0u8; 28],
        }
    }

    /// Construct a `SignalfdSiginfo` for signal `signo` from `(pid, uid)` with `code`.
    #[inline]
    pub const fn from_signal(signo: u32, pid: u32, uid: u32, code: i32) -> Self {
        let mut s = Self::zeroed();
        s.ssi_signo = signo;
        s.ssi_code = code;
        s.ssi_pid = pid;
        s.ssi_uid = uid;
        s
    }

    /// Serialize into exact 128-byte native-endian UAPI layout without `unsafe`.
    pub fn to_bytes(&self) -> [u8; 128] {
        let mut out = [0u8; 128];
        out[0..4].copy_from_slice(&self.ssi_signo.to_ne_bytes());
        out[4..8].copy_from_slice(&self.ssi_errno.to_ne_bytes());
        out[8..12].copy_from_slice(&self.ssi_code.to_ne_bytes());
        out[12..16].copy_from_slice(&self.ssi_pid.to_ne_bytes());
        out[16..20].copy_from_slice(&self.ssi_uid.to_ne_bytes());
        out[20..24].copy_from_slice(&self.ssi_fd.to_ne_bytes());
        out[24..28].copy_from_slice(&self.ssi_tid.to_ne_bytes());
        out[28..32].copy_from_slice(&self.ssi_band.to_ne_bytes());
        out[32..36].copy_from_slice(&self.ssi_overrun.to_ne_bytes());
        out[36..40].copy_from_slice(&self.ssi_trapno.to_ne_bytes());
        out[40..44].copy_from_slice(&self.ssi_status.to_ne_bytes());
        out[44..48].copy_from_slice(&self.ssi_int.to_ne_bytes());
        out[48..56].copy_from_slice(&self.ssi_ptr.to_ne_bytes());
        out[56..64].copy_from_slice(&self.ssi_utime.to_ne_bytes());
        out[64..72].copy_from_slice(&self.ssi_stime.to_ne_bytes());
        out[72..80].copy_from_slice(&self.ssi_addr.to_ne_bytes());
        out[80..82].copy_from_slice(&self.ssi_addr_lsb.to_ne_bytes());
        out[82..84].copy_from_slice(&self.__pad2.to_ne_bytes());
        out[84..88].copy_from_slice(&self.ssi_syscall.to_ne_bytes());
        out[88..96].copy_from_slice(&self.ssi_call_addr.to_ne_bytes());
        out[96..100].copy_from_slice(&self.ssi_arch.to_ne_bytes());
        out[100..128].copy_from_slice(&self.__pad);
        out
    }

    /// Deserialize from a slice of at least 128 bytes without `unsafe`.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 128 {
            return None;
        }
        let u32_at = |off: usize| -> u32 {
            u32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let i32_at = |off: usize| -> i32 {
            i32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let u64_at = |off: usize| -> u64 {
            u64::from_ne_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ])
        };
        let u16_at = |off: usize| -> u16 { u16::from_ne_bytes([bytes[off], bytes[off + 1]]) };
        let mut pad = [0u8; 28];
        pad.copy_from_slice(&bytes[100..128]);
        Some(Self {
            ssi_signo: u32_at(0),
            ssi_errno: i32_at(4),
            ssi_code: i32_at(8),
            ssi_pid: u32_at(12),
            ssi_uid: u32_at(16),
            ssi_fd: i32_at(20),
            ssi_tid: u32_at(24),
            ssi_band: u32_at(28),
            ssi_overrun: u32_at(32),
            ssi_trapno: u32_at(36),
            ssi_status: i32_at(40),
            ssi_int: i32_at(44),
            ssi_ptr: u64_at(48),
            ssi_utime: u64_at(56),
            ssi_stime: u64_at(64),
            ssi_addr: u64_at(72),
            ssi_addr_lsb: u16_at(80),
            __pad2: u16_at(82),
            ssi_syscall: i32_at(84),
            ssi_call_addr: u64_at(88),
            ssi_arch: u32_at(96),
            __pad: pad,
        })
    }
}

#[inline]
const fn sanitize_watch_mask(mask: SignalSet) -> SignalSet {
    SignalSet(mask.bits() & !UNWATCHABLE_SIGNALS)
}

struct SignalfdState {
    watch_mask: SignalSet,
    queue: VecDeque<SignalfdSiginfo>,
    /// Tracks pending bits already consumed when the active `SchedOps` lacks live dequeue.
    consumed_fallback: SignalSet,
}

/// Linux `signalfd` open file description implementing [`FileOps`] and `epoll`/`poll`.
pub struct SignalfdFile {
    ino: u64,
    state: SpinLock<SignalfdState>,
    waitq: WaitQueue,
    nonblock: AtomicBool,
}

impl SignalfdFile {
    /// Create a new `SignalfdFile` watching `mask` with `flags` (`SFD_NONBLOCK | SFD_CLOEXEC`).
    pub fn new(mask: SignalSet, flags: u32) -> SysResult<Arc<Self>> {
        if (flags & !SFD_VALID_FLAGS) != 0 {
            return Err(Errno::EINVAL);
        }
        Ok(Arc::new(Self {
            ino: next_anon_ino(),
            state: SpinLock::with_rank(
                SignalfdState {
                    watch_mask: sanitize_watch_mask(mask),
                    queue: VecDeque::new(),
                    consumed_fallback: SignalSet::EMPTY,
                },
                LockRank::File,
            ),
            waitq: WaitQueue::new(),
            nonblock: AtomicBool::new((flags & SFD_NONBLOCK) != 0),
        }))
    }

    /// Replace the watched signal mask (used by `signalfd4(existing_fd, ...)`).
    /// Silently strips `SIGKILL` and `SIGSTOP` per Linux semantics.
    pub fn update_mask(&self, mask: SignalSet) {
        self.state.lock().watch_mask = sanitize_watch_mask(mask);
    }

    /// Return the currently watched signal mask.
    pub fn watch_mask(&self) -> SignalSet {
        self.state.lock().watch_mask
    }

    /// Update the non-blocking flag.
    pub fn set_nonblock(&self, nonblock: bool) {
        self.nonblock.store(nonblock, Ordering::Relaxed);
    }

    /// Return whether `O_NONBLOCK` / `SFD_NONBLOCK` is enabled.
    #[inline]
    pub fn is_nonblock(&self) -> bool {
        self.nonblock.load(Ordering::Relaxed)
    }

    /// Push a [`SignalfdSiginfo`] into the local queue if its signal matches `watch_mask`
    /// (or unconditionally when `info.ssi_signo != 0` and queued directly).
    pub fn enqueue(&self, info: SignalfdSiginfo) {
        let mut st = self.state.lock();
        if st.queue.len() < MAX_LOCAL_QUEUE {
            st.queue.push_back(info);
        }
        drop(st);
        self.waitq.wake_all();
    }

    /// Enqueue a signal number only if it is present in `watch_mask`.
    pub fn enqueue_if_watched(&self, signo: u32, pid: u32, uid: u32, code: i32) -> bool {
        let pushed = {
            let mut st = self.state.lock();
            if !st.watch_mask.contains(signo) {
                return false;
            }
            if st.queue.len() < MAX_LOCAL_QUEUE {
                st.queue
                    .push_back(SignalfdSiginfo::from_signal(signo, pid, uid, code));
                true
            } else {
                false
            }
        };
        if pushed {
            self.waitq.wake_all();
        }
        pushed
    }

    /// Attempt to pop one signal from the local queue or consume one matching pending signal
    /// from `KernelServices::sched()`. Never holds `self.state` across `SchedOps` calls.
    fn try_dequeue_one(&self) -> Option<SignalfdSiginfo> {
        let watch_mask = {
            let mut st = self.state.lock();
            if let Some(info) = st.queue.pop_front() {
                return Some(info);
            }
            st.watch_mask
        };

        if watch_mask.is_empty() {
            return None;
        }

        let sched = KernelServices::sched()?;
        match sched.dequeue_pending_signal(watch_mask) {
            Ok(Some(signo)) => {
                let pid = sched.current_pid().max(0) as u32;
                let uid = sched.current_uid();
                Some(SignalfdSiginfo::from_signal(signo, pid, uid, SI_USER))
            }
            Ok(None) => None,
            Err(Errno::ENOSYS) => {
                // Fallback for mock SchedOps implementations lacking `dequeue_pending_signal`.
                let raw_pending = sched.pending_signals();
                let mut st = self.state.lock();
                // Clear any previously-consumed bits that are no longer pending in the scheduler.
                st.consumed_fallback = st.consumed_fallback.intersection(raw_pending);
                let available = raw_pending
                    .difference(st.consumed_fallback)
                    .intersection(st.watch_mask);
                let signo = available.first_pending()?;
                st.consumed_fallback.add(signo);
                drop(st);

                let pid = sched.current_pid().max(0) as u32;
                let uid = sched.current_uid();
                Some(SignalfdSiginfo::from_signal(signo, pid, uid, SI_USER))
            }
            Err(_) => None,
        }
    }

    /// Check whether at least one signal is currently readable without consuming it.
    fn has_readable_signal(&self) -> bool {
        let watch_mask = {
            let st = self.state.lock();
            if !st.queue.is_empty() {
                return true;
            }
            st.watch_mask
        };
        if watch_mask.is_empty() {
            return false;
        }
        let Some(sched) = KernelServices::sched() else {
            return false;
        };
        let raw_pending = sched.pending_signals();
        let mut st = self.state.lock();
        st.consumed_fallback = st.consumed_fallback.intersection(raw_pending);
        !raw_pending
            .difference(st.consumed_fallback)
            .intersection(st.watch_mask)
            .is_empty()
    }
}

impl FileOps for SignalfdFile {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        const REC_SIZE: usize = size_of::<SignalfdSiginfo>();
        if buf.len() < REC_SIZE {
            return Err(Errno::EINVAL);
        }
        let max_records = buf.len() / REC_SIZE;

        loop {
            let mut count = 0usize;
            while count < max_records {
                match self.try_dequeue_one() {
                    Some(info) => {
                        let start = count * REC_SIZE;
                        buf[start..start + REC_SIZE].copy_from_slice(&info.to_bytes());
                        count += 1;
                    }
                    None => break,
                }
            }
            if count > 0 {
                return Ok(count * REC_SIZE);
            }
            if self.nonblock.load(Ordering::Relaxed) {
                return Err(Errno::EAGAIN);
            }

            let Some(sched) = KernelServices::sched() else {
                return Err(Errno::EAGAIN);
            };
            // Check for an unmasked signal outside our watch mask -> interrupt with EINTR.
            let watch = self.watch_mask();
            if let Ok(blocked) = sched.sigprocmask(SIG_BLOCK, None) {
                let unmasked_other = sched
                    .pending_signals()
                    .difference(blocked)
                    .difference(watch);
                if !unmasked_other.is_empty() {
                    return Err(Errno::EINTR);
                }
            }
            match sched.sleep_ns(200_000) {
                Ok(()) => {}
                Err(Errno::EINTR) => {
                    if !self.has_readable_signal() {
                        return Err(Errno::EINTR);
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn write(&self, _buf: &[u8]) -> SysResult<usize> {
        Err(Errno::EINVAL)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        if self.has_readable_signal() {
            (PollEvents::POLLIN | PollEvents::POLLRDNORM) & events
        } else {
            PollEvents::EMPTY
        }
    }

    fn subscribe_poll(&self, wq: &Arc<WaitQueue>) -> bool {
        self.waitq.subscribe(wq);
        KernelServices::signal_event_waitq().subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: 3,
            st_ino: self.ino,
            st_mode: FileMode::reg(0o600).bits(),
            st_nlink: 1,
            st_blksize: 4096,
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        if self.nonblock.load(Ordering::Relaxed) {
            OpenFlags::O_RDWR | OpenFlags::O_NONBLOCK
        } else {
            OpenFlags::O_RDWR
        }
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        self.nonblock
            .store(flags.is_nonblock(), Ordering::Relaxed);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Downcast a [`FileOps`] reference to [`SignalfdFile`] via `as_any()`.
#[inline]
pub fn as_signalfd(file: &dyn FileOps) -> Option<&SignalfdFile> {
    file.as_any().downcast_ref::<SignalfdFile>()
}

/// Create a new signalfd (`fd == -1`) or update an existing signalfd's watch mask and flags
/// (`fd >= 0`) in the current process's FD table (`signalfd` / `signalfd4` syscall backend).
pub fn create_or_update_signalfd(fd: i32, mask: SignalSet, flags: u32) -> SysResult<i32> {
    if (flags & !SFD_VALID_FLAGS) != 0 {
        return Err(Errno::EINVAL);
    }
    let cloexec = (flags & SFD_CLOEXEC) != 0;
    let nonblock = (flags & SFD_NONBLOCK) != 0;

    if fd == -1 {
        let file: Arc<dyn FileOps> = SignalfdFile::new(mask, flags)?;
        let new_fd = current_process()
            .fd_table
            .lock()
            .alloc(file, cloexec, None)?;
        return Ok(new_fd);
    }

    if fd < 0 {
        return Err(Errno::EBADF);
    }

    let proc = current_process();
    let mut table = proc.fd_table.lock();
    let file = table.get_file(fd)?;
    let sfd = as_signalfd(file.as_ref()).ok_or(Errno::EINVAL)?;
    sfd.update_mask(mask);
    sfd.set_nonblock(nonblock);
    table.set_cloexec(fd, cloexec)?;
    Ok(fd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::offset_of;
    use crate::process::AbiEpoll;
    use crate::types::{EpollEvent, EPOLL_CTL_ADD};

    #[test]
    fn test_signalfd_siginfo_uapi_layout() {
        assert_eq!(size_of::<SignalfdSiginfo>(), 128);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_signo), 0);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_errno), 4);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_code), 8);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_pid), 12);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_uid), 16);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_ptr), 48);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_addr), 72);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_addr_lsb), 80);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_syscall), 84);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_call_addr), 88);
        assert_eq!(offset_of!(SignalfdSiginfo, ssi_arch), 96);
        assert_eq!(offset_of!(SignalfdSiginfo, __pad), 100);

        let orig = SignalfdSiginfo::from_signal(sig::SIGUSR1, 42, 1000, SI_USER);
        let raw = orig.to_bytes();
        let decoded = SignalfdSiginfo::from_bytes(&raw).expect("decode 128B siginfo");
        assert_eq!(decoded, orig);
    }

    #[test]
    fn test_signalfd_flags_mask_read_and_epoll() {
        // Invalid flags rejected.
        assert_eq!(
            SignalfdFile::new(SignalSet::from_sig(sig::SIGUSR1), 0x1234).err(),
            Some(Errno::EINVAL)
        );

        // SIGKILL and SIGSTOP are silently masked out.
        let mask = SignalSet::from_sig(sig::SIGUSR1)
            .union(SignalSet::from_sig(sig::SIGKILL))
            .union(SignalSet::from_sig(sig::SIGSTOP));
        let sfd = SignalfdFile::new(mask, SFD_NONBLOCK | SFD_CLOEXEC).unwrap();
        assert!(sfd.watch_mask().contains(sig::SIGUSR1));
        assert!(!sfd.watch_mask().contains(sig::SIGKILL));
        assert!(!sfd.watch_mask().contains(sig::SIGSTOP));
        assert!(sfd.flags().is_nonblock());

        // Short buffer returns EINVAL even when empty.
        let mut short_buf = [0u8; 64];
        assert_eq!(sfd.read(&mut short_buf), Err(Errno::EINVAL));

        // Empty non-blocking read returns EAGAIN; poll is empty.
        let mut buf = [0u8; 256];
        assert_eq!(sfd.read(&mut buf), Err(Errno::EAGAIN));
        assert_eq!(sfd.poll(PollEvents::POLLIN), PollEvents::EMPTY);

        // Wire into epoll.
        let ep = AbiEpoll::new();
        let sfd_file: Arc<dyn FileOps> = Arc::clone(&sfd) as Arc<dyn FileOps>;
        ep.ctl(
            EPOLL_CTL_ADD,
            7,
            Some(Arc::clone(&sfd_file)),
            Some(EpollEvent {
                events: PollEvents::POLLIN.bits(),
                data: 0xDEAD_BEEF,
            }),
        )
        .unwrap();
        assert!(ep.poll_once(4).is_empty());

        // Unwatched signal ignored by enqueue_if_watched; watched signals queued & wake epoll.
        assert!(!sfd.enqueue_if_watched(sig::SIGTERM, 1, 0, SI_USER));
        assert!(sfd.enqueue_if_watched(sig::SIGUSR1, 99, 0, SI_USER));
        sfd.update_mask(SignalSet::from_sig(sig::SIGTERM).union(SignalSet::from_sig(sig::SIGUSR1)));
        assert!(sfd.enqueue_if_watched(sig::SIGTERM, 100, 0, SI_USER));

        let ready = ep.poll_once(4);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].data, 0xDEAD_BEEF);
        assert_ne!(ready[0].events & PollEvents::POLLIN.bits(), 0);

        // Multi-record read with partial-fit buffer (200B fits 1 record = 128B, leaves 2nd).
        let mut partial = [0u8; 200];
        let n1 = sfd.read(&mut partial).unwrap();
        assert_eq!(n1, 128);
        let first = SignalfdSiginfo::from_bytes(&partial[0..128]).unwrap();
        assert_eq!(first.ssi_signo, sig::SIGUSR1);
        assert_eq!(first.ssi_pid, 99);

        // Second signal still readable and epoll still ready.
        assert_eq!(ep.poll_once(4).len(), 1);
        let n2 = sfd.read(&mut buf).unwrap();
        assert_eq!(n2, 128);
        let second = SignalfdSiginfo::from_bytes(&buf[0..128]).unwrap();
        assert_eq!(second.ssi_signo, sig::SIGTERM);
        assert_eq!(second.ssi_pid, 100);

        // Write to signalfd returns EINVAL.
        assert_eq!(sfd.write(&[0u8; 8]), Err(Errno::EINVAL));

        // Drained -> EAGAIN and epoll empty again.
        assert_eq!(sfd.read(&mut buf), Err(Errno::EAGAIN));
        assert!(ep.poll_once(4).is_empty());
        assert!(as_signalfd(sfd_file.as_ref()).is_some());
    }

    #[test]
    fn test_create_or_update_signalfd_fd_table() {
        let mask1 = SignalSet::from_sig(sig::SIGUSR1);
        let fd = create_or_update_signalfd(-1, mask1, SFD_NONBLOCK | SFD_CLOEXEC).unwrap();
        assert!(fd >= 0);

        // Update mask on existing fd returns the same fd.
        let mask2 = SignalSet::from_sig(sig::SIGCHLD);
        let fd2 = create_or_update_signalfd(fd, mask2, SFD_NONBLOCK).unwrap();
        assert_eq!(fd2, fd);

        let entry = current_process().fd_table.lock().get(fd).unwrap();
        assert!(!entry.cloexec);
        let sfd = as_signalfd(entry.file.as_ref()).unwrap();
        assert_eq!(sfd.watch_mask(), mask2);
        assert!(sfd.is_nonblock());

        // Non-signalfd fd (stdout = 1) returns EINVAL.
        assert_eq!(
            create_or_update_signalfd(1, mask1, 0),
            Err(Errno::EINVAL)
        );
        // Cleanup FD.
        let _ = current_process().fd_table.lock().remove(fd);
    }
}
