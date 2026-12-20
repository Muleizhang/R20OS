//! POSIX per-process and per-thread signals, signal masks, `rt_sigaction`,
//! `rt_sigprocmask`, `rt_sigpending`, `sigaltstack`, default dispositions,
//! and arch-agnostic signal delivery / `rt_sigreturn` state machine.

use alloc::vec::Vec;
use core::mem::size_of;

use r20_core::errno::{Errno, SysResult};
use r20_core::hal::TrapRegs;
use r20_core::sched_iface::{
    sig, Pid, SigAction, SignalSet, SA_NODEFER, SA_ONSTACK, SA_RESETHAND, SA_RESTORER, SA_SIGINFO,
    SIG_DFL, SIG_IGN,
};

/// `rt_sigprocmask` `how` constants.
pub const SIG_BLOCK: i32 = 0;
pub const SIG_UNBLOCK: i32 = 1;
pub const SIG_SETMASK: i32 = 2;

/// `sigaltstack` flags and minimum stack size.
pub const SS_ONSTACK: i32 = 1;
pub const SS_DISABLE: i32 = 2;
pub const SS_AUTODISARM: i32 = 1 << 31;
pub const MINSIGSTKSZ: usize = 2048;

/// Standard `siginfo_t.si_code` values.
pub const SI_USER: i32 = 0;
pub const SI_KERNEL: i32 = 0x80;
pub const SI_TKILL: i32 = -6;
pub const CLD_EXITED: i32 = 1;
pub const CLD_KILLED: i32 = 2;
pub const CLD_DUMPED: i32 = 3;
pub const CLD_STOPPED: i32 = 5;
pub const CLD_CONTINUED: i32 = 6;

/// Red-zone safety margin preserved below interrupted user SP before pushing a signal frame.
pub const SIGNAL_RED_ZONE_BYTES: usize = 128;

/// Bitmask of signals that can never be blocked or ignored (`SIGKILL | SIGSTOP`).
pub const UNBLOCKABLE_SIGNALS: SignalSet =
    SignalSet::from_sig(sig::SIGKILL).union(SignalSet::from_sig(sig::SIGSTOP));

/// Bitmask of job-control stop signals (`SIGSTOP | SIGTSTP | SIGTTIN | SIGTTOU`).
pub const STOP_SIGNALS: SignalSet = SignalSet::from_sig(sig::SIGSTOP)
    .union(SignalSet::from_sig(sig::SIGTSTP))
    .union(SignalSet::from_sig(sig::SIGTTIN))
    .union(SignalSet::from_sig(sig::SIGTTOU));

/// Validate that `sig_num` is in `1..=64`.
#[inline]
pub const fn is_valid_signal(sig_num: u32) -> bool {
    sig_num >= 1 && sig_num <= sig::NSIG
}

/// Strip `SIGKILL` and `SIGSTOP` from a signal mask.
#[inline]
pub const fn sanitize_mask(mask: SignalSet) -> SignalSet {
    mask.difference(UNBLOCKABLE_SIGNALS)
}

/// Default POSIX action when a signal handler is `SIG_DFL`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum DefaultAction {
    /// Terminate the process.
    Term,
    /// Terminate the process and produce a core dump indicator.
    Core,
    /// Stop all threads in the process.
    Stop,
    /// Resume a stopped process.
    Cont,
    /// Ignore the signal.
    Ign,
}

/// Return the POSIX default action for signal `sig_num` (`1..=64`).
pub const fn default_action(sig_num: u32) -> DefaultAction {
    match sig_num {
        sig::SIGCHLD | sig::SIGURG | sig::SIGWINCH => DefaultAction::Ign,
        sig::SIGCONT => DefaultAction::Cont,
        sig::SIGSTOP | sig::SIGTSTP | sig::SIGTTIN | sig::SIGTTOU => DefaultAction::Stop,
        sig::SIGQUIT
        | sig::SIGILL
        | sig::SIGTRAP
        | sig::SIGABRT
        | sig::SIGBUS
        | sig::SIGFPE
        | sig::SIGSEGV
        | sig::SIGXCPU
        | sig::SIGXFSZ
        | sig::SIGSYS => DefaultAction::Core,
        _ => DefaultAction::Term,
    }
}

/// Portable POSIX `siginfo_t` metadata.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SigInfo {
    pub si_signo: i32,
    pub si_errno: i32,
    pub si_code: i32,
    pub si_pid: Pid,
    pub si_uid: u32,
    pub si_status: i32,
    pub si_addr: usize,
}

/// Linux `stack_t` representation for `sigaltstack(2)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SigAltStack {
    pub ss_sp: usize,
    pub ss_flags: i32,
    pub ss_size: usize,
}

impl Default for SigAltStack {
    #[inline]
    fn default() -> Self {
        Self::disabled()
    }
}

impl SigAltStack {
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            ss_sp: 0,
            ss_flags: SS_DISABLE,
            ss_size: 0,
        }
    }

    #[inline]
    pub const fn is_disabled(&self) -> bool {
        (self.ss_flags & SS_DISABLE) != 0 || self.ss_size == 0
    }

    #[inline]
    pub const fn contains_sp(&self, sp: usize) -> bool {
        if self.is_disabled() {
            return false;
        }
        sp >= self.ss_sp && sp < self.ss_sp.saturating_add(self.ss_size)
    }

    #[inline]
    pub const fn top(&self) -> usize {
        self.ss_sp.saturating_add(self.ss_size)
    }

    /// Query and optionally update the alternate signal stack (`sigaltstack(2)`).
    pub fn apply(&mut self, new: Option<SigAltStack>, current_sp: usize) -> SysResult<SigAltStack> {
        let on_stack = self.contains_sp(current_sp);
        let mut old = *self;
        if on_stack {
            old.ss_flags |= SS_ONSTACK;
        } else {
            old.ss_flags &= !SS_ONSTACK;
        }

        if let Some(req) = new {
            if on_stack {
                return Err(Errno::EPERM);
            }
            let allowed_flags = SS_DISABLE | SS_AUTODISARM;
            if (req.ss_flags & !allowed_flags) != 0 {
                return Err(Errno::EINVAL);
            }
            if (req.ss_flags & SS_DISABLE) != 0 {
                *self = Self::disabled();
            } else {
                if req.ss_size < MINSIGSTKSZ {
                    return Err(Errno::ENOMEM);
                }
                *self = SigAltStack {
                    ss_sp: req.ss_sp,
                    ss_flags: req.ss_flags & SS_AUTODISARM,
                    ss_size: req.ss_size,
                };
            }
        }
        Ok(old)
    }
}

/// Process-wide signal disposition table (shared by threads created with `CLONE_SIGHAND`).
#[derive(Clone, Debug)]
pub struct SigHandlers {
    actions: [SigAction; sig::NSIG as usize],
}

impl Default for SigHandlers {
    fn default() -> Self {
        Self::new()
    }
}

impl SigHandlers {
    pub const fn new() -> Self {
        Self {
            actions: [SigAction {
                handler: SIG_DFL,
                flags: 0,
                restorer: 0,
                mask: SignalSet::EMPTY,
            }; sig::NSIG as usize],
        }
    }

    /// Read the current [`SigAction`] for `sig_num` (`1..=64`).
    pub fn get(&self, sig_num: u32) -> SysResult<SigAction> {
        if !is_valid_signal(sig_num) {
            return Err(Errno::EINVAL);
        }
        Ok(self.actions[(sig_num - 1) as usize])
    }

    /// Query and optionally replace the [`SigAction`] for `sig_num` (`rt_sigaction`).
    pub fn set(&mut self, sig_num: u32, act: Option<SigAction>) -> SysResult<SigAction> {
        if !is_valid_signal(sig_num) {
            return Err(Errno::EINVAL);
        }
        let idx = (sig_num - 1) as usize;
        let old = self.actions[idx];
        if let Some(mut new_act) = act {
            if sig_num == sig::SIGKILL || sig_num == sig::SIGSTOP {
                return Err(Errno::EINVAL);
            }
            new_act.mask = sanitize_mask(new_act.mask);
            self.actions[idx] = new_act;
        }
        Ok(old)
    }

    /// Reset caught signal handlers to `SIG_DFL` on `execve`, preserving `SIG_IGN`.
    pub fn reset_for_exec(&mut self) {
        for act in &mut self.actions {
            if act.handler != SIG_DFL && act.handler != SIG_IGN {
                *act = SigAction::default();
            } else {
                act.flags = 0;
                act.restorer = 0;
                act.mask = SignalSet::EMPTY;
            }
        }
    }

    /// Check whether `sig_num` is explicitly ignored (`SIG_IGN`) or `SIG_DFL` with `Ign` default.
    pub fn is_ignored(&self, sig_num: u32) -> bool {
        if !is_valid_signal(sig_num) {
            return false;
        }
        if sig_num == sig::SIGKILL || sig_num == sig::SIGSTOP {
            return false;
        }
        let act = self.actions[(sig_num - 1) as usize];
        if act.handler == SIG_IGN {
            true
        } else if act.handler == SIG_DFL {
            matches!(default_action(sig_num), DefaultAction::Ign)
        } else {
            false
        }
    }

    /// Return `true` if any signal in `deliverable` has a non-ignored disposition
    /// (`SIGKILL`/`SIGSTOP`, custom handler, or non-`Ign` default action).
    pub fn has_actionable(&self, deliverable: SignalSet) -> bool {
        let mut bits = deliverable.bits();
        while bits != 0 {
            let sig_num = bits.trailing_zeros() + 1;
            bits &= bits - 1;
            if !self.is_ignored(sig_num) {
                return true;
            }
        }
        false
    }
}

/// Portable userspace signal frame layout written onto the user stack on delivery.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct RtSigFrame {
    pub sig: u32,
    pub _pad: u32,
    pub restorer: usize,
    pub siginfo: SigInfo,
    pub saved_regs: TrapRegs,
    pub saved_mask: SignalSet,
}

impl RtSigFrame {
    /// Safely serialize this frame into a zero-initialized byte buffer matching the exact
    /// `#[repr(C, align(16))]` field offsets, avoiding any read of uninitialized struct padding.
    pub fn to_bytes(&self) -> [u8; size_of::<Self>()] {
        let mut buf = [0u8; size_of::<Self>()];

        #[inline]
        fn put(buf: &mut [u8], off: usize, bytes: &[u8]) {
            buf[off..off + bytes.len()].copy_from_slice(bytes);
        }

        put(&mut buf, core::mem::offset_of!(Self, sig), &self.sig.to_ne_bytes());
        put(&mut buf, core::mem::offset_of!(Self, _pad), &self._pad.to_ne_bytes());
        put(&mut buf, core::mem::offset_of!(Self, restorer), &self.restorer.to_ne_bytes());

        let si_base = core::mem::offset_of!(Self, siginfo);
        put(&mut buf, si_base + core::mem::offset_of!(SigInfo, si_signo), &self.siginfo.si_signo.to_ne_bytes());
        put(&mut buf, si_base + core::mem::offset_of!(SigInfo, si_errno), &self.siginfo.si_errno.to_ne_bytes());
        put(&mut buf, si_base + core::mem::offset_of!(SigInfo, si_code), &self.siginfo.si_code.to_ne_bytes());
        put(&mut buf, si_base + core::mem::offset_of!(SigInfo, si_pid), &self.siginfo.si_pid.to_ne_bytes());
        put(&mut buf, si_base + core::mem::offset_of!(SigInfo, si_uid), &self.siginfo.si_uid.to_ne_bytes());
        put(&mut buf, si_base + core::mem::offset_of!(SigInfo, si_status), &self.siginfo.si_status.to_ne_bytes());
        put(&mut buf, si_base + core::mem::offset_of!(SigInfo, si_addr), &self.siginfo.si_addr.to_ne_bytes());

        let r_base = core::mem::offset_of!(Self, saved_regs);
        put(&mut buf, r_base + core::mem::offset_of!(TrapRegs, syscall_nr), &self.saved_regs.syscall_nr.to_ne_bytes());
        let args_off = r_base + core::mem::offset_of!(TrapRegs, args);
        for (i, arg) in self.saved_regs.args.iter().enumerate() {
            put(&mut buf, args_off + i * size_of::<usize>(), &arg.to_ne_bytes());
        }
        put(&mut buf, r_base + core::mem::offset_of!(TrapRegs, ret), &self.saved_regs.ret.to_ne_bytes());
        put(&mut buf, r_base + core::mem::offset_of!(TrapRegs, ip), &self.saved_regs.ip.to_ne_bytes());
        put(&mut buf, r_base + core::mem::offset_of!(TrapRegs, sp), &self.saved_regs.sp.to_ne_bytes());
        put(&mut buf, r_base + core::mem::offset_of!(TrapRegs, tls), &self.saved_regs.tls.to_ne_bytes());
        put(&mut buf, r_base + core::mem::offset_of!(TrapRegs, flags), &self.saved_regs.flags.to_ne_bytes());
        put(&mut buf, r_base + core::mem::offset_of!(TrapRegs, is_user), &[u8::from(self.saved_regs.is_user)]);

        put(&mut buf, core::mem::offset_of!(Self, saved_mask), &self.saved_mask.bits().to_ne_bytes());
        buf
    }
}

/// Kernel-tracked saved frame enabling nested signal delivery and arch-agnostic `rt_sigreturn`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SavedSignalFrame {
    pub sig: u32,
    pub saved_regs: TrapRegs,
    pub saved_mask: SignalSet,
    pub saved_altstack: Option<SigAltStack>,
    pub user_frame_sp: usize,
}

/// Handler entry metadata returned when a user signal handler is invoked.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SignalFrameSetup {
    pub sig: u32,
    pub handler: usize,
    pub restorer: usize,
    pub frame_sp: usize,
    pub siginfo_ptr: usize,
    pub ucontext_ptr: usize,
    pub on_altstack: bool,
}

/// Outcome of the signal delivery state machine.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SignalDeliveryOutcome {
    /// No deliverable unmasked signals pending.
    None,
    /// Process must terminate with `sig` (and optional `core_dumped`).
    Terminate { sig: u32, core_dumped: bool },
    /// Process must stop due to job-control signal `sig`.
    Stop(u32),
    /// Process continued (`SIGCONT`).
    Continue,
    /// User trap registers have been rewritten to invoke the registered handler.
    InvokeHandler(SignalFrameSetup),
}

/// Per-thread signal state (pending thread-directed set, mask, altstack, active frames).
#[derive(Clone, Debug, Default)]
pub struct ThreadSignalState {
    pub pending: SignalSet,
    pub sigmask: SignalSet,
    pub saved_sigmask: Option<SignalSet>,
    pub altstack: SigAltStack,
    pub frame_stack: Vec<SavedSignalFrame>,
}

impl ThreadSignalState {
    pub const fn new() -> Self {
        Self {
            pending: SignalSet::EMPTY,
            sigmask: SignalSet::EMPTY,
            saved_sigmask: None,
            altstack: SigAltStack::disabled(),
            frame_stack: Vec::new(),
        }
    }

    /// Fork/clone inheritance: child inherits `sigmask` and `altstack` with cleared pending/frames.
    pub fn clone_for_child(&self) -> Self {
        Self {
            pending: SignalSet::EMPTY,
            sigmask: self.sigmask,
            saved_sigmask: None,
            altstack: self.altstack,
            frame_stack: Vec::new(),
        }
    }

    /// Reset altstack and active handler frames on `execve` (POSIX preserves `sigmask` and pending).
    pub fn reset_for_exec(&mut self) {
        self.altstack = SigAltStack::disabled();
        self.saved_sigmask = None;
        self.frame_stack.clear();
    }

    /// Implement `rt_sigprocmask(how, set, oldset)`.
    pub fn sigprocmask(&mut self, how: i32, set: Option<SignalSet>) -> SysResult<SignalSet> {
        let old = self.sigmask;
        if let Some(s) = set {
            let clean = sanitize_mask(s);
            match how {
                SIG_BLOCK => self.sigmask = sanitize_mask(self.sigmask.union(clean)),
                SIG_UNBLOCK => self.sigmask = sanitize_mask(self.sigmask.difference(clean)),
                SIG_SETMASK => self.sigmask = clean,
                _ => return Err(Errno::EINVAL),
            }
        }
        Ok(old)
    }

    /// Queue a thread-directed signal, applying POSIX stop/continue mutual cancellation rules.
    pub fn queue_thread_signal(&mut self, sig_num: u32) -> SysResult<()> {
        if !is_valid_signal(sig_num) {
            return Err(Errno::EINVAL);
        }
        if sig_num == sig::SIGCONT {
            self.pending = self.pending.difference(STOP_SIGNALS);
        } else if STOP_SIGNALS.contains(sig_num) {
            self.pending.remove(sig::SIGCONT);
        }
        self.pending.add(sig_num);
        Ok(())
    }

    /// Return the combined pending signal set (`thread_pending | shared_pending`).
    #[inline]
    pub const fn combined_pending(&self, shared_pending: SignalSet) -> SignalSet {
        self.pending.union(shared_pending)
    }

    /// Return all pending signals not currently blocked by `self.sigmask`.
    #[inline]
    pub const fn deliverable(&self, shared_pending: SignalSet) -> SignalSet {
        self.combined_pending(shared_pending)
            .difference(self.sigmask)
    }

    #[inline]
    pub const fn has_deliverable(&self, shared_pending: SignalSet) -> bool {
        !self.deliverable(shared_pending).is_empty()
    }

    /// Begin `rt_sigsuspend`: save current mask and temporarily install `temp_mask`.
    pub fn begin_sigsuspend(&mut self, temp_mask: SignalSet) {
        if self.saved_sigmask.is_none() {
            self.saved_sigmask = Some(self.sigmask);
        }
        self.sigmask = sanitize_mask(temp_mask);
    }

    /// Restore `saved_sigmask` if a `sigsuspend` returned without invoking a handler.
    pub fn finish_sigsuspend(&mut self) {
        if let Some(orig) = self.saved_sigmask.take() {
            self.sigmask = sanitize_mask(orig);
        }
    }

    /// Pick the highest-priority deliverable signal (`SIGKILL` first, then `SIGSTOP`, else lowest).
    fn dequeue_next_deliverable(&mut self, shared_pending: &mut SignalSet) -> Option<u32> {
        let ready = self.deliverable(*shared_pending);
        if ready.is_empty() {
            return None;
        }
        let sig_num = if ready.contains(sig::SIGKILL) {
            sig::SIGKILL
        } else if ready.contains(sig::SIGSTOP) {
            sig::SIGSTOP
        } else {
            ready.first_pending()?
        };

        if self.pending.contains(sig_num) {
            self.pending.remove(sig_num);
        } else {
            shared_pending.remove(sig_num);
        }
        Some(sig_num)
    }

    /// Arch-agnostic signal delivery state machine (pure in-memory, lock-safe).
    ///
    /// Dequeues deliverable signals from thread/process pending sets, skips ignored signals,
    /// resolves default actions (`Term`/`Core`/`Stop`/`Cont`), or prepares a portable user signal
    /// frame (`RtSigFrame`) and rewrites `regs` for handler execution.
    ///
    /// Returns `(outcome, Option<(frame_sp, RtSigFrame)>)` so the caller MUST release all
    /// scheduler/process spinlocks before copying the frame to userspace memory.
    pub fn deliver_pending(
        &mut self,
        shared_pending: &mut SignalSet,
        handlers: &mut SigHandlers,
        regs: &mut TrapRegs,
        arch_restorer: usize,
        sender_pid: Pid,
        sender_uid: u32,
    ) -> (SignalDeliveryOutcome, Option<(usize, RtSigFrame)>) {
        while let Some(sig_num) = self.dequeue_next_deliverable(shared_pending) {
            if sig_num == sig::SIGKILL {
                return (
                    SignalDeliveryOutcome::Terminate {
                        sig: sig::SIGKILL,
                        core_dumped: false,
                    },
                    None,
                );
            }
            if sig_num == sig::SIGSTOP {
                return (SignalDeliveryOutcome::Stop(sig::SIGSTOP), None);
            }

            let act = match handlers.get(sig_num) {
                Ok(a) => a,
                Err(_) => continue,
            };

            if act.handler == SIG_IGN {
                continue;
            }

            if act.handler == SIG_DFL {
                match default_action(sig_num) {
                    DefaultAction::Ign => continue,
                    DefaultAction::Term => {
                        return (
                            SignalDeliveryOutcome::Terminate {
                                sig: sig_num,
                                core_dumped: false,
                            },
                            None,
                        );
                    }
                    DefaultAction::Core => {
                        return (
                            SignalDeliveryOutcome::Terminate {
                                sig: sig_num,
                                core_dumped: true,
                            },
                            None,
                        );
                    }
                    DefaultAction::Stop => {
                        return (SignalDeliveryOutcome::Stop(sig_num), None);
                    }
                    DefaultAction::Cont => {
                        return (SignalDeliveryOutcome::Continue, None);
                    }
                }
            }

            // Custom userspace signal handler setup.
            let saved_regs = *regs;
            let saved_mask = self.saved_sigmask.take().unwrap_or(self.sigmask);

            let use_altstack = (act.flags & SA_ONSTACK) != 0
                && !self.altstack.is_disabled()
                && !self.altstack.contains_sp(regs.sp);

            let stack_top = if use_altstack {
                self.altstack.top()
            } else {
                regs.sp.saturating_sub(SIGNAL_RED_ZONE_BYTES)
            };

            let saved_altstack = if use_altstack && (self.altstack.ss_flags & SS_AUTODISARM) != 0 {
                let prev = self.altstack;
                self.altstack = SigAltStack::disabled();
                Some(prev)
            } else {
                None
            };

            let frame_size = size_of::<RtSigFrame>();
            let frame_sp = stack_top.saturating_sub(frame_size) & !0xFusize;

            let restorer = if (act.flags & SA_RESTORER) != 0 && act.restorer != 0 {
                act.restorer
            } else {
                arch_restorer
            };

            let siginfo = SigInfo {
                si_signo: sig_num as i32,
                si_errno: 0,
                si_code: SI_USER,
                si_pid: sender_pid,
                si_uid: sender_uid,
                si_status: 0,
                si_addr: 0,
            };

            let user_frame = RtSigFrame {
                sig: sig_num,
                _pad: 0,
                restorer,
                siginfo,
                saved_regs,
                saved_mask,
            };

            self.frame_stack.push(SavedSignalFrame {
                sig: sig_num,
                saved_regs,
                saved_mask,
                saved_altstack,
                user_frame_sp: frame_sp,
            });

            // Block handler's `sa_mask` (and `sig_num` itself unless `SA_NODEFER`).
            let mut new_mask = self.sigmask.union(act.mask);
            if (act.flags & SA_NODEFER) == 0 {
                new_mask.add(sig_num);
            }
            self.sigmask = sanitize_mask(new_mask);

            // Reset disposition to `SIG_DFL` if `SA_RESETHAND` was requested.
            if (act.flags & SA_RESETHAND) != 0 {
                let _ = handlers.set(sig_num, Some(SigAction::default()));
            }

            // Rewrite trap registers to enter the user signal handler.
            let siginfo_ptr = if (act.flags & SA_SIGINFO) != 0 && frame_sp != 0 {
                frame_sp + core::mem::offset_of!(RtSigFrame, siginfo)
            } else {
                0
            };
            let ucontext_ptr = if (act.flags & SA_SIGINFO) != 0 && frame_sp != 0 {
                frame_sp + core::mem::offset_of!(RtSigFrame, saved_regs)
            } else {
                0
            };

            regs.ip = act.handler;
            regs.sp = frame_sp;
            regs.args = [sig_num as usize, siginfo_ptr, ucontext_ptr, 0, 0, 0];

            return (
                SignalDeliveryOutcome::InvokeHandler(SignalFrameSetup {
                    sig: sig_num,
                    handler: act.handler,
                    restorer,
                    frame_sp,
                    siginfo_ptr,
                    ucontext_ptr,
                    on_altstack: use_altstack,
                }),
                Some((frame_sp, user_frame)),
            );
        }

        (SignalDeliveryOutcome::None, None)
    }

    /// Execute `rt_sigreturn`: pop the most recent signal frame and restore `regs`, `sigmask`,
    /// and any auto-disarmed `sigaltstack`.
    pub fn rt_sigreturn(&mut self, regs: &mut TrapRegs) -> SysResult<u32> {
        let frame = self.frame_stack.pop().ok_or(Errno::EFAULT)?;
        *regs = frame.saved_regs;
        self.sigmask = sanitize_mask(frame.saved_mask);
        if let Some(alt) = frame.saved_altstack {
            self.altstack = alt;
        }
        Ok(frame.sig)
    }

    /// Number of currently active (nested) signal handler frames.
    #[inline]
    pub fn active_frame_depth(&self) -> usize {
        self.frame_stack.len()
    }
}
