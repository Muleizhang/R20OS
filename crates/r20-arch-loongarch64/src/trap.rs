//! LoongArch64 exception/interrupt entry (`CSR_EENTRY`), `SYSCALL 0` dispatch,
//! page-fault dispatch, `__ex_table` safe usercopy, `switch_context`,
//! `enter_user` (`ERTN`), and Linux LoongArch64 signal frame / `rt_sigreturn`.

use r20_core::addr::{PhysAddr, VirtAddr};
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::{PageFaultInfo, TrapFrame, TrapRegs};
use r20_core::sched_iface::{sig, SigAction, SignalSet, SA_RESTORER};
use r20_core::services::KernelServices;

use crate::csr::{
    self, ECFG_LIE_MASK, ECODE_ADE, ECODE_ALE, ECODE_BRK, ECODE_FPE, ECODE_INE, ECODE_INT,
    ECODE_IPE, ECODE_PIF, ECODE_PIL, ECODE_PIS, ECODE_PME, ECODE_PNR, ECODE_PNX, ECODE_PPI,
    ECODE_SYS, IRQ_HWI0, IRQ_HWI1, IRQ_IPI, IRQ_TI, PRMD_PIE, PRMD_PPLV_MASK, PRMD_USER_INITIAL,
};
use crate::mm::USER_VA_END;

// ---------------------------------------------------------------------------
// LoongArch64 Trap Frame (`TrapFrame` implementation)
// ---------------------------------------------------------------------------

/// Full CPU register snapshot saved on the kernel stack by `trap_entry_la64`.
#[repr(C, align(16))]
#[derive(Clone, Debug)]
pub struct LoongArchTrapFrame {
    /// General-purpose registers `$r0..$r31`.
    pub regs: [u64; 32],
    /// Exception Return Address (`CSR_ERA`).
    pub era: u64,
    /// Previous Mode Information (`CSR_PRMD`: `PPLV[1:0]`, `PIE[2]`).
    pub prmd: u64,
    /// Bad Virtual Address (`CSR_BADV`).
    pub badv: u64,
    /// Exception Status (`CSR_ESTAT`).
    pub estat: u64,
    /// Saved lower-half page directory physical address (`CSR_PGDL`).
    pub pgdl: u64,
    /// Alignment padding to keep `vr` 16-byte aligned.
    pub _pad: u64,
    /// 128-bit LSX vector registers `$vr0..$vr31` (low 64 bits alias `$f0..$f31`).
    pub vr: [[u64; 2]; 32],
    /// Floating-point control/status register (`$fcsr0`).
    pub fcsr: u64,
    /// Packed floating-point condition flags (`$fcc0..$fcc7`).
    pub fcc: u64,
}

pub const TRAP_FRAME_SIZE: usize = core::mem::size_of::<LoongArchTrapFrame>();

const _: () = assert!(TRAP_FRAME_SIZE == 832);
const _: () = assert!(TRAP_FRAME_SIZE % 16 == 0);
const _: () = assert!(core::mem::offset_of!(LoongArchTrapFrame, regs) == 0);
const _: () = assert!(core::mem::offset_of!(LoongArchTrapFrame, era) == 256);
const _: () = assert!(core::mem::offset_of!(LoongArchTrapFrame, prmd) == 264);
const _: () = assert!(core::mem::offset_of!(LoongArchTrapFrame, badv) == 272);
const _: () = assert!(core::mem::offset_of!(LoongArchTrapFrame, estat) == 280);
const _: () = assert!(core::mem::offset_of!(LoongArchTrapFrame, pgdl) == 288);
const _: () = assert!(core::mem::offset_of!(LoongArchTrapFrame, vr) == 304);
const _: () = assert!(core::mem::offset_of!(LoongArchTrapFrame, fcsr) == 816);
const _: () = assert!(core::mem::offset_of!(LoongArchTrapFrame, fcc) == 824);

impl Default for LoongArchTrapFrame {
    fn default() -> Self {
        Self::new_user(0, 0, 0)
    }
}

impl LoongArchTrapFrame {
    /// Construct a fresh user-mode (`PLV3`, `PIE=1`) trap frame.
    pub const fn new_user(entry_ip: u64, user_sp: u64, pgdl: u64) -> Self {
        let mut regs = [0u64; 32];
        regs[3] = user_sp;
        Self {
            regs,
            era: entry_ip,
            prmd: PRMD_USER_INITIAL,
            badv: 0,
            estat: 0,
            pgdl,
            _pad: 0,
            vr: [[0u64; 2]; 32],
            fcsr: 0,
            fcc: 0,
        }
    }
}

impl TrapFrame for LoongArchTrapFrame {
    #[inline]
    fn syscall_nr(&self) -> usize {
        self.regs[11] as usize // $a7
    }

    #[inline]
    fn args(&self) -> [usize; 6] {
        [
            self.regs[4] as usize, // $a0
            self.regs[5] as usize, // $a1
            self.regs[6] as usize, // $a2
            self.regs[7] as usize, // $a3
            self.regs[8] as usize, // $a4
            self.regs[9] as usize, // $a5
        ]
    }

    #[inline]
    fn ret(&self) -> usize {
        self.regs[4] as usize // $a0
    }

    #[inline]
    fn set_ret(&mut self, val: usize) {
        self.regs[4] = val as u64;
    }

    #[inline]
    fn ip(&self) -> usize {
        self.era as usize
    }

    #[inline]
    fn set_ip(&mut self, ip: usize) {
        self.era = ip as u64;
    }

    #[inline]
    fn sp(&self) -> usize {
        self.regs[3] as usize // $sp
    }

    #[inline]
    fn set_sp(&mut self, sp: usize) {
        self.regs[3] = sp as u64;
    }

    #[inline]
    fn tls(&self) -> usize {
        self.regs[2] as usize // $tp
    }

    #[inline]
    fn set_tls(&mut self, tls: usize) {
        self.regs[2] = tls as u64;
    }

    #[inline]
    fn flags(&self) -> usize {
        self.prmd as usize
    }

    #[inline]
    fn set_flags(&mut self, flags: usize) {
        self.prmd = flags as u64;
    }

    #[inline]
    fn is_user(&self) -> bool {
        (self.prmd & PRMD_PPLV_MASK) != 0
    }

    #[inline]
    fn reset_for_exec(&mut self, entry: usize, sp: usize, tls: usize) {
        let pgdl = self.pgdl;
        *self = Self::new_user(entry as u64, sp as u64, pgdl);
        self.set_tls(tls);
    }

    #[inline]
    fn as_any_mut(&mut self) -> Option<&mut dyn core::any::Any> {
        Some(self)
    }
}

// ---------------------------------------------------------------------------
// Kernel Task Context (`switch_context`)
// ---------------------------------------------------------------------------

/// Callee-saved kernel context swapped by [`switch_context`].
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default)]
pub struct TaskContext {
    pub ra: u64,      // +0
    pub tp: u64,      // +8
    pub sp: u64,      // +16
    pub fp: u64,      // +24 ($r22)
    pub s: [u64; 9],  // +32..+104 ($s0..$s8 = $r23..$r31)
    pub pgdl: u64,    // +104
    pub prmd: u64,    // +112
    pub _pad: u64,    // +120
}

const _: () = assert!(core::mem::size_of::<TaskContext>() == 128);
const _: () = assert!(core::mem::offset_of!(TaskContext, ra) == 0);
const _: () = assert!(core::mem::offset_of!(TaskContext, tp) == 8);
const _: () = assert!(core::mem::offset_of!(TaskContext, sp) == 16);
const _: () = assert!(core::mem::offset_of!(TaskContext, fp) == 24);
const _: () = assert!(core::mem::offset_of!(TaskContext, s) == 32);
const _: () = assert!(core::mem::offset_of!(TaskContext, pgdl) == 104);
const _: () = assert!(core::mem::offset_of!(TaskContext, prmd) == 112);

impl TaskContext {
    /// Prepare a new kernel thread context starting at `entry` with stack `kstack_top`.
    pub const fn new(entry: u64, kstack_top: u64, pgdl: u64) -> Self {
        Self {
            ra: entry,
            tp: 0,
            sp: kstack_top,
            fp: 0,
            s: [0; 9],
            pgdl,
            prmd: 0,
            _pad: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Exception Table (`__ex_table`) Safe Usercopy
// ---------------------------------------------------------------------------

/// One entry inside `.ex_table` mapping a faulting usercopy instruction to its fixup PC.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ExTableEntry {
    pub insn_addr: u64,
    pub fixup_addr: u64,
}

/// Pure lookup helper for searching an exception table slice by faulting PC.
pub fn find_ex_table_fixup(entries: &[ExTableEntry], fault_pc: u64) -> Option<u64> {
    for entry in entries {
        if entry.insn_addr == fault_pc {
            return Some(entry.fixup_addr);
        }
    }
    None
}

/// Validate that a user-space byte slice `[va, va + len)` lies completely below [`USER_VA_END`].
#[inline]
pub const fn is_valid_user_range(va: VirtAddr, len: usize) -> bool {
    let start = va.as_u64();
    if start >= USER_VA_END {
        return false;
    }
    match start.checked_add(len as u64) {
        Some(end) => end <= USER_VA_END,
        None => false,
    }
}

#[cfg(all(target_arch = "loongarch64", target_os = "none"))]
fn lookup_kernel_ex_table(fault_pc: u64) -> Option<u64> {
    extern "C" {
        static __ex_table_start: ExTableEntry;
        static __ex_table_end: ExTableEntry;
    }
    let start = core::ptr::addr_of!(__ex_table_start) as usize;
    let end = core::ptr::addr_of!(__ex_table_end) as usize;
    if end <= start {
        return None;
    }
    let count = (end - start) / core::mem::size_of::<ExTableEntry>();
    // SAFETY: `__ex_table_start..__ex_table_end` is a read-only linker-emitted table in `.rodata`.
    let entries = unsafe { core::slice::from_raw_parts(start as *const ExTableEntry, count) };
    find_ex_table_fixup(entries, fault_pc)
}

#[cfg(not(all(target_arch = "loongarch64", target_os = "none")))]
fn lookup_kernel_ex_table(_fault_pc: u64) -> Option<u64> {
    None
}

/// Safely copy bytes from user virtual address `user_src` into kernel buffer `dst`.
///
/// Uses `.ex_table` fault fixups so unmapped or protected user addresses return
/// `Err(Errno::EFAULT)` instead of crashing the kernel.
pub fn usercopy_from(dst: &mut [u8], user_src: VirtAddr) -> SysResult<usize> {
    let len = dst.len();
    if len == 0 {
        return Ok(0);
    }
    if !is_valid_user_range(user_src, len) {
        return Err(Errno::EFAULT);
    }

    #[cfg(all(target_arch = "loongarch64", target_os = "none"))]
    {
        extern "C" {
            fn loongarch64_usercopy_from_asm(dst: *mut u8, src: u64, len: usize) -> usize;
        }
        let rem = unsafe { loongarch64_usercopy_from_asm(dst.as_mut_ptr(), user_src.as_u64(), len) };
        if rem == 0 {
            Ok(len)
        } else {
            Err(Errno::EFAULT)
        }
    }
    #[cfg(not(all(target_arch = "loongarch64", target_os = "none")))]
    {
        let _ = dst;
        Err(Errno::EFAULT)
    }
}

/// Safely copy bytes from kernel buffer `src` to user virtual address `user_dst`.
///
/// Uses `.ex_table` fault fixups so unmapped or read-only user addresses return
/// `Err(Errno::EFAULT)` instead of crashing the kernel.
pub fn usercopy_to(user_dst: VirtAddr, src: &[u8]) -> SysResult<usize> {
    let len = src.len();
    if len == 0 {
        return Ok(0);
    }
    if !is_valid_user_range(user_dst, len) {
        return Err(Errno::EFAULT);
    }

    #[cfg(all(target_arch = "loongarch64", target_os = "none"))]
    {
        extern "C" {
            fn loongarch64_usercopy_to_asm(dst: u64, src: *const u8, len: usize) -> usize;
        }
        let rem = unsafe { loongarch64_usercopy_to_asm(user_dst.as_u64(), src.as_ptr(), len) };
        if rem == 0 {
            Ok(len)
        } else {
            Err(Errno::EFAULT)
        }
    }
    #[cfg(not(all(target_arch = "loongarch64", target_os = "none")))]
    {
        let _ = src;
        Err(Errno::EFAULT)
    }
}

// ---------------------------------------------------------------------------
// Linux LoongArch64 Signal Frame & `rt_sigreturn` ABI Helpers
// ---------------------------------------------------------------------------

/// `LSX_CTX_MAGIC` matching Linux `arch/loongarch/include/uapi/asm/sigcontext.h`.
pub const LSX_CTX_MAGIC: u32 = 0x5358_0001;
/// LoongArch64 `rt_sigreturn` syscall number (asm-generic).
pub const NR_RT_SIGRETURN: u32 = 139;

/// Two-instruction LoongArch64 `rt_sigreturn` trampoline:
/// - `0x02822c0b`: `addi.w $a7, $zero, 139`
/// - `0x002b0000`: `syscall 0`
pub const SIGRETURN_TRAMPOLINE: [u32; 2] = [0x0282_2C0B, 0x002B_0000];

// Standard Linux `siginfo_t.si_code` values (uapi/asm-generic/siginfo.h).
pub const SI_USER: i32 = 0;
pub const SI_KERNEL: i32 = 0x80;
pub const SI_TKILL: i32 = -6;
pub const SEGV_MAPERR: i32 = 1;
pub const SEGV_ACCERR: i32 = 2;
pub const BUS_ADRALN: i32 = 1;
pub const ILL_ILLOPC: i32 = 1;
pub const ILL_PRVOPC: i32 = 5;
pub const TRAP_BRKPT: i32 = 1;
pub const FPE_FLTINV: i32 = 7;

/// Return `true` if `sig` is a synchronous hardware-fault signal whose `siginfo_t`
/// carries `_sifields._sigfault.si_addr` at byte offset 16.
#[inline]
pub const fn is_fault_signal(sig_num: u32) -> bool {
    matches!(
        sig_num,
        sig::SIGILL | sig::SIGTRAP | sig::SIGBUS | sig::SIGFPE | sig::SIGSEGV
    )
}

/// Linux 64-bit `siginfo_t` (128 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct RtSigInfo {
    pub si_signo: i32,
    pub si_errno: i32,
    pub si_code: i32,
    pub _pad: i32,
    pub _sifields: [i32; 28],
}

impl RtSigInfo {
    /// Construct a Linux 64-bit `siginfo_t` populated for either a synchronous fault
    /// (`si_addr` at byte offset +16) or a user/directed signal (`si_pid` at +16, `si_uid` at +20).
    pub const fn from_signal(
        sig_num: u32,
        si_code: i32,
        si_addr: u64,
        si_pid: i32,
        si_uid: u32,
    ) -> Self {
        let mut info = Self {
            si_signo: sig_num as i32,
            si_errno: 0,
            si_code,
            _pad: 0,
            _sifields: [0; 28],
        };
        if is_fault_signal(sig_num) && (si_code > 0 || si_addr != 0) {
            info._sifields[0] = (si_addr as u32) as i32;
            info._sifields[1] = ((si_addr >> 32) as u32) as i32;
        } else {
            info._sifields[0] = si_pid;
            info._sifields[1] = si_uid as i32;
        }
        info
    }

    /// Construct a fault `siginfo_t` with `si_signo`, `si_code`, and 64-bit `si_addr`.
    #[inline]
    pub const fn with_fault(sig_num: u32, si_code: i32, si_addr: u64) -> Self {
        Self::from_signal(sig_num, si_code, si_addr, 0, 0)
    }

    /// Extract the 64-bit `_sifields._sigfault.si_addr` pointer (little-endian at offset +16).
    #[inline]
    pub const fn si_addr(&self) -> u64 {
        ((self._sifields[0] as u32) as u64) | (((self._sifields[1] as u32) as u64) << 32)
    }

    /// Extract `_sifields._kill.si_pid` (at offset +16).
    #[inline]
    pub const fn si_pid(&self) -> i32 {
        self._sifields[0]
    }

    /// Extract `_sifields._kill.si_uid` (at offset +20).
    #[inline]
    pub const fn si_uid(&self) -> u32 {
        self._sifields[1] as u32
    }
}

impl Default for RtSigInfo {
    fn default() -> Self {
        Self {
            si_signo: 0,
            si_errno: 0,
            si_code: 0,
            _pad: 0,
            _sifields: [0; 28],
        }
    }
}

/// Linux `stack_t` (24 bytes on 64-bit LoongArch).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct SigAltStack {
    pub ss_sp: u64,
    pub ss_flags: i32,
    pub _pad: i32,
    pub ss_size: u64,
}

/// Linux LoongArch64 `struct sigcontext` (`mcontext_t`, 272 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct SigContext {
    pub sc_pc: u64,
    pub sc_regs: [u64; 32],
    pub sc_flags: u32,
    pub _pad: u32,
}

impl Default for SigContext {
    fn default() -> Self {
        Self {
            sc_pc: 0,
            sc_regs: [0; 32],
            sc_flags: 0,
            _pad: 0,
        }
    }
}

/// Linux LoongArch64 `struct ucontext` (`uc_mcontext` at exact offset 176).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct UContext {
    pub uc_flags: u64,
    pub uc_link: u64,
    pub uc_stack: SigAltStack,
    pub uc_sigmask: u64,
    pub uc_sigmask_pad: [u64; 15],
    pub uc_pad: u64,
    pub uc_mcontext: SigContext,
}

impl Default for UContext {
    fn default() -> Self {
        Self {
            uc_flags: 0,
            uc_link: 0,
            uc_stack: SigAltStack::default(),
            uc_sigmask: 0,
            uc_sigmask_pad: [0; 15],
            uc_pad: 0,
            uc_mcontext: SigContext::default(),
        }
    }
}

/// Extension context header (`struct sctx_info`, 16 bytes).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default)]
pub struct SctxInfo {
    pub magic: u32,
    pub size: u32,
    pub padding: u64,
}

/// 128-bit LSX extension context (`struct lsx_context`, 528 bytes).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct LsxContext {
    pub regs: [[u64; 2]; 32],
    pub fcc: u64,
    pub fcsr: u32,
    pub reserved: u32,
}

impl Default for LsxContext {
    fn default() -> Self {
        Self {
            regs: [[0; 2]; 32],
            fcc: 0,
            fcsr: 0,
            reserved: 0,
        }
    }
}

/// Signal frame extension chain placed directly after `uc.uc_mcontext` (`sc_extcontext`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default)]
pub struct SigFrameExt {
    pub lsx_head: SctxInfo,
    pub lsx: LsxContext,
    pub end: SctxInfo,
}

/// Complete Linux LoongArch64 RT signal frame pushed onto the user stack.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct RtSigFrame {
    pub flag: u64,
    pub _pad0: u64,
    pub uc: UContext,
    pub ext: SigFrameExt,
    pub info: RtSigInfo,
    pub tramp: [u32; 2],
    pub _pad1: u64,
}

const _: () = assert!(core::mem::size_of::<RtSigInfo>() == 128);
const _: () = assert!(core::mem::offset_of!(RtSigInfo, _sifields) == 16);
const _: () = assert!(core::mem::size_of::<SigContext>() == 272);
const _: () = assert!(core::mem::offset_of!(UContext, uc_mcontext) == 176);
const _: () = assert!(core::mem::size_of::<RtSigFrame>() == 1168);
const _: () = assert!(
    core::mem::offset_of!(RtSigFrame, ext)
        == core::mem::offset_of!(RtSigFrame, uc)
            + core::mem::offset_of!(UContext, uc_mcontext)
            + core::mem::size_of::<SigContext>()
);

impl RtSigFrame {
    /// Populate an [`RtSigFrame`] from the interrupted [`LoongArchTrapFrame`] and explicit [`RtSigInfo`].
    pub fn from_trap_frame_with_info(
        frame: &LoongArchTrapFrame,
        old_mask: SignalSet,
        info: RtSigInfo,
    ) -> Self {
        let mut uc = UContext::default();
        uc.uc_sigmask = old_mask.bits();
        uc.uc_mcontext.sc_pc = frame.era;
        uc.uc_mcontext.sc_regs = frame.regs;
        uc.uc_mcontext.sc_flags = 1; // SC_USED_FP

        let ext = SigFrameExt {
            lsx_head: SctxInfo {
                magic: LSX_CTX_MAGIC,
                size: (core::mem::size_of::<SctxInfo>() + core::mem::size_of::<LsxContext>()) as u32,
                padding: 0,
            },
            lsx: LsxContext {
                regs: frame.vr,
                fcc: frame.fcc,
                fcsr: frame.fcsr as u32,
                reserved: 0,
            },
            end: SctxInfo::default(),
        };

        Self {
            flag: 0,
            _pad0: 0,
            uc,
            ext,
            info,
            tramp: SIGRETURN_TRAMPOLINE,
            _pad1: 0,
        }
    }

    /// Populate an [`RtSigFrame`] from the interrupted [`LoongArchTrapFrame`].
    pub fn from_trap_frame(frame: &LoongArchTrapFrame, sig_num: u32, old_mask: SignalSet) -> Self {
        let mut info = RtSigInfo::default();
        info.si_signo = sig_num as i32;
        Self::from_trap_frame_with_info(frame, old_mask, info)
    }

    /// Restore register and LSX state from this [`RtSigFrame`] back into `frame`.
    pub fn restore_into(&self, frame: &mut LoongArchTrapFrame) -> SignalSet {
        frame.regs = self.uc.uc_mcontext.sc_regs;
        frame.regs[0] = 0; // $zero is immutable
        frame.era = self.uc.uc_mcontext.sc_pc;
        frame.prmd = PRMD_USER_INITIAL; // Never allow userspace to escalate PLV

        if self.ext.lsx_head.magic == LSX_CTX_MAGIC
            && (self.ext.lsx_head.size as usize)
                >= core::mem::size_of::<SctxInfo>() + core::mem::size_of::<LsxContext>()
        {
            frame.vr = self.ext.lsx.regs;
            frame.fcc = self.ext.lsx.fcc;
            frame.fcsr = self.ext.lsx.fcsr as u64;
        }

        SignalSet(self.uc.uc_sigmask)
    }
}

/// Resolve [`RtSigInfo`] (`si_signo`, `si_code`, `si_addr` / `si_pid`, `si_uid`) for signal
/// delivery, preferring scheduler-recorded fault metadata (`SchedOps::take_fault_siginfo`) and
/// falling back to decoding the current trap frame's `(estat, badv, era)` when appropriate.
pub fn resolve_rt_siginfo(frame: &LoongArchTrapFrame, sig_num: u32) -> RtSigInfo {
    if let Some(sched) = KernelServices::sched() {
        if let Some((info_sig, si_code, si_addr, si_pid, si_uid)) = sched.take_fault_siginfo() {
            if info_sig == sig_num || info_sig == 0 {
                return RtSigInfo::from_signal(sig_num, si_code, si_addr, si_pid, si_uid);
            }
        }
    }

    if is_fault_signal(sig_num) {
        let ecode = ((frame.estat >> 16) & 0x3F) as u32;
        if ecode != ECODE_INT && ecode != ECODE_SYS {
            let (decoded_sig, si_code, si_addr) =
                decode_user_fault_siginfo(ecode, frame.badv, frame.era, None);
            if decoded_sig == sig_num {
                return RtSigInfo::with_fault(sig_num, si_code, si_addr);
            }
        }
    }

    let (pid, uid) = KernelServices::sched()
        .map(|s| (s.current_pid(), s.current_uid()))
        .unwrap_or((0, 0));
    RtSigInfo::from_signal(sig_num, SI_USER, 0, pid, uid)
}

/// Push a Linux LoongArch64 [`RtSigFrame`] with explicit [`RtSigInfo`] onto the user stack
/// and redirect `frame` to invoke `action.handler(sig, &info, &uc)`.
pub fn setup_rt_sigframe_with_info(
    frame: &mut LoongArchTrapFrame,
    sig_num: u32,
    action: &SigAction,
    old_mask: SignalSet,
    alt_stack_top: Option<VirtAddr>,
    vdso_sigreturn_va: Option<VirtAddr>,
    mut info: RtSigInfo,
) -> SysResult<VirtAddr> {
    if info.si_signo == 0 {
        info.si_signo = sig_num as i32;
    }
    let base_sp = alt_stack_top.map(|v| v.as_u64()).unwrap_or(frame.regs[3]);
    let frame_size = core::mem::size_of::<RtSigFrame>() as u64;
    let sp = base_sp.checked_sub(frame_size).ok_or(Errno::EFAULT)? & !0xFu64;
    let frame_va = VirtAddr::new(sp);

    let sigframe = RtSigFrame::from_trap_frame_with_info(frame, old_mask, info);
    let bytes = unsafe {
        core::slice::from_raw_parts(
            &sigframe as *const RtSigFrame as *const u8,
            core::mem::size_of::<RtSigFrame>(),
        )
    };
    usercopy_to(frame_va, bytes)?;

    let info_va = sp + core::mem::offset_of!(RtSigFrame, info) as u64;
    let uc_va = sp + core::mem::offset_of!(RtSigFrame, uc) as u64;
    let tramp_va = sp + core::mem::offset_of!(RtSigFrame, tramp) as u64;

    let restorer = if (action.flags & SA_RESTORER) != 0 && action.restorer != 0 {
        action.restorer as u64
    } else if let Some(vdso_ret) = vdso_sigreturn_va {
        vdso_ret.as_u64()
    } else {
        tramp_va
    };

    frame.regs[1] = restorer; // $ra -> rt_sigreturn trampoline
    frame.regs[3] = sp; // $sp -> RtSigFrame
    frame.regs[4] = sig_num as u64; // $a0 = sig
    frame.regs[5] = info_va; // $a1 = siginfo_t *
    frame.regs[6] = uc_va; // $a2 = ucontext_t *
    frame.era = action.handler as u64;
    frame.prmd = PRMD_USER_INITIAL;
    Ok(frame_va)
}

/// Push a Linux LoongArch64 [`RtSigFrame`] onto the user stack and redirect `frame`
/// to invoke `action.handler(sig, &info, &uc)` with populated `siginfo_t`.
pub fn setup_rt_sigframe(
    frame: &mut LoongArchTrapFrame,
    sig_num: u32,
    action: &SigAction,
    old_mask: SignalSet,
    alt_stack_top: Option<VirtAddr>,
    vdso_sigreturn_va: Option<VirtAddr>,
) -> SysResult<VirtAddr> {
    let info = resolve_rt_siginfo(frame, sig_num);
    setup_rt_sigframe_with_info(
        frame,
        sig_num,
        action,
        old_mask,
        alt_stack_top,
        vdso_sigreturn_va,
        info,
    )
}

/// Restore user context from the [`RtSigFrame`] at current user `$sp` (`rt_sigreturn`).
pub fn restore_rt_sigframe(frame: &mut LoongArchTrapFrame) -> SysResult<SignalSet> {
    let frame_va = VirtAddr::new(frame.regs[3]);
    let mut sigframe = RtSigFrame::from_trap_frame(frame, 0, SignalSet::EMPTY);
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(
            &mut sigframe as *mut RtSigFrame as *mut u8,
            core::mem::size_of::<RtSigFrame>(),
        )
    };
    usercopy_from(bytes, frame_va)?;
    Ok(sigframe.restore_into(frame))
}

// ---------------------------------------------------------------------------
// Rust Trap Dispatcher (called from `trap_entry_la64`)
// ---------------------------------------------------------------------------

/// Classify LoongArch64 page-fault `Ecode` into a portable [`PageFaultInfo`].
pub fn decode_page_fault(ecode: u32, badv: u64, is_user: bool) -> Option<PageFaultInfo> {
    match ecode {
        ECODE_PIL => Some(PageFaultInfo {
            fault_addr: VirtAddr::new(badv),
            is_write: false,
            is_exec: false,
            is_user,
            is_present: false,
        }),
        ECODE_PIS => Some(PageFaultInfo {
            fault_addr: VirtAddr::new(badv),
            is_write: true,
            is_exec: false,
            is_user,
            is_present: false,
        }),
        ECODE_PIF => Some(PageFaultInfo {
            fault_addr: VirtAddr::new(badv),
            is_write: false,
            is_exec: true,
            is_user,
            is_present: false,
        }),
        ECODE_PME => Some(PageFaultInfo {
            fault_addr: VirtAddr::new(badv),
            is_write: true,
            is_exec: false,
            is_user,
            is_present: true,
        }),
        ECODE_PNR => Some(PageFaultInfo {
            fault_addr: VirtAddr::new(badv),
            is_write: false,
            is_exec: false,
            is_user,
            is_present: true,
        }),
        ECODE_PNX => Some(PageFaultInfo {
            fault_addr: VirtAddr::new(badv),
            is_write: false,
            is_exec: true,
            is_user,
            is_present: true,
        }),
        ECODE_PPI => Some(PageFaultInfo {
            fault_addr: VirtAddr::new(badv),
            is_write: false,
            is_exec: false,
            is_user,
            is_present: true,
        }),
        _ => None,
    }
}

/// Classify a synchronous LoongArch64 user exception into `(sig, si_code, si_addr)`.
///
/// Honors `pf_err == Some(Errno::EACCES)` so permission faults on `PROT_NONE` or read-only
/// VMAs report `SEGV_ACCERR` even when the underlying hardware exception is `PIL`/`PIS`/`PIF`.
pub const fn decode_user_fault_siginfo(
    ecode: u32,
    badv: u64,
    era: u64,
    pf_err: Option<Errno>,
) -> (u32, i32, u64) {
    match ecode {
        ECODE_PIL | ECODE_PIS | ECODE_PIF => {
            let code = match pf_err {
                Some(Errno::EACCES) => SEGV_ACCERR,
                _ => SEGV_MAPERR,
            };
            (sig::SIGSEGV, code, badv)
        }
        ECODE_PME | ECODE_PNR | ECODE_PNX | ECODE_PPI => (sig::SIGSEGV, SEGV_ACCERR, badv),
        ECODE_ADE => (sig::SIGSEGV, SEGV_MAPERR, badv),
        ECODE_ALE => (sig::SIGBUS, BUS_ADRALN, badv),
        ECODE_BRK => (sig::SIGTRAP, TRAP_BRKPT, era),
        ECODE_INE => (sig::SIGILL, ILL_ILLOPC, era),
        ECODE_IPE => (sig::SIGILL, ILL_PRVOPC, era),
        ECODE_FPE => (sig::SIGFPE, FPE_FLTINV, era),
        _ => (sig::SIGSEGV, SEGV_MAPERR, badv),
    }
}

/// Primary Rust exception & interrupt dispatcher invoked by `trap_entry_la64`.
#[no_mangle]
pub extern "C" fn trap_handler_la64(frame: &mut LoongArchTrapFrame) {
    let fatal_user_sig = trap_dispatch_inner(frame);

    // On every return to user mode (syscalls, timer/external IRQs, faults, exceptions),
    // service deferred net/driver polls & reschedule IPIs (unless delivering a synchronous
    // fatal user fault signal, so the faulting thread handles/exits immediately), then invoke
    // `KernelServices::on_user_return` and mask local interrupts before `ertn`.
    if frame.is_user() {
        if (frame.prmd & PRMD_PIE) != 0 {
            csr::irq_enable();
        }
        let pre_era = frame.era;
        if fatal_user_sig.is_none() {
            if KernelServices::has_pending_deferred_polls() {
                KernelServices::service_deferred_polls();
            }
            if crate::smp::take_need_resched() {
                if let Some(sched) = KernelServices::sched() {
                    sched.yield_now();
                }
            }
        }
        KernelServices::on_user_return(frame);
        if let Some(sig_num) = fatal_user_sig {
            // If neither a user signal handler (redirecting `frame.era`) nor the
            // user-return hook terminated the task, terminate now to avoid re-fault livelock.
            if frame.era == pre_era {
                if let Some(sched) = KernelServices::sched() {
                    KernelServices::on_process_exit(sched.current_pid());
                    sched.exit_group(128 + sig_num as i32);
                }
            }
        }
        let _ = csr::irq_save_disable();
    }
}

/// Dispatch the current trap; returns `Some(sig)` if an unhandled user fault requires
/// signal delivery or termination before returning to user mode.
fn trap_dispatch_inner(frame: &mut LoongArchTrapFrame) -> Option<u32> {
    let estat = frame.estat;
    let ecode = ((estat >> 16) & 0x3F) as u32;
    let from_user = frame.is_user();

    if ecode == ECODE_INT {
        // Only dispatch interrupt lines enabled in ECFG.LIE.
        let ecfg = csr::read_ecfg();
        let mut pending = estat & ecfg & ECFG_LIE_MASK;
        let cpu = crate::smp::cpu_id();
        while pending != 0 {
            let irq = pending.trailing_zeros();
            pending &= pending - 1;
            match irq {
                IRQ_IPI => crate::smp::handle_ipi(),
                IRQ_TI => crate::irq::handle_timer_irq(cpu),
                IRQ_HWI0 | IRQ_HWI1 => crate::irq::handle_external_irq(),
                _ => {}
            }
        }
        return None;
    }

    // SYSCALL 0 from user mode: advance ERA past the 4-byte `syscall` instruction,
    // re-enable local interrupts for blocking syscalls (read/futex/wait4/nanosleep),
    // and mask interrupts again before returning to `loongarch64_trap_return`.
    if ecode == ECODE_SYS && from_user {
        frame.era = frame.era.wrapping_add(4);
        if (frame.prmd & PRMD_PIE) != 0 {
            csr::irq_enable();
        }
        KernelServices::dispatch_syscall(frame);
        let _ = csr::irq_save_disable();
        return None;
    }

    // Page faults (PIL/PIS/PIF/PME/PNR/PNX/PPI).
    if let Some(pf) = decode_page_fault(ecode, frame.badv, from_user) {
        let kernel_ex_fixup = if !from_user {
            lookup_kernel_ex_table(frame.era)
        } else {
            None
        };
        // Only dispatch kernel-mode faults to `r20-mm` if the faulting instruction is
        // a registered `.ex_table` usercopy accessing a valid user VA.
        let can_dispatch = from_user || (kernel_ex_fixup.is_some() && frame.badv < USER_VA_END);
        let mut pf_err: Option<Errno> = None;
        if can_dispatch {
            let enable_irqs = (frame.prmd & PRMD_PIE) != 0;
            if enable_irqs {
                csr::irq_enable();
            }
            let pf_res = KernelServices::dispatch_page_fault(pf);
            let _ = csr::irq_save_disable();
            match pf_res {
                Ok(()) => {
                    // Evict any stale 4 KiB V=0 or D=0 TLB entry at `badv` (essential when
                    // `r20-mm` resolves a demand fault via a 2 MiB THP mapping).
                    crate::mm::flush_tlb_local_page(VirtAddr::new(frame.badv));
                    return None;
                }
                Err(e) => {
                    pf_err = Some(e);
                }
            }
        }
        if let Some(fixup) = kernel_ex_fixup {
            frame.era = fixup;
            return None;
        }
        if from_user {
            let (sig_num, si_code, si_addr) =
                decode_user_fault_siginfo(ecode, frame.badv, frame.era, pf_err);
            if let Some(sched) = KernelServices::sched() {
                let _ = sched.send_signal_tid_info(
                    sched.current_tid(),
                    sig_num,
                    si_code,
                    si_addr,
                );
                return Some(sig_num);
            }
        }
    }

    // Address / alignment errors during kernel usercopy may also recover via `.ex_table`.
    if !from_user && (ecode == ECODE_ADE || ecode == ECODE_ALE) {
        if let Some(fixup) = lookup_kernel_ex_table(frame.era) {
            frame.era = fixup;
            return None;
        }
    }

    if from_user {
        if let Some(sched) = KernelServices::sched() {
            let (sig_num, si_code, si_addr) =
                decode_user_fault_siginfo(ecode, frame.badv, frame.era, None);
            let _ = sched.send_signal_tid_info(sched.current_tid(), sig_num, si_code, si_addr);
            return Some(sig_num);
        }
    }

    panic!(
        "Unhandled LoongArch64 trap: ecode={:#x} estat={:#018x} era={:#018x} badv={:#018x} prmd={:#x}",
        ecode, frame.estat, frame.era, frame.badv, frame.prmd
    );
}

// ---------------------------------------------------------------------------
// Safe Rust wrappers for `switch_context` and `enter_user`
// ---------------------------------------------------------------------------

/// Switch kernel execution context from `prev` to `next`, updating `PGDL` + TLB when needed.
///
/// # Safety
/// Both `prev` and `next` must point to valid [`TaskContext`] structures, and `next`
/// must have a valid kernel stack and return address.
#[inline]
pub unsafe fn switch_context(prev: *mut TaskContext, next: *const TaskContext) {
    #[cfg(all(target_arch = "loongarch64", target_os = "none"))]
    {
        extern "C" {
            fn loongarch64_switch_context_asm(prev: *mut TaskContext, next: *const TaskContext);
        }
        loongarch64_switch_context_asm(prev, next);
    }
    #[cfg(not(all(target_arch = "loongarch64", target_os = "none")))]
    {
        let _ = (prev, next);
    }
}

/// Enter user mode (`PLV3`) directly from portable [`TrapRegs`] and target `pgdl`.
///
/// # Safety
/// `regs.ip` and `regs.sp` must point to valid user mappings in `pgdl`, and `kstack_top`
/// must be a 16-byte-aligned top of a valid kernel stack.
pub unsafe fn enter_user_regs(regs: &TrapRegs, pgdl: PhysAddr, kstack_top: VirtAddr) -> ! {
    let mut frame = LoongArchTrapFrame::new_user(
        regs.ip as u64,
        regs.sp as u64,
        pgdl.as_u64(),
    );
    frame.regs[2] = regs.tls as u64; // $tp
    frame.regs[4] = if regs.ret != 0 {
        regs.ret as u64
    } else {
        regs.args[0] as u64
    }; // $a0 (return value or arg0)
    frame.regs[5] = regs.args[1] as u64;
    frame.regs[6] = regs.args[2] as u64;
    frame.regs[7] = regs.args[3] as u64;
    frame.regs[8] = regs.args[4] as u64;
    frame.regs[9] = regs.args[5] as u64;
    frame.regs[11] = regs.syscall_nr as u64;
    enter_user(&frame, kstack_top)
}

/// Enter user mode (`PLV3`) via `ERTN` by restoring `frame` and installing `kstack_top`
/// into `PerCpuData.kernel_sp` (`CSR_SAVE0`) for the next user trap.
///
/// # Safety
/// `frame` must describe a valid user-mode state (`PRMD.PPLV == 3`) and `kstack_top`
/// must be a 16-byte-aligned top of a valid kernel stack.
pub unsafe fn enter_user(frame: &LoongArchTrapFrame, kstack_top: VirtAddr) -> ! {
    // Mask interrupts before mutating PerCpuData.kernel_sp and entering ERTN restore path.
    let _ = csr::irq_save_disable();
    crate::smp::set_kernel_sp(kstack_top.as_u64());
    #[cfg(all(target_arch = "loongarch64", target_os = "none"))]
    {
        extern "C" {
            fn loongarch64_enter_user_asm(frame: *const LoongArchTrapFrame) -> !;
        }
        loongarch64_enter_user_asm(frame as *const LoongArchTrapFrame)
    }
    #[cfg(not(all(target_arch = "loongarch64", target_os = "none")))]
    {
        let _ = frame;
        loop {
            core::hint::spin_loop();
        }
    }
}

// ---------------------------------------------------------------------------
// LoongArch64 Trap Entry, Context Switch, Enter-User, and Usercopy Assembly
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "loongarch64", target_os = "none"))]
core::arch::global_asm!(
    r#"
    // Raw 128-bit LSX vector save/restore macros (work without requiring -mattr=+lsx):
    //   vst $vr_d, $sp, off  = 0x2c400060 | (off << 10) | d
    //   vld $vr_d, $sp, off  = 0x2c000060 | (off << 10) | d
    .macro LA_VST reg, off
        .word (0x2c400060 | ((\off) << 10) | (\reg))
    .endm

    .macro LA_VLD reg, off
        .word (0x2c000060 | ((\off) << 10) | (\reg))
    .endm

    // -----------------------------------------------------------------------
    // CSR_EENTRY vector (4 KiB aligned in .text.trap_entry)
    //   CSR_SAVE0 (0x30) = &PerCpuData (offset 0 = kernel_sp)
    //   CSR_SAVE2 (0x32) = temporary $t0 scratch
    //   CSR_SAVE3 (0x33) = temporary user $sp scratch
    // -----------------------------------------------------------------------
    .section .text.trap_entry, "ax"
    .globl trap_entry_la64
    .p2align 12
trap_entry_la64:
    csrwr   $t0, 0x32              // SAVE2 = original $t0
    csrrd   $t0, 0x1               // PRMD
    andi    $t0, $t0, 0x3          // PRMD.PPLV
    beqz    $t0, .Ltrap_from_kernel
    b       .Ltrap_from_user

    .section .text
    .p2align 4
.Ltrap_from_user:
    csrwr   $sp, 0x33              // SAVE3 = user $sp
    csrrd   $sp, 0x30              // $sp = &PerCpuData
    ld.d    $sp, $sp, 0            // $sp = PerCpuData.kernel_sp
    addi.d  $sp, $sp, -832
    csrrd   $t0, 0x33              // $t0 = user $sp
    st.d    $t0, $sp, 24           // regs[3] = user $sp
    b       .Ltrap_save_common

    .p2align 4
.Ltrap_from_kernel:
    addi.d  $sp, $sp, -832
    addi.d  $t0, $sp, 832          // original kernel $sp
    st.d    $t0, $sp, 24           // regs[3] = kernel $sp

.Ltrap_save_common:
    st.d    $zero, $sp, 0          // regs[0] = 0
    st.d    $ra,   $sp, 8
    st.d    $tp,   $sp, 16
    // regs[3] ($sp) already saved above
    st.d    $a0,   $sp, 32
    st.d    $a1,   $sp, 40
    st.d    $a2,   $sp, 48
    st.d    $a3,   $sp, 56
    st.d    $a4,   $sp, 64
    st.d    $a5,   $sp, 72
    st.d    $a6,   $sp, 80
    st.d    $a7,   $sp, 88
    csrrd   $t0,   0x32            // original $t0 from SAVE2
    st.d    $t0,   $sp, 96
    st.d    $t1,   $sp, 104
    st.d    $t2,   $sp, 112
    st.d    $t3,   $sp, 120
    st.d    $t4,   $sp, 128
    st.d    $t5,   $sp, 136
    st.d    $t6,   $sp, 144
    st.d    $t7,   $sp, 152
    st.d    $t8,   $sp, 160
    st.d    $r21,  $sp, 168
    st.d    $fp,   $sp, 176
    st.d    $s0,   $sp, 184
    st.d    $s1,   $sp, 192
    st.d    $s2,   $sp, 200
    st.d    $s3,   $sp, 208
    st.d    $s4,   $sp, 216
    st.d    $s5,   $sp, 224
    st.d    $s6,   $sp, 232
    st.d    $s7,   $sp, 240
    st.d    $s8,   $sp, 248

    // Save CSRs: ERA, PRMD, BADV, ESTAT; leave `frame.pgdl = 0` so `loongarch64_trap_return`
    // preserves any new address space activated during `execve` or context switch.
    csrrd   $t0, 0x6
    st.d    $t0, $sp, 256          // era
    csrrd   $t0, 0x1
    st.d    $t0, $sp, 264          // prmd
    csrrd   $t0, 0x7
    st.d    $t0, $sp, 272          // badv
    csrrd   $t0, 0x5
    st.d    $t0, $sp, 280          // estat
    st.d    $zero, $sp, 288        // pgdl = 0 (preserve live CSR_PGDL unless explicitly set)
    st.d    $zero, $sp, 296        // _pad

    // Save 128-bit LSX registers $vr0..$vr31 (low 64 bits alias $f0..$f31)
    LA_VST 0,  304
    LA_VST 1,  320
    LA_VST 2,  336
    LA_VST 3,  352
    LA_VST 4,  368
    LA_VST 5,  384
    LA_VST 6,  400
    LA_VST 7,  416
    LA_VST 8,  432
    LA_VST 9,  448
    LA_VST 10, 464
    LA_VST 11, 480
    LA_VST 12, 496
    LA_VST 13, 512
    LA_VST 14, 528
    LA_VST 15, 544
    LA_VST 16, 560
    LA_VST 17, 576
    LA_VST 18, 592
    LA_VST 19, 608
    LA_VST 20, 624
    LA_VST 21, 640
    LA_VST 22, 656
    LA_VST 23, 672
    LA_VST 24, 688
    LA_VST 25, 704
    LA_VST 26, 720
    LA_VST 27, 736
    LA_VST 28, 752
    LA_VST 29, 768
    LA_VST 30, 784
    LA_VST 31, 800

    movfcsr2gr $t0, $fcsr0
    st.d    $t0, $sp, 816          // fcsr
    movcf2gr $t0, $fcc0
    movcf2gr $t1, $fcc1
    slli.d  $t1, $t1, 1
    or      $t0, $t0, $t1
    movcf2gr $t1, $fcc2
    slli.d  $t1, $t1, 2
    or      $t0, $t0, $t1
    movcf2gr $t1, $fcc3
    slli.d  $t1, $t1, 3
    or      $t0, $t0, $t1
    movcf2gr $t1, $fcc4
    slli.d  $t1, $t1, 4
    or      $t0, $t0, $t1
    movcf2gr $t1, $fcc5
    slli.d  $t1, $t1, 5
    or      $t0, $t0, $t1
    movcf2gr $t1, $fcc6
    slli.d  $t1, $t1, 6
    or      $t0, $t0, $t1
    movcf2gr $t1, $fcc7
    slli.d  $t1, $t1, 7
    or      $t0, $t0, $t1
    st.d    $t0, $sp, 824          // fcc

    // Call Rust trap handler: trap_handler_la64(frame: &mut LoongArchTrapFrame)
    move    $a0, $sp
    bl      trap_handler_la64

    // Fall through to restore & ERTN.
    .globl loongarch64_trap_return
loongarch64_trap_return:
    // Defensively mask CRMD.IE (bit 2) so restoring PerCpuData.kernel_sp / ERA / PRMD / ERTN
    // is atomic even if entered directly from a fork/clone trampoline.
    csrrd   $t0, 0x0
    li.d    $t1, -5
    and     $t0, $t0, $t1
    csrwr   $t0, 0x0

    // If returning to user mode (PRMD.PPLV != 0), record kernel stack top in PerCpuData.kernel_sp.
    ld.d    $t1, $sp, 264          // prmd
    andi    $t2, $t1, 0x3
    beqz    $t2, .Lrestore_pgdl
    addi.d  $t2, $sp, 832
    csrrd   $t3, 0x30              // &PerCpuData
    st.d    $t2, $t3, 0            // PerCpuData.kernel_sp = $sp + 832

.Lrestore_pgdl:
    ld.d    $t0, $sp, 288          // saved/updated pgdl
    beqz    $t0, .Lpgdl_unchanged
    csrrd   $t2, 0x19              // current PGDL
    beq     $t0, $t2, .Lpgdl_unchanged
    csrwr   $t0, 0x19
    invtlb  0x3, $zero, $zero
.Lpgdl_unchanged:
    ld.d    $t0, $sp, 256          // era
    csrwr   $t0, 0x6
    csrwr   $t1, 0x1               // prmd

    // Restore 128-bit LSX registers + FCSR + FCC0..7
    LA_VLD 0,  304
    LA_VLD 1,  320
    LA_VLD 2,  336
    LA_VLD 3,  352
    LA_VLD 4,  368
    LA_VLD 5,  384
    LA_VLD 6,  400
    LA_VLD 7,  416
    LA_VLD 8,  432
    LA_VLD 9,  448
    LA_VLD 10, 464
    LA_VLD 11, 480
    LA_VLD 12, 496
    LA_VLD 13, 512
    LA_VLD 14, 528
    LA_VLD 15, 544
    LA_VLD 16, 560
    LA_VLD 17, 576
    LA_VLD 18, 592
    LA_VLD 19, 608
    LA_VLD 20, 624
    LA_VLD 21, 640
    LA_VLD 22, 656
    LA_VLD 23, 672
    LA_VLD 24, 688
    LA_VLD 25, 704
    LA_VLD 26, 720
    LA_VLD 27, 736
    LA_VLD 28, 752
    LA_VLD 29, 768
    LA_VLD 30, 784
    LA_VLD 31, 800

    ld.d    $t0, $sp, 816
    movgr2fcsr $fcsr0, $t0
    ld.d    $t0, $sp, 824
    movgr2cf $fcc0, $t0
    srli.d  $t1, $t0, 1
    movgr2cf $fcc1, $t1
    srli.d  $t1, $t0, 2
    movgr2cf $fcc2, $t1
    srli.d  $t1, $t0, 3
    movgr2cf $fcc3, $t1
    srli.d  $t1, $t0, 4
    movgr2cf $fcc4, $t1
    srli.d  $t1, $t0, 5
    movgr2cf $fcc5, $t1
    srli.d  $t1, $t0, 6
    movgr2cf $fcc6, $t1
    srli.d  $t1, $t0, 7
    movgr2cf $fcc7, $t1

    // Restore GPRs ($sp last)
    ld.d    $ra,  $sp, 8
    ld.d    $tp,  $sp, 16
    ld.d    $a0,  $sp, 32
    ld.d    $a1,  $sp, 40
    ld.d    $a2,  $sp, 48
    ld.d    $a3,  $sp, 56
    ld.d    $a4,  $sp, 64
    ld.d    $a5,  $sp, 72
    ld.d    $a6,  $sp, 80
    ld.d    $a7,  $sp, 88
    ld.d    $t0,  $sp, 96
    ld.d    $t1,  $sp, 104
    ld.d    $t2,  $sp, 112
    ld.d    $t3,  $sp, 120
    ld.d    $t4,  $sp, 128
    ld.d    $t5,  $sp, 136
    ld.d    $t6,  $sp, 144
    ld.d    $t7,  $sp, 152
    ld.d    $t8,  $sp, 160
    ld.d    $r21, $sp, 168
    ld.d    $fp,  $sp, 176
    ld.d    $s0,  $sp, 184
    ld.d    $s1,  $sp, 192
    ld.d    $s2,  $sp, 200
    ld.d    $s3,  $sp, 208
    ld.d    $s4,  $sp, 216
    ld.d    $s5,  $sp, 224
    ld.d    $s6,  $sp, 232
    ld.d    $s7,  $sp, 240
    ld.d    $s8,  $sp, 248
    ld.d    $sp,  $sp, 24
    ertn

    // -----------------------------------------------------------------------
    // loongarch64_enter_user_asm(frame: *const LoongArchTrapFrame) -> !
    // PerCpuData.kernel_sp has already been set by caller; jump straight to
    // PGDL/CSR/register restore without overwriting PerCpuData.kernel_sp.
    // -----------------------------------------------------------------------
    .globl loongarch64_enter_user_asm
    .p2align 4
loongarch64_enter_user_asm:
    move    $sp, $a0
    ld.d    $t1, $sp, 264          // prmd
    b       .Lrestore_pgdl

    // -----------------------------------------------------------------------
    // loongarch64_switch_context_asm(prev: *mut TaskContext, next: *const TaskContext)
    // -----------------------------------------------------------------------
    .globl loongarch64_switch_context_asm
    .p2align 4
loongarch64_switch_context_asm:
    // Save callee-saved registers + PGDL + PRMD into *prev ($a0)
    st.d    $ra, $a0, 0
    st.d    $tp, $a0, 8
    st.d    $sp, $a0, 16
    st.d    $fp, $a0, 24
    st.d    $s0, $a0, 32
    st.d    $s1, $a0, 40
    st.d    $s2, $a0, 48
    st.d    $s3, $a0, 56
    st.d    $s4, $a0, 64
    st.d    $s5, $a0, 72
    st.d    $s6, $a0, 80
    st.d    $s7, $a0, 88
    st.d    $s8, $a0, 96
    csrrd   $t0, 0x19              // PGDL
    st.d    $t0, $a0, 104
    csrrd   $t1, 0x1               // PRMD
    st.d    $t1, $a0, 112

    // Restore callee-saved registers from *next ($a1)
    ld.d    $ra, $a1, 0
    ld.d    $tp, $a1, 8
    ld.d    $sp, $a1, 16
    ld.d    $fp, $a1, 24
    ld.d    $s0, $a1, 32
    ld.d    $s1, $a1, 40
    ld.d    $s2, $a1, 48
    ld.d    $s3, $a1, 56
    ld.d    $s4, $a1, 64
    ld.d    $s5, $a1, 72
    ld.d    $s6, $a1, 80
    ld.d    $s7, $a1, 88
    ld.d    $s8, $a1, 96

    // Switch PGDL if non-zero and different from current PGDL
    ld.d    $t0, $a1, 104
    beqz    $t0, .Lsw_pgdl_done
    csrrd   $t2, 0x19
    beq     $t0, $t2, .Lsw_pgdl_done
    csrwr   $t0, 0x19
    invtlb  0x3, $zero, $zero
.Lsw_pgdl_done:
    ld.d    $t1, $a1, 112
    csrwr   $t1, 0x1
    jirl    $zero, $ra, 0

    // -----------------------------------------------------------------------
    // Safe usercopy with .ex_table fault recovery
    //   usize loongarch64_usercopy_from_asm(dst: *mut u8, user_src: u64, len: usize)
    //   usize loongarch64_usercopy_to_asm(user_dst: u64, src: *const u8, len: usize)
    // Returns 0 on success, or remaining bytes (>0) if a user access faulted.
    // -----------------------------------------------------------------------
    .globl loongarch64_usercopy_from_asm
    .p2align 4
loongarch64_usercopy_from_asm:
    beqz    $a2, .Luc_ok
    // Fast 8-byte loop when both pointers are 8-byte aligned
    or      $t0, $a0, $a1
    andi    $t0, $t0, 7
    bnez    $t0, .Luc_from_byte
    li.d    $t1, 8
.Luc_from_qword:
    bltu    $a2, $t1, .Luc_from_byte
1:  ld.d    $t2, $a1, 0
    st.d    $t2, $a0, 0
    addi.d  $a0, $a0, 8
    addi.d  $a1, $a1, 8
    addi.d  $a2, $a2, -8
    bgeu    $a2, $t1, .Luc_from_qword
.Luc_from_byte:
    beqz    $a2, .Luc_ok
2:  ld.bu   $t2, $a1, 0
    st.b    $t2, $a0, 0
    addi.d  $a0, $a0, 1
    addi.d  $a1, $a1, 1
    addi.d  $a2, $a2, -1
    bnez    $a2, 2b
.Luc_ok:
    move    $a0, $zero
    jirl    $zero, $ra, 0

    .globl loongarch64_usercopy_to_asm
    .p2align 4
loongarch64_usercopy_to_asm:
    beqz    $a2, .Luc_ok
    or      $t0, $a0, $a1
    andi    $t0, $t0, 7
    bnez    $t0, .Luc_to_byte
    li.d    $t1, 8
.Luc_to_qword:
    bltu    $a2, $t1, .Luc_to_byte
    ld.d    $t2, $a1, 0
3:  st.d    $t2, $a0, 0
    addi.d  $a0, $a0, 8
    addi.d  $a1, $a1, 8
    addi.d  $a2, $a2, -8
    bgeu    $a2, $t1, .Luc_to_qword
.Luc_to_byte:
    beqz    $a2, .Luc_ok
4:  ld.bu   $t2, $a1, 0
5:  st.b    $t2, $a0, 0
    addi.d  $a0, $a0, 1
    addi.d  $a1, $a1, 1
    addi.d  $a2, $a2, -1
    bnez    $a2, 4b
    b       .Luc_ok

.Luc_fault:
    // Return non-zero remaining byte count in $a0
    move    $a0, $a2
    jirl    $zero, $ra, 0

    .section .ex_table, "a"
    .p2align 3
    .quad 1b, .Luc_fault
    .quad 2b, .Luc_fault
    .quad 3b, .Luc_fault
    .quad 5b, .Luc_fault
    .section .text
    "#
);
