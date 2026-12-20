//! Serial Console, POSIX TTY line discipline (canonical/raw/echo/Ctrl-C `SIGINT`),
//! and `/dev/ptmx` + `/dev/pts/N` pseudo-terminal (PTY) pairs implementing
//! `r20_core::dev_iface::CharDevice` and `r20_core::vfs_iface::FileOps`.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::mem::size_of;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};

use r20_core::dev_iface::CharDevice;
use r20_core::errno::{Errno, SysResult};
use r20_core::sched_iface::{sig, Pid};
use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, LockRank, PollEvents, RingBuf, WaitQueue};
use r20_core::vfs_iface::{makedev, FileMode, FileOps, KStat, OpenFlags};

use crate::usercopy::{read_user_struct, write_user_struct};

// ---------------------------------------------------------------------------
// Exact Linux kernel TTY ABI constants & structs (<asm-generic/termbits.h>)
// ---------------------------------------------------------------------------

pub const NCCS: usize = 19;

/// Control-character indices (`c_cc[...]`).
pub const VINTR: usize = 0;
pub const VQUIT: usize = 1;
pub const VERASE: usize = 2;
pub const VKILL: usize = 3;
pub const VEOF: usize = 4;
pub const VTIME: usize = 5;
pub const VMIN: usize = 6;
pub const VSWTC: usize = 7;
pub const VSTART: usize = 8;
pub const VSTOP: usize = 9;
pub const VSUSP: usize = 10;
pub const VEOL: usize = 11;

/// Input mode flags (`c_iflag`).
pub const IGNCR: u32 = 0o000_0200;
pub const INLCR: u32 = 0o000_0100;
pub const ICRNL: u32 = 0o000_0400;
pub const IXON: u32 = 0o000_2000;

/// Output mode flags (`c_oflag`).
pub const OPOST: u32 = 0o000_0001;
pub const ONLCR: u32 = 0o000_0004;

/// Control mode flags (`c_cflag`).
pub const B38400: u32 = 0o000_0017;
pub const CS8: u32 = 0o000_0060;
pub const CREAD: u32 = 0o000_0200;

/// Local mode flags (`c_lflag`).
pub const ISIG: u32 = 0o000_0001;
pub const ICANON: u32 = 0o000_0002;
pub const ECHO: u32 = 0o000_0010;
pub const ECHOE: u32 = 0o000_0020;
pub const ECHOK: u32 = 0o000_0040;
pub const NOFLSH: u32 = 0o000_0200;
pub const ECHOCTL: u32 = 0o000_1000;
pub const IEXTEN: u32 = 0o010_0000;

/// Standard Linux TTY & PTY ioctl request codes.
pub const TCGETS: usize = 0x5401;
pub const TCSETS: usize = 0x5402;
pub const TCSETSW: usize = 0x5403;
pub const TCSETSF: usize = 0x5404;
pub const TCFLSH: usize = 0x540B;
pub const TIOCSCTTY: usize = 0x540E;
pub const TIOCGPGRP: usize = 0x540F;
pub const TIOCSPGRP: usize = 0x5410;
pub const TIOCGWINSZ: usize = 0x5413;
pub const TIOCSWINSZ: usize = 0x5414;
pub const FIONREAD: usize = 0x541B;
pub const TIOCGSID: usize = 0x5429;
pub const TCGETS2: usize = 0x802C_542A;
pub const TCSETS2: usize = 0x402C_542B;
pub const TCSETSW2: usize = 0x402C_542C;
pub const TCSETSF2: usize = 0x402C_542D;
pub const TIOCGPTN: usize = 0x8004_5430;
pub const TIOCSPTLCK: usize = 0x4004_5431;
pub const TIOCGPTLCK: usize = 0x8004_5439;
pub const TIOCGPTPEER: usize = 0x5441;

/// `TCFLSH` queue selector arguments (`<asm-generic/termbits.h>`).
pub const TCIFLUSH: usize = 0;
pub const TCOFLUSH: usize = 1;
pub const TCIOFLUSH: usize = 2;

/// Exact Linux kernel `struct termios` (36 bytes, `NCCS = 19`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Termios {
    pub c_iflag: u32,
    pub c_oflag: u32,
    pub c_cflag: u32,
    pub c_lflag: u32,
    pub c_line: u8,
    pub c_cc: [u8; NCCS],
}

const _: () = assert!(size_of::<Termios>() == 36);

/// Exact Linux kernel `struct termios2` (44 bytes, `NCCS = 19`, arbitrary baud rates).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Termios2 {
    pub c_iflag: u32,
    pub c_oflag: u32,
    pub c_cflag: u32,
    pub c_lflag: u32,
    pub c_line: u8,
    pub c_cc: [u8; NCCS],
    pub c_ispeed: u32,
    pub c_ospeed: u32,
}

const _: () = assert!(size_of::<Termios2>() == 44);
const _: () = assert!(TCGETS2 == ((2usize << 30) | (size_of::<Termios2>() << 16) | 0x542A));
const _: () = assert!(TCSETS2 == ((1usize << 30) | (size_of::<Termios2>() << 16) | 0x542B));
const _: () = assert!(TCSETSW2 == ((1usize << 30) | (size_of::<Termios2>() << 16) | 0x542C));
const _: () = assert!(TCSETSF2 == ((1usize << 30) | (size_of::<Termios2>() << 16) | 0x542D));

impl Termios2 {
    #[inline]
    pub const fn from_termios(t: Termios, c_ispeed: u32, c_ospeed: u32) -> Self {
        Self {
            c_iflag: t.c_iflag,
            c_oflag: t.c_oflag,
            c_cflag: t.c_cflag,
            c_lflag: t.c_lflag,
            c_line: t.c_line,
            c_cc: t.c_cc,
            c_ispeed,
            c_ospeed,
        }
    }

    #[inline]
    pub const fn to_termios(self) -> Termios {
        Termios {
            c_iflag: self.c_iflag,
            c_oflag: self.c_oflag,
            c_cflag: self.c_cflag,
            c_lflag: self.c_lflag,
            c_line: self.c_line,
            c_cc: self.c_cc,
        }
    }
}

impl Default for Termios {
    fn default() -> Self {
        let mut c_cc = [0u8; NCCS];
        c_cc[VINTR] = 0x03; // Ctrl-C
        c_cc[VQUIT] = 0x1C; // Ctrl-\
        c_cc[VERASE] = 0x7F; // DEL
        c_cc[VKILL] = 0x15; // Ctrl-U
        c_cc[VEOF] = 0x04; // Ctrl-D
        c_cc[VTIME] = 0;
        c_cc[VMIN] = 1;
        c_cc[VSTART] = 0x11; // Ctrl-Q
        c_cc[VSTOP] = 0x13; // Ctrl-S
        c_cc[VSUSP] = 0x1A; // Ctrl-Z
        c_cc[VEOL] = 0;
        Self {
            c_iflag: ICRNL | IXON,
            c_oflag: OPOST | ONLCR,
            c_cflag: B38400 | CS8 | CREAD,
            c_lflag: ISIG | ICANON | ECHO | ECHOE | ECHOK | ECHOCTL | IEXTEN,
            c_line: 0,
            c_cc,
        }
    }
}

impl Termios {
    /// Convert this `Termios` to raw mode (`cfmakeraw`).
    pub fn make_raw(&mut self) {
        self.c_iflag &= !(IGNCR | INLCR | ICRNL | IXON);
        self.c_oflag &= !OPOST;
        self.c_lflag &= !(ECHO | ICANON | ISIG | IEXTEN);
        self.c_cc[VMIN] = 1;
        self.c_cc[VTIME] = 0;
    }

    #[inline]
    pub const fn is_canonical(&self) -> bool {
        (self.c_lflag & ICANON) != 0
    }

    #[inline]
    pub const fn is_echo(&self) -> bool {
        (self.c_lflag & ECHO) != 0
    }

    #[inline]
    pub const fn is_isig(&self) -> bool {
        (self.c_lflag & ISIG) != 0
    }
}

/// Exact Linux `struct winsize` (8 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Winsize {
    pub ws_row: u16,
    pub ws_col: u16,
    pub ws_xpixel: u16,
    pub ws_ypixel: u16,
}

const _: () = assert!(size_of::<Winsize>() == 8);

impl Default for Winsize {
    fn default() -> Self {
        Self {
            ws_row: 24,
            ws_col: 80,
            ws_xpixel: 0,
            ws_ypixel: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// POSIX TTY Line Discipline (N_TTY)
// ---------------------------------------------------------------------------

pub const TTY_BUF_CAP: usize = 32768;

/// Result returned when feeding a byte through [`LineDiscipline::receive_byte`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct LdiscAction {
    /// Signal number (`SIGINT` / `SIGQUIT` / `SIGTSTP`) generated if `ISIG` matched.
    pub signal: Option<u32>,
    /// `true` if newly readable cooked/raw data (or EOF) became available for readers.
    pub readable_now: bool,
}

/// Stateful POSIX `N_TTY` line discipline supporting canonical editing, raw mode,
/// echo (`ECHO`, `ECHOE`, `ECHOK`, `ECHOCTL`), output translation (`OPOST`/`ONLCR`),
/// and signal generation (`ISIG`: `Ctrl-C` -> `SIGINT`, `Ctrl-\` -> `SIGQUIT`, `Ctrl-Z` -> `SIGTSTP`).
pub struct LineDiscipline {
    pub termios: Termios,
    pub c_ispeed: u32,
    pub c_ospeed: u32,
    pub winsize: Winsize,
    edit_line: Vec<u8>,
    ready_rx: RingBuf<u8>,
    pending_eof: usize,
}

impl LineDiscipline {
    pub fn new() -> Self {
        Self {
            termios: Termios::default(),
            c_ispeed: 38400,
            c_ospeed: 38400,
            winsize: Winsize::default(),
            edit_line: Vec::with_capacity(256),
            ready_rx: RingBuf::with_capacity(TTY_BUF_CAP),
            pending_eof: 0,
        }
    }

    #[inline]
    pub fn termios2(&self) -> Termios2 {
        Termios2::from_termios(self.termios, self.c_ispeed, self.c_ospeed)
    }

    #[inline]
    pub fn set_termios2(&mut self, t2: Termios2) {
        self.termios = t2.to_termios();
        self.c_ispeed = t2.c_ispeed;
        self.c_ospeed = t2.c_ospeed;
    }

    /// Flush both pending edit buffer and unread cooked buffer (e.g. on `TCSETSF` or `SIGINT`).
    pub fn flush_input(&mut self) {
        self.edit_line.clear();
        self.ready_rx.clear();
        self.pending_eof = 0;
    }

    #[inline]
    pub fn readable_bytes(&self) -> usize {
        self.ready_rx.len()
    }

    #[inline]
    pub fn input_free_space(&self) -> usize {
        self.ready_rx.free_space()
    }

    /// Return `true` if the line discipline has room to accept `raw` without dropping input bytes.
    pub fn can_accept_byte(&self, raw: u8) -> bool {
        let ch = if raw == b'\r' {
            if (self.termios.c_iflag & IGNCR) != 0 {
                return true;
            } else if (self.termios.c_iflag & ICRNL) != 0 {
                b'\n'
            } else {
                raw
            }
        } else if raw == b'\n' && (self.termios.c_iflag & INLCR) != 0 {
            b'\r'
        } else {
            raw
        };

        if self.termios.is_isig() {
            if (self.termios.c_cc[VINTR] != 0 && ch == self.termios.c_cc[VINTR])
                || (self.termios.c_cc[VQUIT] != 0 && ch == self.termios.c_cc[VQUIT])
                || (self.termios.c_cc[VSUSP] != 0 && ch == self.termios.c_cc[VSUSP])
            {
                return true;
            }
        }

        if !self.termios.is_canonical() {
            return self.ready_rx.free_space() >= 1;
        }

        let erase = self.termios.c_cc[VERASE];
        let kill = self.termios.c_cc[VKILL];
        let eof = self.termios.c_cc[VEOF];
        let eol = self.termios.c_cc[VEOL];

        if (erase != 0 && ch == erase) || ch == 0x08 || (kill != 0 && ch == kill) {
            return true;
        }
        if (eof != 0 && ch == eof) || ch == b'\n' || (eol != 0 && ch == eol) {
            let need = self.edit_line.len() + usize::from(eof == 0 || ch != eof);
            return self.ready_rx.free_space() >= need || self.ready_rx.is_empty();
        }
        if self.edit_line.len() + 1 >= TTY_BUF_CAP {
            return self.ready_rx.free_space() >= self.edit_line.len() + 1
                || self.ready_rx.is_empty();
        }
        true
    }

    #[inline]
    pub fn has_readable_or_eof(&self) -> bool {
        !self.ready_rx.is_empty() || self.pending_eof > 0
    }

    /// Feed one raw input byte from UART / PTY master into the line discipline.
    /// Any echo output bytes are appended to `echo_out`.
    pub fn receive_byte(&mut self, raw: u8, echo_out: &mut Vec<u8>) -> LdiscAction {
        // 1. Input CR/NL mapping.
        let ch = if raw == b'\r' {
            if (self.termios.c_iflag & IGNCR) != 0 {
                return LdiscAction::default();
            } else if (self.termios.c_iflag & ICRNL) != 0 {
                b'\n'
            } else {
                raw
            }
        } else if raw == b'\n' && (self.termios.c_iflag & INLCR) != 0 {
            b'\r'
        } else {
            raw
        };

        // 2. Signal characters (`ISIG`).
        if self.termios.is_isig() {
            let sig_num = if self.termios.c_cc[VINTR] != 0 && ch == self.termios.c_cc[VINTR] {
                Some(sig::SIGINT)
            } else if self.termios.c_cc[VQUIT] != 0 && ch == self.termios.c_cc[VQUIT] {
                Some(sig::SIGQUIT)
            } else if self.termios.c_cc[VSUSP] != 0 && ch == self.termios.c_cc[VSUSP] {
                Some(sig::SIGTSTP)
            } else {
                None
            };

            if let Some(s) = sig_num {
                if self.termios.is_echo() {
                    if (self.termios.c_lflag & ECHOCTL) != 0 && ch < 0x20 {
                        echo_out.push(b'^');
                        echo_out.push(ch + b'@');
                    }
                    self.push_output_byte(b'\n', echo_out);
                }
                if (self.termios.c_lflag & NOFLSH) == 0 {
                    self.flush_input();
                }
                return LdiscAction {
                    signal: Some(s),
                    readable_now: false,
                };
            }
        }

        // 3. Raw mode (`!ICANON`).
        if !self.termios.is_canonical() {
            if self.termios.is_echo() {
                self.push_output_byte(ch, echo_out);
            }
            let _ = self.ready_rx.push(ch);
            return LdiscAction {
                signal: None,
                readable_now: true,
            };
        }

        // 4. Canonical mode (`ICANON`).
        let erase = self.termios.c_cc[VERASE];
        let kill = self.termios.c_cc[VKILL];
        let eof = self.termios.c_cc[VEOF];
        let eol = self.termios.c_cc[VEOL];

        if (erase != 0 && ch == erase) || ch == 0x08 {
            if self.edit_line.pop().is_some() && self.termios.is_echo() {
                if (self.termios.c_lflag & ECHOE) != 0 {
                    echo_out.extend_from_slice(b"\x08 \x08");
                } else {
                    echo_out.push(0x08);
                }
            }
            return LdiscAction::default();
        }

        if kill != 0 && ch == kill {
            let had = !self.edit_line.is_empty();
            self.edit_line.clear();
            if had && self.termios.is_echo() && (self.termios.c_lflag & ECHOK) != 0 {
                self.push_output_byte(b'\n', echo_out);
            }
            return LdiscAction::default();
        }

        if eof != 0 && ch == eof {
            if !self.edit_line.is_empty() {
                let line = core::mem::take(&mut self.edit_line);
                self.ready_rx.write_bytes(&line);
            } else {
                self.pending_eof += 1;
            }
            return LdiscAction {
                signal: None,
                readable_now: true,
            };
        }

        // Normal character in canonical mode.
        if self.edit_line.len() < TTY_BUF_CAP {
            self.edit_line.push(ch);
        }
        if self.termios.is_echo() {
            if ch == b'\n' || ch == b'\t' || ch == b'\r' {
                self.push_output_byte(ch, echo_out);
            } else if ch < 0x20 && (self.termios.c_lflag & ECHOCTL) != 0 {
                echo_out.push(b'^');
                echo_out.push(ch + b'@');
            } else {
                echo_out.push(ch);
            }
        }

        if ch == b'\n' || (eol != 0 && ch == eol) || self.edit_line.len() >= TTY_BUF_CAP {
            let line = core::mem::take(&mut self.edit_line);
            self.ready_rx.write_bytes(&line);
            return LdiscAction {
                signal: None,
                readable_now: true,
            };
        }

        LdiscAction::default()
    }

    /// Process one output byte applying `OPOST` / `ONLCR`.
    #[inline]
    pub fn push_output_byte(&self, b: u8, out: &mut Vec<u8>) {
        if (self.termios.c_oflag & OPOST) != 0 && (self.termios.c_oflag & ONLCR) != 0 && b == b'\n'
        {
            out.push(b'\r');
        }
        out.push(b);
    }

    /// Process a full output buffer applying `OPOST` / `ONLCR`.
    pub fn process_output(&self, src: &[u8], out: &mut Vec<u8>) {
        if (self.termios.c_oflag & OPOST) != 0 && (self.termios.c_oflag & ONLCR) != 0 {
            out.reserve(src.len());
            for &b in src {
                if b == b'\n' {
                    out.push(b'\r');
                }
                out.push(b);
            }
        } else {
            out.extend_from_slice(src);
        }
    }

    /// Read ready bytes into `dst`. Returns `Some(n)` if data or an explicit EOF (`Some(0)`)
    /// was consumed, or `None` if no data is ready yet.
    pub fn try_read(&mut self, dst: &mut [u8]) -> Option<usize> {
        if dst.is_empty() {
            return Some(0);
        }
        if !self.ready_rx.is_empty() {
            if self.termios.is_canonical() {
                // In canonical mode, stop at the first newline boundary so line-oriented
                // readers receive one line at a time.
                let mut count = 0usize;
                while count < dst.len() {
                    let Some(b) = self.ready_rx.pop() else {
                        break;
                    };
                    dst[count] = b;
                    count += 1;
                    if b == b'\n' {
                        break;
                    }
                }
                return Some(count);
            } else {
                let n = self.ready_rx.read_bytes(dst);
                return Some(n);
            }
        }
        if self.pending_eof > 0 {
            self.pending_eof -= 1;
            return Some(0);
        }
        None
    }
}

impl Default for LineDiscipline {
    fn default() -> Self {
        Self::new()
    }
}

/// Deliver a TTY-generated signal (`SIGINT`/`SIGQUIT`/`SIGTSTP`) to foreground process group `fg_pgrp`.
fn deliver_tty_signal(fg_pgrp: Pid, sig_num: u32, last_signal: &AtomicU32) {
    last_signal.store(sig_num, Ordering::Release);
    if fg_pgrp <= 0 {
        return;
    }
    if let Some(sched) = KernelServices::sched() {
        // Prefer process group delivery (`-fg_pgrp`), falling back to direct PID if unsupported.
        if sched.send_signal(-fg_pgrp, sig_num).is_err() {
            let _ = sched.send_signal(fg_pgrp, sig_num);
        }
    }
}

// ---------------------------------------------------------------------------
// Serial Console TTY (`/dev/console`, `/dev/tty`, `/dev/ttyS0`)
// ---------------------------------------------------------------------------

/// Serial Console TTY wrapping the HAL UART console with a full [`LineDiscipline`].
pub struct SerialConsoleTty {
    name: String,
    ldisc: IrqSpinLock<LineDiscipline>,
    fg_pgrp: AtomicI32,
    session_id: AtomicI32,
    last_signal: AtomicU32,
    read_waitq: WaitQueue,
    open_flags: IrqSpinLock<OpenFlags>,
    /// Optional loopback capture buffer used by host unit tests when no HAL is registered.
    test_tx_capture: IrqSpinLock<Option<Vec<u8>>>,
}

impl SerialConsoleTty {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ldisc: IrqSpinLock::with_rank(LineDiscipline::new(), LockRank::Console),
            fg_pgrp: AtomicI32::new(1),
            session_id: AtomicI32::new(1),
            last_signal: AtomicU32::new(0),
            read_waitq: WaitQueue::new(),
            open_flags: IrqSpinLock::with_rank(OpenFlags::O_RDWR, LockRank::File),
            test_tx_capture: IrqSpinLock::with_rank(None, LockRank::Console),
        }
    }

    /// Enable in-memory TX capture (for host unit tests inspecting echoed/written serial bytes).
    pub fn enable_tx_capture(&self) {
        *self.test_tx_capture.lock() = Some(Vec::new());
    }

    /// Drain captured TX bytes (for host unit tests).
    pub fn take_tx_capture(&self) -> Vec<u8> {
        self.test_tx_capture
            .lock()
            .as_mut()
            .map(core::mem::take)
            .unwrap_or_default()
    }

    /// Return and clear the most recent signal generated by `ISIG` (e.g. `SIGINT` on Ctrl-C).
    pub fn take_last_signal(&self) -> u32 {
        self.last_signal.swap(0, Ordering::AcqRel)
    }

    pub fn fg_pgrp(&self) -> Pid {
        self.fg_pgrp.load(Ordering::Acquire)
    }

    pub fn set_fg_pgrp(&self, pgrp: Pid) {
        self.fg_pgrp.store(pgrp, Ordering::Release);
    }

    pub fn termios(&self) -> Termios {
        self.ldisc.lock().termios
    }

    pub fn set_termios(&self, t: Termios) {
        self.ldisc.lock().termios = t;
    }

    fn emit_raw(&self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if let Some(hal) = KernelServices::hal() {
            hal.console_write(bytes);
        }
        if let Some(ref mut cap) = *self.test_tx_capture.lock() {
            cap.extend_from_slice(bytes);
        }
    }

    /// Inject one received byte (from UART RX interrupt or host test) through the line discipline.
    pub fn push_rx_byte(&self, byte: u8) {
        let mut echo_buf = Vec::new();
        let action = self.ldisc.lock().receive_byte(byte, &mut echo_buf);
        if !echo_buf.is_empty() {
            self.emit_raw(&echo_buf);
        }
        if let Some(sig_num) = action.signal {
            deliver_tty_signal(self.fg_pgrp(), sig_num, &self.last_signal);
        }
        if action.readable_now {
            self.read_waitq.wake_all();
        }
    }

    /// Inject a slice of bytes as received UART input.
    pub fn push_rx_bytes(&self, bytes: &[u8]) {
        for &b in bytes {
            self.push_rx_byte(b);
        }
    }

    /// Poll HAL UART for any pending received characters and feed them into the line discipline.
    pub fn poll_uart_rx(&self) {
        if let Some(hal) = KernelServices::hal() {
            for _ in 0..64 {
                match hal.console_getc() {
                    Some(b) => self.push_rx_byte(b),
                    None => break,
                }
            }
        }
    }

    fn common_tty_ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        match cmd {
            TCGETS => {
                let t = self.ldisc.lock().termios;
                write_user_struct(arg, &t)?;
                Ok(0)
            }
            TCSETS | TCSETSW | TCSETSF => {
                let t: Termios = read_user_struct(arg)?;
                let mut l = self.ldisc.lock();
                if cmd == TCSETSF {
                    l.flush_input();
                }
                l.termios = t;
                Ok(0)
            }
            TCGETS2 => {
                let t2 = self.ldisc.lock().termios2();
                write_user_struct(arg, &t2)?;
                Ok(0)
            }
            TCSETS2 | TCSETSW2 | TCSETSF2 => {
                let t2: Termios2 = read_user_struct(arg)?;
                let mut l = self.ldisc.lock();
                if cmd == TCSETSF2 {
                    l.flush_input();
                }
                l.set_termios2(t2);
                Ok(0)
            }
            TCFLSH => match arg {
                TCIFLUSH | TCIOFLUSH => {
                    self.ldisc.lock().flush_input();
                    Ok(0)
                }
                TCOFLUSH => Ok(0),
                _ => Err(Errno::EINVAL),
            },
            TIOCGWINSZ => {
                let ws = self.ldisc.lock().winsize;
                write_user_struct(arg, &ws)?;
                Ok(0)
            }
            TIOCSWINSZ => {
                let ws: Winsize = read_user_struct(arg)?;
                self.ldisc.lock().winsize = ws;
                Ok(0)
            }
            TIOCGPGRP => {
                let pgrp = self.fg_pgrp();
                write_user_struct(arg, &pgrp)?;
                Ok(0)
            }
            TIOCSPGRP => {
                let pgrp: Pid = read_user_struct(arg)?;
                if pgrp < 0 {
                    return Err(Errno::EINVAL);
                }
                self.set_fg_pgrp(pgrp);
                Ok(0)
            }
            TIOCGSID => {
                let sid = self.session_id.load(Ordering::Acquire);
                write_user_struct(arg, &sid)?;
                Ok(0)
            }
            TIOCSCTTY => {
                if let Some(sched) = KernelServices::sched() {
                    let pgid = sched.current_pgid();
                    if pgid > 0 {
                        self.set_fg_pgrp(pgid);
                        self.session_id.store(pgid, Ordering::Release);
                    }
                }
                Ok(0)
            }
            FIONREAD => {
                self.poll_uart_rx();
                let avail = self.ldisc.lock().readable_bytes() as i32;
                write_user_struct(arg, &avail)?;
                Ok(0)
            }
            _ => Err(Errno::ENOTTY),
        }
    }
}

impl CharDevice for SerialConsoleTty {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        FileOps::read(self, buf)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        FileOps::write(self, buf)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        FileOps::ioctl(self, cmd, arg)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        FileOps::poll(self, events)
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        FileOps::subscribe_poll(self, wq)
    }

    fn hw_poll_flags(&self) -> u8 {
        r20_core::vfs_iface::POLL_HW_DRIVER
    }

    fn dev_rdev(&self) -> u64 {
        makedev(5, 1)
    }

    fn name(&self) -> &str {
        &self.name
    }
}

impl FileOps for SerialConsoleTty {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            self.poll_uart_rx();
            if let Some(n) = self.ldisc.lock().try_read(buf) {
                return Ok(n);
            }
            if self.flags().is_nonblock() || KernelServices::sched().is_none() {
                return Err(Errno::EAGAIN);
            }
            self.read_waitq.wait_until(|| {
                self.poll_uart_rx();
                self.ldisc.lock().has_readable_or_eof()
            })?;
        }
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        let mut out = Vec::new();
        self.ldisc.lock().process_output(buf, &mut out);
        self.emit_raw(&out);
        Ok(buf.len())
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.common_tty_ioctl(cmd, arg)
    }

    fn poll(&self, _events: PollEvents) -> PollEvents {
        self.poll_uart_rx();
        let mut ev = PollEvents::POLLOUT | PollEvents::POLLWRNORM;
        if self.ldisc.lock().has_readable_or_eof() {
            ev |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
        }
        ev
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.read_waitq.subscribe(wq);
        true
    }

    fn hw_poll_flags(&self) -> u8 {
        r20_core::vfs_iface::POLL_HW_DRIVER
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_mode: FileMode::chr(0o620).bits(),
            st_nlink: 1,
            // Linux console major = 5, minor = 1
            st_rdev: (5u64 << 8) | 1,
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

// ---------------------------------------------------------------------------
// PTY Pair (`/dev/ptmx` master <-> `/dev/pts/N` slave)
// ---------------------------------------------------------------------------

struct PtyInner {
    ldisc: LineDiscipline,
    master_rx: RingBuf<u8>,
}

/// Shared state connecting one `/dev/ptmx` master handle to its `/dev/pts/N` slave(s).
pub struct PtyPair {
    id: u32,
    inner: IrqSpinLock<PtyInner>,
    locked: AtomicBool,
    master_closed: AtomicBool,
    slave_ever_opened: AtomicBool,
    slave_open_count: AtomicUsize,
    fg_pgrp: AtomicI32,
    session_id: AtomicI32,
    last_signal: AtomicU32,
    master_waitq: WaitQueue,
    master_write_waitq: WaitQueue,
    slave_waitq: WaitQueue,
    slave_write_waitq: WaitQueue,
}

impl PtyPair {
    fn new(id: u32) -> Self {
        Self {
            id,
            inner: IrqSpinLock::with_rank(
                PtyInner {
                    ldisc: LineDiscipline::new(),
                    master_rx: RingBuf::with_capacity(TTY_BUF_CAP),
                },
                LockRank::File,
            ),
            // Linux starts new PTY slaves locked until `TIOCSPTLCK(0)` (`unlockpt`),
            // matching standard musl/glibc `grantpt`/`unlockpt` flow.
            locked: AtomicBool::new(true),
            master_closed: AtomicBool::new(false),
            slave_ever_opened: AtomicBool::new(false),
            slave_open_count: AtomicUsize::new(0),
            fg_pgrp: AtomicI32::new(1),
            session_id: AtomicI32::new(1),
            last_signal: AtomicU32::new(0),
            master_waitq: WaitQueue::new(),
            master_write_waitq: WaitQueue::new(),
            slave_waitq: WaitQueue::new(),
            slave_write_waitq: WaitQueue::new(),
        }
    }

    #[inline]
    pub fn id(&self) -> u32 {
        self.id
    }

    #[inline]
    pub fn fg_pgrp(&self) -> Pid {
        self.fg_pgrp.load(Ordering::Acquire)
    }

    #[inline]
    pub fn session_id(&self) -> Pid {
        self.session_id.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_locked(&self) -> bool {
        self.locked.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_locked(&self, locked: bool) {
        self.locked.store(locked, Ordering::Release);
    }

    #[inline]
    pub fn take_last_signal(&self) -> u32 {
        self.last_signal.swap(0, Ordering::AcqRel)
    }

    #[inline]
    fn slave_hangup(&self) -> bool {
        self.slave_ever_opened.load(Ordering::Acquire)
            && self.slave_open_count.load(Ordering::Acquire) == 0
    }

    fn tty_ioctl(&self, cmd: usize, arg: usize, is_master: bool) -> SysResult<usize> {
        match cmd {
            TCGETS => {
                let t = self.inner.lock().ldisc.termios;
                write_user_struct(arg, &t)?;
                Ok(0)
            }
            TCSETS | TCSETSW | TCSETSF => {
                let t: Termios = read_user_struct(arg)?;
                let mut g = self.inner.lock();
                if cmd == TCSETSF {
                    g.ldisc.flush_input();
                }
                g.ldisc.termios = t;
                drop(g);
                if cmd == TCSETSF {
                    self.master_write_waitq.wake_all();
                }
                Ok(0)
            }
            TCGETS2 => {
                let t2 = self.inner.lock().ldisc.termios2();
                write_user_struct(arg, &t2)?;
                Ok(0)
            }
            TCSETS2 | TCSETSW2 | TCSETSF2 => {
                let t2: Termios2 = read_user_struct(arg)?;
                let mut g = self.inner.lock();
                if cmd == TCSETSF2 {
                    g.ldisc.flush_input();
                }
                g.ldisc.set_termios2(t2);
                drop(g);
                if cmd == TCSETSF2 {
                    self.master_write_waitq.wake_all();
                }
                Ok(0)
            }
            TCFLSH => {
                let (flush_m2s, flush_s2m) = match arg {
                    TCIFLUSH => (!is_master, is_master),
                    TCOFLUSH => (is_master, !is_master),
                    TCIOFLUSH => (true, true),
                    _ => return Err(Errno::EINVAL),
                };
                {
                    let mut g = self.inner.lock();
                    if flush_m2s {
                        g.ldisc.flush_input();
                    }
                    if flush_s2m {
                        g.master_rx.clear();
                    }
                }
                if flush_m2s {
                    self.master_write_waitq.wake_all();
                }
                if flush_s2m {
                    self.slave_write_waitq.wake_all();
                }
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
                let pgrp = self.fg_pgrp.load(Ordering::Acquire);
                deliver_tty_signal(pgrp, sig::SIGWINCH, &self.last_signal);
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
            TIOCGSID => {
                let sid = self.session_id.load(Ordering::Acquire);
                write_user_struct(arg, &sid)?;
                Ok(0)
            }
            TIOCSCTTY => {
                if let Some(sched) = KernelServices::sched() {
                    let pgid = sched.current_pgid();
                    let sid = sched.current_sid();
                    if pgid > 0 {
                        self.fg_pgrp.store(pgid, Ordering::Release);
                    }
                    let eff_sid = if sid > 0 { sid } else { pgid };
                    if eff_sid > 0 {
                        self.session_id.store(eff_sid, Ordering::Release);
                        PtyRegistry::global().bind_session_ctty(eff_sid, self.id);
                    }
                }
                Ok(0)
            }
            FIONREAD => {
                let g = self.inner.lock();
                let n = if is_master {
                    g.master_rx.len()
                } else {
                    g.ldisc.readable_bytes()
                } as i32;
                drop(g);
                write_user_struct(arg, &n)?;
                Ok(0)
            }
            TIOCGPTN if is_master => {
                let n = self.id;
                write_user_struct(arg, &n)?;
                Ok(0)
            }
            TIOCSPTLCK if is_master => {
                let lock_val: i32 = read_user_struct(arg)?;
                self.set_locked(lock_val != 0);
                Ok(0)
            }
            TIOCGPTLCK if is_master => {
                let lock_val: i32 = if self.is_locked() { 1 } else { 0 };
                write_user_struct(arg, &lock_val)?;
                Ok(0)
            }
            _ => Err(Errno::ENOTTY),
        }
    }
}

/// Master end of a PTY pair (returned when opening `/dev/ptmx`).
pub struct PtyMaster {
    pair: Arc<PtyPair>,
    flags: IrqSpinLock<OpenFlags>,
    registry: &'static PtyRegistry,
}

impl PtyMaster {
    #[inline]
    pub fn pty_id(&self) -> u32 {
        self.pair.id()
    }

    #[inline]
    pub fn pair(&self) -> &Arc<PtyPair> {
        &self.pair
    }
}

impl Drop for PtyMaster {
    fn drop(&mut self) {
        self.pair.master_closed.store(true, Ordering::Release);
        self.pair.slave_waitq.wake_all();
        self.pair.slave_write_waitq.wake_all();
        KernelServices::notify_io_event();
        self.registry.remove_if_dead(self.pair.id);
    }
}

impl FileOps for PtyMaster {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            let n_opt = {
                let mut g = self.pair.inner.lock();
                if !g.master_rx.is_empty() {
                    Some(g.master_rx.read_bytes(buf))
                } else {
                    None
                }
            };
            if let Some(n) = n_opt {
                if n > 0 {
                    self.pair.slave_write_waitq.wake_all();
                    KernelServices::notify_io_event();
                }
                return Ok(n);
            }
            if self.pair.slave_hangup() {
                return Err(Errno::EIO);
            }
            if self.flags().is_nonblock() || KernelServices::sched().is_none() {
                return Err(Errno::EAGAIN);
            }
            self.pair.master_waitq.wait_until(|| {
                !self.pair.inner.lock().master_rx.is_empty() || self.pair.slave_hangup()
            })?;
        }
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut written_in = 0usize;
        let mut echo_out = Vec::new();
        let mut generated_signals = Vec::new();

        loop {
            if self.pair.slave_hangup() {
                return if written_in > 0 {
                    Ok(written_in)
                } else {
                    Err(Errno::EIO)
                };
            }

            echo_out.clear();
            generated_signals.clear();
            let mut wake_slave = false;
            let mut wake_master = false;

            {
                let mut g = self.pair.inner.lock();
                while written_in < buf.len() {
                    let b = buf[written_in];
                    if !g.ldisc.can_accept_byte(b) {
                        break;
                    }
                    let act = g.ldisc.receive_byte(b, &mut echo_out);
                    if let Some(s) = act.signal {
                        generated_signals.push(s);
                    }
                    if act.readable_now {
                        wake_slave = true;
                    }
                    written_in += 1;
                }
                if !echo_out.is_empty() {
                    g.master_rx.write_bytes(&echo_out);
                    wake_master = true;
                }
            }

            if !generated_signals.is_empty() {
                let fg = self.pair.fg_pgrp.load(Ordering::Acquire);
                for &s in &generated_signals {
                    deliver_tty_signal(fg, s, &self.pair.last_signal);
                }
            }
            if wake_slave {
                self.pair.slave_waitq.wake_all();
            }
            if wake_master {
                self.pair.master_waitq.wake_all();
            }
            if wake_slave || wake_master {
                KernelServices::notify_io_event();
            }

            if written_in == buf.len() {
                return Ok(written_in);
            }
            if self.flags().is_nonblock() || KernelServices::sched().is_none() {
                return if written_in > 0 {
                    Ok(written_in)
                } else {
                    Err(Errno::EAGAIN)
                };
            }
            let next_byte = buf[written_in];
            if let Err(e) = self.pair.master_write_waitq.wait_until(|| {
                self.pair.slave_hangup() || self.pair.inner.lock().ldisc.can_accept_byte(next_byte)
            }) {
                return if written_in > 0 { Ok(written_in) } else { Err(e) };
            }
        }
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        if cmd == TIOCGPTPEER {
            let req_flags = OpenFlags(arg as u32);
            let cloexec = req_flags.contains(OpenFlags::O_CLOEXEC);
            let slave: Arc<dyn FileOps> = self.registry.open_slave(self.pair.id, req_flags)?;
            let fd = if let Some(res) = KernelServices::fd_insert(slave.clone(), cloexec) {
                res?
            } else if let Some(sched) = KernelServices::sched() {
                sched.current_fd_insert(slave, cloexec)?
            } else {
                return Err(Errno::ENOSYS);
            };
            return Ok(fd as usize);
        }
        self.pair.tty_ioctl(cmd, arg, true)
    }

    fn poll(&self, _events: PollEvents) -> PollEvents {
        let mut ev = PollEvents::EMPTY;
        {
            let g = self.pair.inner.lock();
            if !g.master_rx.is_empty() {
                ev |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
            }
            if g.ldisc.input_free_space() > 0 && !self.pair.slave_hangup() {
                ev |= PollEvents::POLLOUT | PollEvents::POLLWRNORM;
            }
        }
        if self.pair.slave_hangup() {
            ev |= PollEvents::POLLHUP;
        }
        ev
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.pair.master_waitq.subscribe(wq);
        self.pair.master_write_waitq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_mode: FileMode::chr(0o666).bits(),
            st_nlink: 1,
            // Linux /dev/ptmx major = 5, minor = 2
            st_rdev: makedev(5, 2),
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        *self.flags.lock()
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        *self.flags.lock() = flags;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Slave end of a PTY pair (`/dev/pts/N`).
pub struct PtySlave {
    pair: Arc<PtyPair>,
    flags: IrqSpinLock<OpenFlags>,
    registry: &'static PtyRegistry,
}

impl PtySlave {
    #[inline]
    pub fn pty_id(&self) -> u32 {
        self.pair.id()
    }

    #[inline]
    pub fn pair(&self) -> &Arc<PtyPair> {
        &self.pair
    }
}

impl Drop for PtySlave {
    fn drop(&mut self) {
        let prev = self.pair.slave_open_count.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            self.pair.master_waitq.wake_all();
            self.pair.master_write_waitq.wake_all();
            KernelServices::notify_io_event();
            self.registry.remove_if_dead(self.pair.id);
        }
    }
}

impl FileOps for PtySlave {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            let (read_opt, nonblock_vmin0) = {
                let mut g = self.pair.inner.lock();
                let res = g.ldisc.try_read(buf);
                let vmin0 = !g.ldisc.termios.is_canonical()
                    && g.ldisc.termios.c_cc[VMIN] == 0
                    && g.ldisc.termios.c_cc[VTIME] == 0;
                (res, vmin0)
            };
            if let Some(n) = read_opt {
                if n > 0 {
                    self.pair.master_write_waitq.wake_all();
                    KernelServices::notify_io_event();
                }
                return Ok(n);
            }
            if nonblock_vmin0 || self.pair.master_closed.load(Ordering::Acquire) {
                return Ok(0); // EOF when master is closed or VMIN=0, VTIME=0 raw poll
            }
            if self.flags().is_nonblock() || KernelServices::sched().is_none() {
                return Err(Errno::EAGAIN);
            }
            self.pair.slave_waitq.wait_until(|| {
                self.pair.inner.lock().ldisc.has_readable_or_eof()
                    || self.pair.master_closed.load(Ordering::Acquire)
            })?;
        }
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut written_in = 0usize;
        loop {
            if self.pair.master_closed.load(Ordering::Acquire) {
                return if written_in > 0 {
                    Ok(written_in)
                } else {
                    Err(Errno::EIO)
                };
            }
            let mut wrote_this_pass = 0usize;
            {
                let mut g = self.pair.inner.lock();
                let onlcr = (g.ldisc.termios.c_oflag & OPOST) != 0
                    && (g.ldisc.termios.c_oflag & ONLCR) != 0;
                while written_in < buf.len() {
                    let b = buf[written_in];
                    let need = if onlcr && b == b'\n' { 2 } else { 1 };
                    if g.master_rx.free_space() < need {
                        break;
                    }
                    if need == 2 {
                        let _ = g.master_rx.push(b'\r');
                    }
                    let _ = g.master_rx.push(b);
                    written_in += 1;
                    wrote_this_pass += 1;
                }
            }
            if wrote_this_pass > 0 {
                self.pair.master_waitq.wake_all();
                KernelServices::notify_io_event();
            }
            if written_in == buf.len() {
                return Ok(written_in);
            }
            if self.flags().is_nonblock() || KernelServices::sched().is_none() {
                return if written_in > 0 {
                    Ok(written_in)
                } else {
                    Err(Errno::EAGAIN)
                };
            }
            if let Err(e) = self.pair.slave_write_waitq.wait_until(|| {
                self.pair.master_closed.load(Ordering::Acquire)
                    || self.pair.inner.lock().master_rx.free_space() >= 2
            }) {
                return if written_in > 0 { Ok(written_in) } else { Err(e) };
            }
        }
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.pair.tty_ioctl(cmd, arg, false)
    }

    fn poll(&self, _events: PollEvents) -> PollEvents {
        let mut ev = PollEvents::EMPTY;
        let master_closed = self.pair.master_closed.load(Ordering::Acquire);
        {
            let g = self.pair.inner.lock();
            if !master_closed && g.master_rx.free_space() >= 2 {
                ev |= PollEvents::POLLOUT | PollEvents::POLLWRNORM;
            }
            if g.ldisc.has_readable_or_eof() {
                ev |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
            }
        }
        if master_closed {
            ev |= PollEvents::POLLHUP;
        }
        ev
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.pair.slave_waitq.subscribe(wq);
        self.pair.slave_write_waitq.subscribe(wq);
        true
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_dev: 7, // Matches `DEVPTS_DEV_ID` in `r20-vfs::devfs` for musl `ttyname_r()`
            st_ino: 2000 + self.pair.id as u64,
            st_mode: FileMode::chr(0o620).bits(),
            st_nlink: 1,
            // Linux /dev/pts/N major = 136, minor = N
            st_rdev: makedev(136, self.pair.id),
            st_blksize: 4096,
            ..Default::default()
        })
    }

    fn flags(&self) -> OpenFlags {
        *self.flags.lock()
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        *self.flags.lock() = flags;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Global PTY Registry (`/dev/ptmx` & `/dev/pts/*`)
// ---------------------------------------------------------------------------

/// Global registry managing active `/dev/pts/N` pseudo-terminal pairs and
/// per-session controlling terminal (`/dev/tty`) bindings.
pub struct PtyRegistry {
    next_id: AtomicU32,
    pairs: IrqSpinLock<BTreeMap<u32, Arc<PtyPair>>>,
    session_ctty: IrqSpinLock<BTreeMap<Pid, u32>>,
}

static GLOBAL_PTY_REGISTRY: PtyRegistry = PtyRegistry::new();

impl PtyRegistry {
    pub const fn new() -> Self {
        Self {
            next_id: AtomicU32::new(0),
            pairs: IrqSpinLock::with_rank(BTreeMap::new(), LockRank::Driver),
            session_ctty: IrqSpinLock::with_rank(BTreeMap::new(), LockRank::Driver),
        }
    }

    #[inline]
    pub fn global() -> &'static Self {
        &GLOBAL_PTY_REGISTRY
    }

    /// Record `/dev/pts/<pty_id>` as the controlling terminal for POSIX session `sid`.
    pub fn bind_session_ctty(&self, sid: Pid, pty_id: u32) {
        if sid > 0 {
            self.session_ctty.lock().insert(sid, pty_id);
        }
    }

    /// Allocate a new PTY pair (simulating `open("/dev/ptmx", flags)`) and return its [`PtyMaster`].
    pub fn open_ptmx(&'static self, flags: OpenFlags) -> SysResult<Arc<PtyMaster>> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let pair = Arc::new(PtyPair::new(id));
        self.pairs.lock().insert(id, pair.clone());
        Ok(Arc::new(PtyMaster {
            pair,
            flags: IrqSpinLock::with_rank(flags, LockRank::File),
            registry: self,
        }))
    }

    /// Open `/dev/pts/<id>` slave device. Returns `EIO` if the slave is still locked (`TIOCSPTLCK`).
    pub fn open_slave(&'static self, id: u32, flags: OpenFlags) -> SysResult<Arc<PtySlave>> {
        let pair = self
            .pairs
            .lock()
            .get(&id)
            .cloned()
            .ok_or(Errno::ENOENT)?;
        if pair.master_closed.load(Ordering::Acquire) {
            return Err(Errno::EIO);
        }
        if pair.is_locked() {
            return Err(Errno::EIO);
        }
        pair.slave_ever_opened.store(true, Ordering::Release);
        pair.slave_open_count.fetch_add(1, Ordering::AcqRel);

        // POSIX: opening a terminal without `O_NOCTTY` by a session leader that has no
        // controlling terminal automatically acquires it as the session's controlling TTY.
        if !flags.contains(OpenFlags::O_NOCTTY) {
            if let Some(sched) = KernelServices::sched() {
                let pid = sched.current_pid();
                let sid = sched.current_sid();
                let pgid = sched.current_pgid();
                if pid > 0 && pid == sid {
                    let mut map = self.session_ctty.lock();
                    if !map.contains_key(&sid) {
                        map.insert(sid, id);
                        drop(map);
                        pair.session_id.store(sid, Ordering::Release);
                        if pgid > 0 {
                            pair.fg_pgrp.store(pgid, Ordering::Release);
                        }
                    }
                }
            }
        }

        Ok(Arc::new(PtySlave {
            pair,
            flags: IrqSpinLock::with_rank(flags, LockRank::File),
            registry: self,
        }))
    }

    /// Open the current POSIX session's controlling PTY for `/dev/tty`, or `Ok(None)` if this
    /// session does not own a PTY (allowing `/dev/tty` to fall back to the serial console TTY).
    pub fn open_controlling_tty(&'static self, flags: OpenFlags) -> SysResult<Option<Arc<dyn FileOps>>> {
        let sid = match KernelServices::sched() {
            Some(s) => s.current_sid(),
            None => return Ok(None),
        };
        if sid <= 0 {
            return Ok(None);
        }
        let Some(id) = self.session_ctty.lock().get(&sid).copied() else {
            return Ok(None);
        };
        let Some(pair) = self.pairs.lock().get(&id).cloned() else {
            return Err(Errno::ENXIO);
        };
        if pair.master_closed.load(Ordering::Acquire) {
            return Err(Errno::ENXIO);
        }
        pair.slave_ever_opened.store(true, Ordering::Release);
        pair.slave_open_count.fetch_add(1, Ordering::AcqRel);
        Ok(Some(Arc::new(PtySlave {
            pair,
            flags: IrqSpinLock::with_rank(flags, LockRank::File),
            registry: self,
        })))
    }

    /// Return all currently active `/dev/pts/N` indices (used by `devpts` `readdir`).
    pub fn list_pts(&self) -> Vec<u32> {
        self.pairs
            .lock()
            .iter()
            .filter(|(_, p)| !p.master_closed.load(Ordering::Acquire))
            .map(|(&id, _)| id)
            .collect()
    }

    fn remove_if_dead(&self, id: u32) {
        let removed = {
            let mut map = self.pairs.lock();
            let should_remove = map.get(&id).map_or(false, |p| {
                p.master_closed.load(Ordering::Acquire)
                    && p.slave_open_count.load(Ordering::Acquire) == 0
            });
            if should_remove {
                map.remove(&id);
                true
            } else {
                false
            }
        };
        if removed {
            self.session_ctty.lock().retain(|_, &mut pty| pty != id);
        }
    }
}
