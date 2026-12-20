//! 16550A COM1 (`0x3F8`) serial console driver for x86_64.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::cpu::{inb, outb};

/// Base I/O port for COM1.
pub const COM1_BASE: u16 = 0x3F8;
/// Standard ISA IRQ for COM1.
pub const COM1_IRQ: u8 = 4;

const REG_DATA: u16 = 0; // RBR / THR (DLAB=0), DLL (DLAB=1)
const REG_IER: u16 = 1; // Interrupt Enable (DLAB=0), DLM (DLAB=1)
const REG_FCR: u16 = 2; // FIFO Control (write) / IIR (read)
const REG_LCR: u16 = 3; // Line Control
const REG_MCR: u16 = 4; // Modem Control
const REG_LSR: u16 = 5; // Line Status

const LSR_DATA_READY: u8 = 1 << 0;
const LSR_TX_EMPTY: u8 = 1 << 5;

static COM1_READY: AtomicBool = AtomicBool::new(false);

/// Initialize COM1 at 115200 8N1 with FIFO enabled.
pub fn init() {
    unsafe {
        outb(COM1_BASE + REG_IER, 0x00); // Disable all interrupts
        outb(COM1_BASE + REG_LCR, 0x80); // Enable DLAB (set baud rate divisor)
        outb(COM1_BASE + REG_DATA, 0x01); // Divisor low byte: 115200 baud
        outb(COM1_BASE + REG_IER, 0x00); // Divisor high byte
        outb(COM1_BASE + REG_LCR, 0x03); // 8 bits, no parity, 1 stop bit
        outb(COM1_BASE + REG_FCR, 0xC7); // Enable FIFO, clear TX/RX, 14-byte threshold
        outb(COM1_BASE + REG_MCR, 0x0B); // IRQs enabled, RTS/DSR set
    }
    COM1_READY.store(true, Ordering::Release);
}

/// Enable COM1 RX data-available interrupts (called after IOAPIC routing is active).
pub fn enable_rx_irq() {
    if COM1_READY.load(Ordering::Acquire) {
        unsafe {
            outb(COM1_BASE + REG_IER, 0x01);
        }
    }
}

/// Transmit a single byte on COM1, polling THRE with a bounded spin.
#[inline]
pub fn putc(ch: u8) {
    if !COM1_READY.load(Ordering::Relaxed) {
        init();
    }
    unsafe {
        let mut spins = 0u32;
        while (inb(COM1_BASE + REG_LSR) & LSR_TX_EMPTY) == 0 {
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins > 100_000 {
                break;
            }
        }
        outb(COM1_BASE + REG_DATA, ch);
    }
}

/// Write a byte slice to COM1.
pub fn write_bytes(bytes: &[u8]) {
    for &b in bytes {
        putc(b);
    }
}

/// Non-blocking read of a single received byte from COM1, if available.
#[inline]
pub fn getc() -> Option<u8> {
    if !COM1_READY.load(Ordering::Relaxed) {
        return None;
    }
    unsafe {
        if (inb(COM1_BASE + REG_LSR) & LSR_DATA_READY) != 0 {
            Some(inb(COM1_BASE + REG_DATA))
        } else {
            None
        }
    }
}
