//! Minimal pure-Rust ACPI table scanner (RSDP, RSDT/XSDT, MADT, MCFG, FADT/_S5_)
//! plus QEMU ISA debug-exit (`0xf4`) and ACPI S5 poweroff.

use core::slice;
use core::sync::atomic::{AtomicBool, Ordering};

use r20_core::addr::PhysAddr;
use r20_core::sync::MAX_CPUS;

use crate::cpu::{cli, hlt, outl, outw, phys_to_hhdm};

pub const MAX_IOAPICS: usize = 8;
pub const MAX_ISOS: usize = 24;
pub const MAX_MCFG_ENTRIES: usize = 8;

/// Default x86 Local APIC MMIO base physical address.
pub const DEFAULT_LAPIC_PA: u64 = 0xFEE0_0000;
/// Default x86 I/O APIC MMIO base physical address.
pub const DEFAULT_IOAPIC_PA: u64 = 0xFEC0_0000;

/// QEMU ISA debug-exit port (`-device isa-debug-exit,iobase=0xf4,iosize=0x04`).
pub const ISA_DEBUG_EXIT_PORT: u16 = 0x00F4;

/// Discovered I/O APIC descriptor from ACPI MADT.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IoApicDesc {
    pub id: u8,
    pub phys_addr: u64,
    pub gsi_base: u32,
}

/// Interrupt Source Override from ACPI MADT.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct IsoDesc {
    pub bus: u8,
    pub source_irq: u8,
    pub gsi: u32,
    pub flags: u16,
}

/// PCIe ECAM configuration space descriptor from ACPI MCFG.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct McfgEntry {
    pub ecam_base: u64,
    pub segment_group: u16,
    pub start_bus: u8,
    pub end_bus: u8,
}

/// Aggregated ACPI hardware topology discovered during early boot.
#[derive(Clone, Debug)]
pub struct AcpiInfo {
    pub rsdp_pa: u64,
    pub revision: u8,
    pub lapic_pa: u64,
    pub lapic_ids: [u32; MAX_CPUS],
    pub lapic_count: usize,
    pub ioapics: [IoApicDesc; MAX_IOAPICS],
    pub ioapic_count: usize,
    pub isos: [IsoDesc; MAX_ISOS],
    pub iso_count: usize,
    pub mcfg: [McfgEntry; MAX_MCFG_ENTRIES],
    pub mcfg_count: usize,
    pub pm1a_cnt_blk: u16,
    pub pm1b_cnt_blk: u16,
    pub slp_typa: u16,
    pub slp_typb: u16,
    pub has_s5: bool,
    pub rtc_century_reg: u8,
}

impl AcpiInfo {
    pub const fn empty() -> Self {
        Self {
            rsdp_pa: 0,
            revision: 0,
            lapic_pa: DEFAULT_LAPIC_PA,
            lapic_ids: [0; MAX_CPUS],
            lapic_count: 0,
            ioapics: [IoApicDesc {
                id: 0,
                phys_addr: 0,
                gsi_base: 0,
            }; MAX_IOAPICS],
            ioapic_count: 0,
            isos: [IsoDesc {
                bus: 0,
                source_irq: 0,
                gsi: 0,
                flags: 0,
            }; MAX_ISOS],
            iso_count: 0,
            mcfg: [McfgEntry {
                ecam_base: 0,
                segment_group: 0,
                start_bus: 0,
                end_bus: 0,
            }; MAX_MCFG_ENTRIES],
            mcfg_count: 0,
            pm1a_cnt_blk: 0,
            pm1b_cnt_blk: 0,
            slp_typa: 0,
            slp_typb: 0,
            has_s5: false,
            rtc_century_reg: 0,
        }
    }

    pub fn lapic_ids(&self) -> &[u32] {
        &self.lapic_ids[..self.lapic_count]
    }

    pub fn ioapics(&self) -> &[IoApicDesc] {
        &self.ioapics[..self.ioapic_count]
    }

    pub fn isos(&self) -> &[IsoDesc] {
        &self.isos[..self.iso_count]
    }

    pub fn mcfg_entries(&self) -> &[McfgEntry] {
        &self.mcfg[..self.mcfg_count]
    }

    /// Return the primary PCIe ECAM physical base address from MCFG, if present.
    pub fn primary_ecam_base(&self) -> Option<PhysAddr> {
        if self.mcfg_count > 0 {
            Some(PhysAddr::new(self.mcfg[0].ecam_base))
        } else {
            None
        }
    }

    /// Translate an ISA IRQ (0..15) to `(gsi, level_triggered, active_low)` using MADT ISOs.
    pub fn resolve_isa_irq(&self, irq: u8) -> (u32, bool, bool) {
        for iso in self.isos() {
            if iso.bus == 0 && iso.source_irq == irq {
                let polarity = iso.flags & 0x3;
                let trigger = (iso.flags >> 2) & 0x3;
                let active_low = polarity == 3;
                let level_triggered = trigger == 3;
                return (iso.gsi, level_triggered, active_low);
            }
        }
        // ISA default: edge-triggered, active-high, identity GSI.
        (irq as u32, false, false)
    }

    fn push_lapic(&mut self, apic_id: u32) {
        for &existing in self.lapic_ids() {
            if existing == apic_id {
                return;
            }
        }
        if self.lapic_count < MAX_CPUS {
            self.lapic_ids[self.lapic_count] = apic_id;
            self.lapic_count += 1;
        }
    }
}

static ACPI_INITIALIZED: AtomicBool = AtomicBool::new(false);
static mut ACPI_INFO: AcpiInfo = AcpiInfo::empty();

/// Access the discovered global ACPI topology.
pub fn info() -> &'static AcpiInfo {
    // SAFETY: `ACPI_INFO` is written once during single-threaded early boot before SMP starts.
    unsafe { &*core::ptr::addr_of!(ACPI_INFO) }
}

/// Return the discovered PCIe ECAM physical base address, if MCFG was present.
pub fn ecam_base() -> Option<PhysAddr> {
    if !ACPI_INITIALIZED.load(Ordering::Acquire) {
        return None;
    }
    info().primary_ecam_base()
}

#[inline]
pub fn checksum_valid(bytes: &[u8]) -> bool {
    let mut sum: u8 = 0;
    for &b in bytes {
        sum = sum.wrapping_add(b);
    }
    sum == 0
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Parse an ACPI MADT (`"APIC"`) table body into `out`.
pub fn parse_madt(table: &[u8], out: &mut AcpiInfo) {
    if table.len() < 44 || !checksum_valid(table) {
        return;
    }
    let lapic_addr = read_u32_le(table, 36) as u64;
    if lapic_addr != 0 {
        out.lapic_pa = lapic_addr;
    }

    let mut off = 44usize;
    while off + 2 <= table.len() {
        let entry_type = table[off];
        let entry_len = table[off + 1] as usize;
        if entry_len < 2 || off + entry_len > table.len() {
            break;
        }
        let rec = &table[off..off + entry_len];
        match entry_type {
            // Processor Local APIC
            0 if rec.len() >= 8 => {
                let apic_id = rec[3] as u32;
                let flags = read_u32_le(rec, 4);
                // Bit 0 = Processor Enabled, Bit 1 = Online Capable
                if (flags & 0x3) != 0 {
                    out.push_lapic(apic_id);
                }
            }
            // I/O APIC
            1 if rec.len() >= 12 => {
                if out.ioapic_count < MAX_IOAPICS {
                    out.ioapics[out.ioapic_count] = IoApicDesc {
                        id: rec[2],
                        phys_addr: read_u32_le(rec, 4) as u64,
                        gsi_base: read_u32_le(rec, 8),
                    };
                    out.ioapic_count += 1;
                }
            }
            // Interrupt Source Override
            2 if rec.len() >= 10 => {
                if out.iso_count < MAX_ISOS {
                    out.isos[out.iso_count] = IsoDesc {
                        bus: rec[2],
                        source_irq: rec[3],
                        gsi: read_u32_le(rec, 4),
                        flags: read_u16_le(rec, 8),
                    };
                    out.iso_count += 1;
                }
            }
            // Local APIC Address Override (64-bit)
            5 if rec.len() >= 12 => {
                let addr64 = read_u64_le(rec, 4);
                if addr64 != 0 {
                    out.lapic_pa = addr64;
                }
            }
            // Processor Local x2APIC
            9 if rec.len() >= 16 => {
                let x2apic_id = read_u32_le(rec, 4);
                let flags = read_u32_le(rec, 8);
                if (flags & 0x3) != 0 {
                    out.push_lapic(x2apic_id);
                }
            }
            _ => {}
        }
        off += entry_len;
    }
}

/// Parse an ACPI MCFG (`"MCFG"`) table body into `out`.
pub fn parse_mcfg(table: &[u8], out: &mut AcpiInfo) {
    if table.len() < 44 || !checksum_valid(table) {
        return;
    }
    let mut off = 44usize;
    while off + 16 <= table.len() {
        if out.mcfg_count >= MAX_MCFG_ENTRIES {
            break;
        }
        out.mcfg[out.mcfg_count] = McfgEntry {
            ecam_base: read_u64_le(table, off),
            segment_group: read_u16_le(table, off + 8),
            start_bus: table[off + 10],
            end_bus: table[off + 11],
        };
        out.mcfg_count += 1;
        off += 16;
    }
}

/// Parse an ACPI FADT (`"FACP"`) table body and extract PM1 control ports + DSDT physical address.
pub fn parse_fadt(table: &[u8], out: &mut AcpiInfo) -> u64 {
    if table.len() < 76 || !checksum_valid(table) {
        return 0;
    }
    out.pm1a_cnt_blk = read_u32_le(table, 64) as u16;
    out.pm1b_cnt_blk = read_u32_le(table, 68) as u16;
    // ACPI FADT offset 108: CMOS RTC century register index (if non-zero).
    if table.len() > 108 {
        out.rtc_century_reg = table[108];
    }

    // Prefer X_DSDT (offset 140, 64-bit) when present in ACPI 2.0+ FADT.
    if table.len() >= 148 {
        let x_dsdt = read_u64_le(table, 140);
        if x_dsdt != 0 {
            return x_dsdt;
        }
    }
    read_u32_le(table, 40) as u64
}

/// Scan DSDT AML bytecode for the `_S5_` package to extract `(SLP_TYPa, SLP_TYPb)`.
pub fn parse_dsdt_s5(dsdt: &[u8]) -> Option<(u16, u16)> {
    if dsdt.len() < 40 {
        return None;
    }
    let aml = &dsdt[36..];
    for i in 0..aml.len().saturating_sub(8) {
        if &aml[i..i + 4] != b"_S5_" {
            continue;
        }
        // Valid NameOp prefix: 0x08 "_S5_" 0x12 (PackageOp) ...
        let valid_prefix = (i >= 1 && aml[i - 1] == 0x08)
            || (i >= 2 && aml[i - 2] == 0x08 && aml[i - 1] == b'\\');
        if !valid_prefix {
            continue;
        }
        let mut p = i + 4;
        if p >= aml.len() || aml[p] != 0x12 {
            continue;
        }
        p += 1; // skip PackageOp
        if p >= aml.len() {
            continue;
        }
        // PkgLength encoding: bits [7:6] = number of additional length bytes (0..3)
        let pkg_len_extra = (aml[p] >> 6) as usize;
        p += 1 + pkg_len_extra;
        if p >= aml.len() {
            continue;
        }
        p += 1; // NumElements
        let parse_aml_int = |idx: &mut usize| -> Option<u16> {
            if *idx >= aml.len() {
                return None;
            }
            match aml[*idx] {
                0x00 => {
                    *idx += 1;
                    Some(0)
                }
                0x01 => {
                    *idx += 1;
                    Some(1)
                }
                0x0A => {
                    // BytePrefix
                    if *idx + 1 >= aml.len() {
                        return None;
                    }
                    let v = aml[*idx + 1] as u16;
                    *idx += 2;
                    Some(v)
                }
                0x0B => {
                    // WordPrefix
                    if *idx + 2 >= aml.len() {
                        return None;
                    }
                    let v = read_u16_le(aml, *idx + 1);
                    *idx += 3;
                    Some(v)
                }
                _ => None,
            }
        };
        let slp_a = parse_aml_int(&mut p)?;
        let slp_b = parse_aml_int(&mut p).unwrap_or(slp_a);
        return Some((slp_a, slp_b));
    }
    None
}

unsafe fn phys_slice(pa: u64, len: usize) -> Option<&'static [u8]> {
    if pa == 0 || len == 0 || pa > 0x0001_0000_0000_0000 {
        return None;
    }
    let va = phys_to_hhdm(pa) as *const u8;
    Some(slice::from_raw_parts(va, len))
}

unsafe fn read_sdt_slice(pa: u64) -> Option<&'static [u8]> {
    let hdr = phys_slice(pa, 36)?;
    let total_len = read_u32_le(hdr, 4) as usize;
    if total_len < 36 || total_len > 16 * 1024 * 1024 {
        return None;
    }
    phys_slice(pa, total_len)
}

unsafe fn scan_rsdp_range(start_pa: u64, len: usize) -> Option<u64> {
    let region = phys_slice(start_pa, len)?;
    let mut off = 0usize;
    while off + 20 <= region.len() {
        if &region[off..off + 8] == b"RSD PTR " && checksum_valid(&region[off..off + 20]) {
            let rev = region[off + 15];
            if rev >= 2 {
                if off + 36 <= region.len() {
                    let ext_len = read_u32_le(region, off + 20) as usize;
                    if ext_len >= 36
                        && off + ext_len <= region.len()
                        && checksum_valid(&region[off..off + ext_len])
                    {
                        return Some(start_pa + off as u64);
                    }
                }
            } else {
                return Some(start_pa + off as u64);
            }
        }
        off += 16;
    }
    None
}

unsafe fn find_rsdp() -> Option<u64> {
    // 1. Scan first 1 KiB of Extended BIOS Data Area (EBDA pointer at physical 0x040E).
    if let Some(bda) = phys_slice(0x040E, 2) {
        let ebda_seg = read_u16_le(bda, 0) as u64;
        let ebda_pa = ebda_seg << 4;
        if ebda_pa >= 0x400 && ebda_pa < 0xA_0000 {
            if let Some(pa) = scan_rsdp_range(ebda_pa, 1024) {
                return Some(pa);
            }
        }
    }
    // 2. Scan main BIOS ROM area 0xE0000..0x100000.
    scan_rsdp_range(0x000E_0000, 0x2_0000)
}

/// Scan BIOS/EBDA for ACPI RSDP and parse MADT, MCFG, and FADT/DSDT.
/// Must be called once on the BSP after HHDM is active and before SMP AP bring-up.
pub fn init() -> &'static AcpiInfo {
    let mut parsed = AcpiInfo::empty();

    unsafe {
        if let Some(rsdp_pa) = find_rsdp() {
            parsed.rsdp_pa = rsdp_pa;
            if let Some(rsdp) = phys_slice(rsdp_pa, 36) {
                parsed.revision = rsdp[15];
                let xsdt_pa = if parsed.revision >= 2 {
                    read_u64_le(rsdp, 24)
                } else {
                    0
                };
                let rsdt_pa = read_u32_le(rsdp, 16) as u64;

                let (root_pa, is_xsdt) = if xsdt_pa != 0 {
                    (xsdt_pa, true)
                } else {
                    (rsdt_pa, false)
                };

                if let Some(root) = read_sdt_slice(root_pa) {
                    if checksum_valid(root) {
                        let entry_size = if is_xsdt { 8 } else { 4 };
                        let mut off = 36usize;
                        while off + entry_size <= root.len() {
                            let tbl_pa = if is_xsdt {
                                read_u64_le(root, off)
                            } else {
                                read_u32_le(root, off) as u64
                            };
                            off += entry_size;
                            if let Some(tbl) = read_sdt_slice(tbl_pa) {
                                match &tbl[0..4] {
                                    b"APIC" => parse_madt(tbl, &mut parsed),
                                    b"MCFG" => parse_mcfg(tbl, &mut parsed),
                                    b"FACP" => {
                                        let dsdt_pa = parse_fadt(tbl, &mut parsed);
                                        if let Some(dsdt) = read_sdt_slice(dsdt_pa) {
                                            if let Some((a, b)) = parse_dsdt_s5(dsdt) {
                                                parsed.slp_typa = a;
                                                parsed.slp_typb = b;
                                                parsed.has_s5 = true;
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Ensure at least CPU 0 and default IOAPIC are recorded if ACPI was absent.
    if parsed.lapic_count == 0 {
        parsed.lapic_ids[0] = 0;
        parsed.lapic_count = 1;
    }
    if parsed.ioapic_count == 0 {
        parsed.ioapics[0] = IoApicDesc {
            id: 0,
            phys_addr: DEFAULT_IOAPIC_PA,
            gsi_base: 0,
        };
        parsed.ioapic_count = 1;
    }

    // SAFETY: single-threaded early boot initialization on BSP.
    unsafe {
        ACPI_INFO = parsed;
    }
    ACPI_INITIALIZED.store(true, Ordering::Release);
    info()
}

/// Power off QEMU / x86_64 machine via ISA debug-exit (`0xf4`), ACPI S5 PM1a, or q35/PIIX4 fallback.
pub fn poweroff() -> ! {
    unsafe {
        cli();
        // 1. QEMU isa-debug-exit (`-device isa-debug-exit,iobase=0xf4,iosize=0x04`):
        // writing 0 causes QEMU to exit cleanly with status (0 << 1) | 1 = 1.
        outl(ISA_DEBUG_EXIT_PORT, 0);

        // 2. ACPI FADT S5 sleep transition if parsed.
        if ACPI_INITIALIZED.load(Ordering::Acquire) {
            let acpi = info();
            if acpi.pm1a_cnt_blk != 0 {
                let val_a = ((acpi.slp_typa & 0x7) << 10) | (1 << 13);
                outw(acpi.pm1a_cnt_blk, val_a);
            }
            if acpi.pm1b_cnt_blk != 0 {
                let val_b = ((acpi.slp_typb & 0x7) << 10) | (1 << 13);
                outw(acpi.pm1b_cnt_blk, val_b);
            }
        }

        // 3. QEMU q35 / Bochs / PIIX4 ACPI shutdown fallbacks.
        outw(0x0604, 0x2000);
        outw(0xB004, 0x2000);
        outw(0x4004, 0x3400);

        loop {
            hlt();
        }
    }
}
