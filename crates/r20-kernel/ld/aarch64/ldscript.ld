/*
 * R20 linker script for AArch64 (QEMU virt)
 *
 * Physical load address (LMA): 0x40080000 (standard QEMU virt DRAM 0x40000000 + 512 KiB)
 * Virtual link address (VMA):  0xFFFF800040080000 (TTBR1 higher-half)
 * Higher-Half Direct Map:      0xFFFF800000000000
 */

OUTPUT_ARCH(aarch64)
ENTRY(_start)

PROVIDE(PHYS_BASE = 0x40080000);
PROVIDE(HHDM_BASE = 0xFFFF800000000000);
PROVIDE(VIRT_BASE = 0xFFFF800040080000);
LOAD_DELTA = VIRT_BASE - PHYS_BASE;

PHDRS
{
    text   PT_LOAD FLAGS(5 /* R-X */);
    rodata PT_LOAD FLAGS(4 /* R-- */);
    data   PT_LOAD FLAGS(6 /* RW- */);
}

SECTIONS
{
    . = VIRT_BASE;
    __text_start = .;

    .text : AT(ADDR(.text) - LOAD_DELTA) {
        KEEP(*(.text.entry))
        *(.text .text.*)
    } :text

    . = ALIGN(4096);
    __rodata_start = .;
    .rodata : AT(ADDR(.rodata) - LOAD_DELTA) {
        *(.rodata .rodata.*)
        . = ALIGN(8);
        __start___ex_table = .;
        __ex_table_start = .;
        KEEP(*(.ex_table .ex_table.* __ex_table))
        __stop___ex_table = .;
        __ex_table_end = .;
    } :rodata

    . = ALIGN(4096);
    __data_start = .;
    .data : AT(ADDR(.data) - LOAD_DELTA) {
        *(.data .data.*)
        *(.sdata .sdata.*)
        *(.got .got.*)
    } :data

    . = ALIGN(4096);
    .bss (NOLOAD) : AT(ADDR(.bss) - LOAD_DELTA) {
        _bss_start = .;
        KEEP(*(.bss.stack))
        . = ALIGN(4096);
        *(.bss .bss.*)
        *(.sbss .sbss.*)
        *(COMMON)
        . = ALIGN(4096);
        _bss_end = .;
    } :data

    _end = .;
    _start_pa = _start - LOAD_DELTA;
    _kernel_pa_start = PHYS_BASE;
    _kernel_pa_end = _end - LOAD_DELTA;

    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment)
        *(.note*)
        *(.gnu.hash)
    }
}
