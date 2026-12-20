/*
 * R20 linker script for x86_64 (QEMU q35)
 *
 * Physical load address (LMA): 0x02000000
 * Virtual link address (VMA):  0xFFFFFFFF82000000 (top-2GiB window required by -C code-model=kernel)
 * Higher-Half Direct Map (HHDM): 0xFFFF800000000000
 */

OUTPUT_ARCH(i386:x86-64)
ENTRY(_start)

PROVIDE(PHYS_BASE = 0x02000000);
PROVIDE(VIRT_BASE = 0xFFFFFFFF82000000);
PROVIDE(HHDM_BASE = 0xFFFF800000000000);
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
        KEEP(*(.multiboot))
        KEEP(*(.text.entry))
        *(.text .text.*)
    } :text

    . = ALIGN(4096);
    __rodata_start = .;
    .rodata : AT(ADDR(.rodata) - LOAD_DELTA) {
        KEEP(*(.rodata.ap_trampoline))
        *(.rodata .rodata.*)
        . = ALIGN(8);
        __ex_table_start = .;
        KEEP(*(.ex_table .ex_table.* __ex_table))
        __ex_table_end = .;
    } :rodata

    . = ALIGN(4096);
    __data_start = .;
    .data : AT(ADDR(.data) - LOAD_DELTA) {
        *(.data .data.*)
        *(.sdata .sdata.*)
        *(.got .got.*)
        _data_end = .;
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
    _kernel_load_end = _data_end - LOAD_DELTA;
    _bss_start_pa = _bss_start - LOAD_DELTA;
    _bss_end_pa = _bss_end - LOAD_DELTA;
    _kernel_pa_end = _end - LOAD_DELTA;

    /DISCARD/ : {
        *(.eh_frame .eh_frame_hdr)
        *(.comment)
        *(.note .note.*)
        *(.gnu.hash)
    }
}
