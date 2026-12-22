//! System, time, entropy, reboot/poweroff, CPU ID, and `io_uring` syscall handlers.

use alloc::vec;
use core::sync::atomic::{AtomicU64, Ordering};

use r20_core::addr::VirtAddr;
use r20_core::errno::{Errno, SysResult};
use r20_core::hal::ArchKind;
use r20_core::services::KernelServices;
use r20_core::time::{ClockId, Timespec, Timeval, NSEC_PER_SEC};

use crate::process::{
    current_clock_timespec, get_domainname, get_hostname, monotonic_now_ns, set_domainname,
    set_hostname,
};
use crate::types::{
    SysInfo, UtsName, LINUX_REBOOT_CMD_CAD_OFF, LINUX_REBOOT_CMD_CAD_ON, LINUX_REBOOT_CMD_HALT,
    LINUX_REBOOT_CMD_POWER_OFF, LINUX_REBOOT_CMD_RESTART, LINUX_REBOOT_CMD_RESTART2,
    LINUX_REBOOT_MAGIC1, LINUX_REBOOT_MAGIC2, LINUX_REBOOT_MAGIC2A, LINUX_REBOOT_MAGIC2B,
    LINUX_REBOOT_MAGIC2C, TIMER_ABSTIME,
};
use crate::usercopy::{copy_from_user, copy_to_user, read_user_val, write_user_val};

static PRNG_STATE: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);

#[inline(always)]
fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Generate a 64-bit SplitMix64 entropy word mixed with hardware ticks.
pub fn next_random_u64() -> u64 {
    let tick_mix = KernelServices::hal().map(|h| h.ticks()).unwrap_or(0);
    let z = PRNG_STATE
        .fetch_add(0x9e37_79b9_7f4a_7c15 ^ tick_mix.rotate_left(17), Ordering::Relaxed)
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    splitmix64_mix(z)
}

pub fn fill_random_bytes(dst: &mut [u8]) {
    if dst.is_empty() {
        return;
    }
    // Single hardware tick sample + single atomic RMW per call (eliminates N per-word atomics).
    let words = ((dst.len() + 7) / 8) as u64;
    let tick_mix = KernelServices::hal().map(|h| h.ticks()).unwrap_or(0);
    let step = 0x9e37_79b9_7f4a_7c15u64;
    let mut state = PRNG_STATE
        .fetch_add(step.wrapping_mul(words) ^ tick_mix.rotate_left(17), Ordering::Relaxed)
        .wrapping_add(step);
    let mut chunks = dst.chunks_exact_mut(8);
    for chunk in &mut chunks {
        chunk.copy_from_slice(&splitmix64_mix(state).to_le_bytes());
        state = state.wrapping_add(step);
    }
    let rem = chunks.into_remainder();
    if !rem.is_empty() {
        let word = splitmix64_mix(state).to_le_bytes();
        rem.copy_from_slice(&word[..rem.len()]);
    }
}

// =============================================================================
// Clocks & Sleep
// =============================================================================

pub fn sys_clock_gettime(clockid: i32, tp_ptr: usize) -> SysResult<usize> {
    let clock = ClockId::from_i32(clockid).ok_or(Errno::EINVAL)?;
    let ts = current_clock_timespec(clock);
    write_user_val(VirtAddr::new(tp_ptr as u64), &ts)?;
    Ok(0)
}

pub fn sys_clock_getres(clockid: i32, res_ptr: usize) -> SysResult<usize> {
    let _clock = ClockId::from_i32(clockid).ok_or(Errno::EINVAL)?;
    if res_ptr != 0 {
        let res = Timespec::new(0, 1);
        write_user_val(VirtAddr::new(res_ptr as u64), &res)?;
    }
    Ok(0)
}

pub fn sys_clock_settime(clockid: i32, tp_ptr: usize) -> SysResult<usize> {
    let clock = ClockId::from_i32(clockid).ok_or(Errno::EINVAL)?;
    let ts: Timespec = read_user_val(VirtAddr::new(tp_ptr as u64))?;
    if !ts.is_valid() {
        return Err(Errno::EINVAL);
    }
    if matches!(clock, ClockId::Realtime | ClockId::RealtimeCoarse) {
        let ticks = KernelServices::hal().map(|h| h.ticks()).unwrap_or(0);
        KernelServices::update_vdso(|d| {
            d.real_sec = ts.tv_sec;
            d.real_nsec = ts.tv_nsec;
            d.cycle_last = ticks;
        });
    }
    Ok(0)
}

pub fn sys_clock_nanosleep(
    clockid: i32,
    flags: u32,
    req_ptr: usize,
    rem_ptr: usize,
) -> SysResult<usize> {
    let clock = ClockId::from_i32(clockid).ok_or(Errno::EINVAL)?;
    let req: Timespec = read_user_val(VirtAddr::new(req_ptr as u64))?;
    if !req.is_valid() {
        return Err(Errno::EINVAL);
    }
    let sleep_ns = if (flags & TIMER_ABSTIME) != 0 {
        let now = current_clock_timespec(clock).to_nanos();
        req.to_nanos().saturating_sub(now)
    } else {
        req.to_nanos()
    };

    if sleep_ns > 0 {
        if let Some(sched) = KernelServices::sched() {
            sched.sleep_ns(sleep_ns)?;
        }
    }
    if rem_ptr != 0 && (flags & TIMER_ABSTIME) == 0 {
        write_user_val(VirtAddr::new(rem_ptr as u64), &Timespec::ZERO)?;
    }
    Ok(0)
}

pub fn sys_nanosleep(req_ptr: usize, rem_ptr: usize) -> SysResult<usize> {
    sys_clock_nanosleep(ClockId::Monotonic as i32, 0, req_ptr, rem_ptr)
}

pub fn sys_gettimeofday(tv_ptr: usize, tz_ptr: usize) -> SysResult<usize> {
    if tv_ptr != 0 {
        let ts = current_clock_timespec(ClockId::Realtime);
        let tv = Timeval::from_timespec(ts);
        write_user_val(VirtAddr::new(tv_ptr as u64), &tv)?;
    }
    if tz_ptr != 0 {
        let tz = [0i32; 2];
        write_user_val(VirtAddr::new(tz_ptr as u64), &tz)?;
    }
    Ok(0)
}

pub fn sys_time(tloc_ptr: usize) -> SysResult<usize> {
    let sec = current_clock_timespec(ClockId::Realtime).tv_sec;
    if tloc_ptr != 0 {
        write_user_val(VirtAddr::new(tloc_ptr as u64), &sec)?;
    }
    Ok(sec as usize)
}

// =============================================================================
// Uname, Hostname, Sysinfo, Getrandom, Reboot, Getcpu
// =============================================================================

pub fn sys_uname(arch: ArchKind, buf_ptr: usize) -> SysResult<usize> {
    let mut u = UtsName::for_arch(arch);
    let host = get_hostname();
    let hb = host.as_bytes();
    let hn = hb.len().min(64);
    u.nodename.fill(0);
    u.nodename[..hn].copy_from_slice(&hb[..hn]);

    let dom = get_domainname();
    let db = dom.as_bytes();
    let dn = db.len().min(64);
    u.domainname.fill(0);
    u.domainname[..dn].copy_from_slice(&db[..dn]);

    write_user_val(VirtAddr::new(buf_ptr as u64), &u)?;
    Ok(0)
}

pub fn sys_sethostname(name_ptr: usize, len: usize) -> SysResult<usize> {
    if len > 64 {
        return Err(Errno::EINVAL);
    }
    let mut buf = vec![0u8; len];
    if len > 0 {
        copy_from_user(&mut buf, VirtAddr::new(name_ptr as u64))?;
    }
    let s = core::str::from_utf8(&buf).map_err(|_| Errno::EINVAL)?;
    set_hostname(s);
    Ok(0)
}

pub fn sys_setdomainname(name_ptr: usize, len: usize) -> SysResult<usize> {
    if len > 64 {
        return Err(Errno::EINVAL);
    }
    let mut buf = vec![0u8; len];
    if len > 0 {
        copy_from_user(&mut buf, VirtAddr::new(name_ptr as u64))?;
    }
    let s = core::str::from_utf8(&buf).map_err(|_| Errno::EINVAL)?;
    set_domainname(s);
    Ok(0)
}

pub fn sys_sysinfo(info_ptr: usize) -> SysResult<usize> {
    let uptime_sec = (monotonic_now_ns() / NSEC_PER_SEC) as i64;
    let (totalram, freeram) = KernelServices::frame_alloc()
        .map(|fa| {
            let st = fa.stats();
            (st.allocated_bytes + st.free_bytes, st.free_bytes)
        })
        .unwrap_or((512 * 1024 * 1024, 256 * 1024 * 1024));
    let procs = KernelServices::sched()
        .map(|s| s.task_count().min(u16::MAX as usize) as u16)
        .unwrap_or(1);

    let info = SysInfo {
        uptime: uptime_sec,
        loads: [0, 0, 0],
        totalram,
        freeram,
        sharedram: 0,
        bufferram: 0,
        totalswap: 0,
        freeswap: 0,
        procs,
        pad: 0,
        _pad2: 0,
        totalhigh: 0,
        freehigh: 0,
        mem_unit: 1,
        _pad3: 0,
    };
    write_user_val(VirtAddr::new(info_ptr as u64), &info)?;
    Ok(0)
}

pub fn sys_getrandom(buf_ptr: usize, buflen: usize, flags: u32) -> SysResult<usize> {
    // GRND_NONBLOCK = 1, GRND_RANDOM = 2, GRND_INSECURE = 4
    if (flags & !0x7) != 0 {
        return Err(Errno::EINVAL);
    }
    if buflen == 0 {
        return Ok(0);
    }
    let len = buflen.min(1024 * 1024);
    const STACK_RAND: usize = 512;
    if len <= STACK_RAND {
        let mut sbuf = [0u8; STACK_RAND];
        fill_random_bytes(&mut sbuf[..len]);
        copy_to_user(VirtAddr::new(buf_ptr as u64), &sbuf[..len])?;
        return Ok(len);
    }
    let mut kbuf = vec![0u8; len];
    fill_random_bytes(&mut kbuf);
    copy_to_user(VirtAddr::new(buf_ptr as u64), &kbuf)?;
    Ok(len)
}

pub fn sys_reboot(magic1: u32, magic2: u32, cmd: u32, _arg: usize) -> SysResult<usize> {
    let valid_magic2 = matches!(
        magic2,
        LINUX_REBOOT_MAGIC2
            | LINUX_REBOOT_MAGIC2A
            | LINUX_REBOOT_MAGIC2B
            | LINUX_REBOOT_MAGIC2C
    );
    if magic1 != LINUX_REBOOT_MAGIC1 || !valid_magic2 {
        return Err(Errno::EINVAL);
    }
    match cmd {
        LINUX_REBOOT_CMD_CAD_ON | LINUX_REBOOT_CMD_CAD_OFF => Ok(0),
        LINUX_REBOOT_CMD_POWER_OFF
        | LINUX_REBOOT_CMD_HALT
        | LINUX_REBOOT_CMD_RESTART
        | LINUX_REBOOT_CMD_RESTART2 => {
            // Flush all mounted writable filesystems (ext4 desktop rootfs) and block devices
            // cleanly before powering off.
            if let Some(vfs) = KernelServices::vfs() {
                let _ = vfs.sync_all();
            }
            for dev in KernelServices::block_devices() {
                let _ = dev.flush();
            }
            if let Some(hal) = KernelServices::hal() {
                hal.poweroff();
            }
            Ok(0)
        }
        _ => Err(Errno::EINVAL),
    }
}

pub fn sys_getcpu(cpu_ptr: usize, node_ptr: usize, _tcache_ptr: usize) -> SysResult<usize> {
    let cpu = KernelServices::hal().map(|h| h.cpu_id() as u32).unwrap_or(0);
    if cpu_ptr != 0 {
        write_user_val(VirtAddr::new(cpu_ptr as u64), &cpu)?;
    }
    if node_ptr != 0 {
        let node: u32 = 0;
        write_user_val(VirtAddr::new(node_ptr as u64), &node)?;
    }
    Ok(0)
}

// =============================================================================
// io_uring Syscalls
// =============================================================================

pub fn sys_io_uring_setup(entries: u32, params_ptr: usize) -> SysResult<usize> {
    crate::io_uring::sys_io_uring_setup(entries, params_ptr)
}

pub fn sys_io_uring_enter(
    fd: i32,
    to_submit: u32,
    min_complete: u32,
    flags: u32,
    sig_ptr: usize,
    sigsz: usize,
) -> SysResult<usize> {
    crate::io_uring::sys_io_uring_enter(fd, to_submit, min_complete, flags, sig_ptr, sigsz)
}

pub fn sys_io_uring_register(
    fd: i32,
    opcode: u32,
    arg_ptr: usize,
    nr_args: u32,
) -> SysResult<usize> {
    crate::io_uring::sys_io_uring_register(fd, opcode, arg_ptr, nr_args)
}
