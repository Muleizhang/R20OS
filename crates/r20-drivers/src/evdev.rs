//! Standard Linux `evdev` character device (`/dev/input/event0`, `/dev/input/event1`, ...)
//! implementing `r20_core::vfs_iface::FileOps` and `r20_core::dev_iface::InputDevice`,
//! with full libinput/wlroots/udev ioctl & sysfs capability bitmap support.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::mem::size_of;
use core::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use r20_core::dev_iface::{
    CharDevice, InputDevice, InputEvent, InputSysfsCaps, EV_ABS, EV_KEY, EV_REL, EV_SYN,
};
use r20_core::errno::{Errno, SysResult};
use r20_core::services::KernelServices;
use r20_core::sync::{IrqSpinLock, LockRank, PollEvents, RingBuf, WaitQueue};
use r20_core::time::ClockId;
use r20_core::vfs_iface::{makedev, FileMode, FileOps, KStat, OpenFlags};

use crate::usercopy::{copy_to_user_bytes, read_user_struct, write_user_struct};

/// Linux evdev protocol version (`0x010001` = 1.0.1).
pub const EV_VERSION: i32 = 0x010001;

/// Additional Linux `EV_*` event types for complete keyboard/pointer capabilities.
pub const EV_MSC: u16 = 0x04;
pub const EV_SW: u16 = 0x05;
pub const EV_LED: u16 = 0x11;
pub const EV_REP: u16 = 0x14;

/// Common Linux input bus types (`BUS_*`).
pub const BUS_PCI: u16 = 0x01;
pub const BUS_VIRTUAL: u16 = 0x06;
pub const BUS_VIRTIO: u16 = 0x06;

/// Common Linux key/button/axis/misc/led codes for keyboard & mouse capability bitmaps.
pub const KEY_ESC: u16 = 1;
pub const KEY_ENTER: u16 = 28;
pub const KEY_A: u16 = 30;
pub const KEY_COMPOSE: u16 = 127;
pub const BTN_LEFT: u16 = 0x110;
pub const BTN_RIGHT: u16 = 0x111;
pub const BTN_MIDDLE: u16 = 0x112;
pub const REL_X: u16 = 0x00;
pub const REL_Y: u16 = 0x01;
pub const REL_WHEEL: u16 = 0x08;
pub const ABS_X: u16 = 0x00;
pub const ABS_Y: u16 = 0x01;
pub const MSC_SCAN: u16 = 0x04;
pub const LED_NUML: u16 = 0x00;
pub const LED_CAPSL: u16 = 0x01;
pub const LED_SCROLLL: u16 = 0x02;
pub const REP_DELAY: u16 = 0x00;
pub const REP_PERIOD: u16 = 0x01;
pub const SYN_REPORT: u16 = 0;
pub const SYN_DROPPED: u16 = 3;

/// Linux `INPUT_PROP_*` device property bits.
pub const INPUT_PROP_POINTER: u16 = 0x00;
pub const INPUT_PROP_DIRECT: u16 = 0x01;

/// Default Linux keyboard auto-repeat settings (`[delay_ms, period_ms]`).
pub const DEFAULT_REP_DELAY_MS: u32 = 250;
pub const DEFAULT_REP_PERIOD_MS: u32 = 33;

/// Linux `struct input_id` (8 bytes, zero implicit padding).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct InputId {
    pub bustype: u16,
    pub vendor: u16,
    pub product: u16,
    pub version: u16,
}
const _: () = assert!(size_of::<InputId>() == 8);

/// Linux `struct input_absinfo` (24 bytes, zero implicit padding).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct InputAbsInfo {
    pub value: i32,
    pub minimum: i32,
    pub maximum: i32,
    pub fuzz: i32,
    pub flat: i32,
    pub resolution: i32,
}
const _: () = assert!(size_of::<InputAbsInfo>() == 24);

// Standard Linux evdev ioctl helpers (`type = 'E' = 0x45`).
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

pub const fn evioc_r(nr: u32, size: usize) -> usize {
    ((IOC_READ << 30) | ((size as u32) << 16) | ((b'E' as u32) << 8) | nr) as usize
}

pub const fn evioc_w(nr: u32, size: usize) -> usize {
    ((IOC_WRITE << 30) | ((size as u32) << 16) | ((b'E' as u32) << 8) | nr) as usize
}

pub const EVIOCGVERSION: usize = evioc_r(0x01, size_of::<i32>());
pub const EVIOCGID: usize = evioc_r(0x02, size_of::<InputId>());
pub const EVIOCGREP: usize = evioc_r(0x03, size_of::<[u32; 2]>());
pub const EVIOCSREP: usize = evioc_w(0x03, size_of::<[u32; 2]>());
pub const EVIOCGRAB: usize = evioc_w(0x90, size_of::<i32>());
pub const EVIOCREVOKE: usize = evioc_w(0x91, size_of::<i32>());
pub const EVIOCSCLOCKID: usize = evioc_w(0xA0, size_of::<i32>());

pub const fn eviocgname(len: usize) -> usize {
    evioc_r(0x06, len)
}
pub const fn eviocgphys(len: usize) -> usize {
    evioc_r(0x07, len)
}
pub const fn eviocguniq(len: usize) -> usize {
    evioc_r(0x08, len)
}
pub const fn eviocgprop(len: usize) -> usize {
    evioc_r(0x09, len)
}
pub const fn eviocgkey(len: usize) -> usize {
    evioc_r(0x18, len)
}
pub const fn eviocgled(len: usize) -> usize {
    evioc_r(0x19, len)
}
pub const fn eviocgsw(len: usize) -> usize {
    evioc_r(0x1B, len)
}
pub const fn eviocgbit(ev: u32, len: usize) -> usize {
    evioc_r(0x20 + (ev & 0x1F), len)
}
pub const fn eviocgabs(abs: u32) -> usize {
    evioc_r(0x40 + (abs & 0x3F), size_of::<InputAbsInfo>())
}

const _: () = assert!(EVIOCGVERSION == 0x8004_4501);
const _: () = assert!(EVIOCGID == 0x8008_4502);
const _: () = assert!(EVIOCGREP == 0x8008_4503);
const _: () = assert!(EVIOCSREP == 0x4008_4503);
const _: () = assert!(eviocgkey(16) == 0x8010_4518);
const _: () = assert!(eviocgled(8) == 0x8008_4519);
const _: () = assert!(eviocgsw(8) == 0x8008_451B);
const _: () = assert!(eviocgabs(0) == 0x8018_4540);
const _: () = assert!(EVIOCGRAB == 0x4004_4590);
const _: () = assert!(EVIOCREVOKE == 0x4004_4591);
const _: () = assert!(EVIOCSCLOCKID == 0x4004_45A0);

/// Capability metadata for an [`EvdevDevice`].
#[derive(Clone, Debug)]
pub struct EvdevCaps {
    pub name: String,
    pub phys: String,
    pub id: InputId,
    /// Bitmask of supported `EV_*` event types (`ev == 0` in `EVIOCGBIT`).
    pub ev_bits: Vec<u8>,
    /// Bitmasks per event type (`EV_KEY`, `EV_REL`, `EV_ABS`, `EV_MSC`, `EV_SW`, `EV_LED`, `EV_REP`).
    pub type_bits: BTreeMap<u16, Vec<u8>>,
    /// Absolute axis descriptors (`ABS_X`, `ABS_Y`, ...).
    pub abs_info: BTreeMap<u16, InputAbsInfo>,
    /// Optional hardware `INPUT_PROP_*` bitmask (e.g. from `VIRTIO_INPUT_CFG_PROP_BITS`).
    pub prop_bits: Vec<u8>,
}

impl EvdevCaps {
    pub fn set_bit(bits: &mut Vec<u8>, code: u16) {
        let byte_idx = (code as usize) / 8;
        let bit_idx = (code as usize) % 8;
        if bits.len() <= byte_idx {
            bits.resize(byte_idx + 1, 0);
        }
        bits[byte_idx] |= 1u8 << bit_idx;
    }

    pub fn keyboard(name: impl Into<String>, phys: impl Into<String>) -> Self {
        let mut ev_bits = vec![0u8; 4];
        Self::set_bit(&mut ev_bits, EV_SYN);
        Self::set_bit(&mut ev_bits, EV_KEY);
        Self::set_bit(&mut ev_bits, EV_MSC);
        Self::set_bit(&mut ev_bits, EV_LED);
        Self::set_bit(&mut ev_bits, EV_REP);

        let mut key_bits = vec![0u8; 96];
        for code in KEY_ESC..=248u16 {
            Self::set_bit(&mut key_bits, code);
        }
        let mut msc_bits = vec![0u8; 2];
        Self::set_bit(&mut msc_bits, MSC_SCAN);
        let mut led_bits = vec![0u8; 2];
        Self::set_bit(&mut led_bits, LED_NUML);
        Self::set_bit(&mut led_bits, LED_CAPSL);
        Self::set_bit(&mut led_bits, LED_SCROLLL);
        let mut rep_bits = vec![0u8; 2];
        Self::set_bit(&mut rep_bits, REP_DELAY);
        Self::set_bit(&mut rep_bits, REP_PERIOD);

        let mut type_bits = BTreeMap::new();
        type_bits.insert(EV_KEY, key_bits);
        type_bits.insert(EV_MSC, msc_bits);
        type_bits.insert(EV_LED, led_bits);
        type_bits.insert(EV_REP, rep_bits);

        Self {
            name: name.into(),
            phys: phys.into(),
            id: InputId {
                bustype: BUS_VIRTIO,
                vendor: 0x1AF4,
                product: 0x0001,
                version: 0x0001,
            },
            ev_bits,
            type_bits,
            abs_info: BTreeMap::new(),
            prop_bits: Vec::new(),
        }
    }

    pub fn mouse(name: impl Into<String>, phys: impl Into<String>) -> Self {
        let mut ev_bits = vec![0u8; 4];
        Self::set_bit(&mut ev_bits, EV_SYN);
        Self::set_bit(&mut ev_bits, EV_KEY);
        Self::set_bit(&mut ev_bits, EV_REL);
        Self::set_bit(&mut ev_bits, EV_ABS);

        let mut key_bits = vec![0u8; 96];
        Self::set_bit(&mut key_bits, BTN_LEFT);
        Self::set_bit(&mut key_bits, BTN_RIGHT);
        Self::set_bit(&mut key_bits, BTN_MIDDLE);

        let mut rel_bits = vec![0u8; 4];
        Self::set_bit(&mut rel_bits, REL_X);
        Self::set_bit(&mut rel_bits, REL_Y);
        Self::set_bit(&mut rel_bits, REL_WHEEL);

        let mut abs_bits = vec![0u8; 8];
        Self::set_bit(&mut abs_bits, ABS_X);
        Self::set_bit(&mut abs_bits, ABS_Y);

        let mut type_bits = BTreeMap::new();
        type_bits.insert(EV_KEY, key_bits);
        type_bits.insert(EV_REL, rel_bits);
        type_bits.insert(EV_ABS, abs_bits);

        let mut abs_info = BTreeMap::new();
        abs_info.insert(
            ABS_X,
            InputAbsInfo {
                value: 0,
                minimum: 0,
                maximum: 32767,
                fuzz: 0,
                flat: 0,
                resolution: 0,
            },
        );
        abs_info.insert(
            ABS_Y,
            InputAbsInfo {
                value: 0,
                minimum: 0,
                maximum: 32767,
                fuzz: 0,
                flat: 0,
                resolution: 0,
            },
        );

        Self {
            name: name.into(),
            phys: phys.into(),
            id: InputId {
                bustype: BUS_VIRTIO,
                vendor: 0x1AF4,
                product: 0x0002,
                version: 0x0001,
            },
            ev_bits,
            type_bits,
            abs_info,
            prop_bits: vec![1u8 << INPUT_PROP_POINTER, 0, 0, 0],
        }
    }

    /// Format a little-endian byte bitmap into Linux sysfs `/sys/class/input/inputN/capabilities/*`
    /// 64-bit word format (MSB-word first, space-separated lowercase hex, no leading zero words).
    pub fn format_sysfs_bitmap(bits: &[u8]) -> String {
        if bits.is_empty() {
            return String::from("0");
        }
        let num_words = (bits.len() + 7) / 8;
        let mut words = Vec::with_capacity(num_words);
        for w in 0..num_words {
            let mut val = 0u64;
            for b in 0..8 {
                let idx = w * 8 + b;
                if idx < bits.len() {
                    val |= (bits[idx] as u64) << (b * 8);
                }
            }
            words.push(val);
        }
        while words.len() > 1 && *words.last().unwrap() == 0 {
            words.pop();
        }
        let mut out = String::new();
        for (i, &w) in words.iter().rev().enumerate() {
            if i == 0 {
                out.push_str(&format!("{:x}", w));
            } else {
                out.push_str(&format!(" {:016x}", w));
            }
        }
        out
    }

    /// Sysfs capability bitmap string for `capabilities/ev`.
    pub fn sysfs_ev_bitmap(&self) -> String {
        Self::format_sysfs_bitmap(&self.ev_bits)
    }

    /// Sysfs capability bitmap string for `capabilities/key`.
    pub fn sysfs_key_bitmap(&self) -> String {
        let bits = self.type_bits.get(&EV_KEY).map(|v| v.as_slice()).unwrap_or(&[]);
        Self::format_sysfs_bitmap(bits)
    }

    /// Sysfs capability bitmap string for `capabilities/rel`.
    pub fn sysfs_rel_bitmap(&self) -> String {
        let bits = self.type_bits.get(&EV_REL).map(|v| v.as_slice()).unwrap_or(&[]);
        Self::format_sysfs_bitmap(bits)
    }

    /// Sysfs capability bitmap string for `capabilities/abs`.
    pub fn sysfs_abs_bitmap(&self) -> String {
        let bits = self.type_bits.get(&EV_ABS).map(|v| v.as_slice()).unwrap_or(&[]);
        Self::format_sysfs_bitmap(bits)
    }

    /// Linux `INPUT_PROP_*` property bitmap (from hardware config or inferred from capabilities).
    pub fn prop_bits(&self) -> Vec<u8> {
        if !self.prop_bits.is_empty() && self.prop_bits.iter().any(|&b| b != 0) {
            let mut out = self.prop_bits.clone();
            if out.len() < 4 {
                out.resize(4, 0);
            }
            return out;
        }
        let mut p = vec![0u8; 4];
        if self.type_bits.contains_key(&EV_REL) || self.type_bits.contains_key(&EV_ABS) {
            p[0] |= 1 << INPUT_PROP_POINTER;
        }
        p
    }

    /// Sysfs capability bitmap string for `properties`.
    pub fn sysfs_prop_bitmap(&self) -> String {
        Self::format_sysfs_bitmap(&self.prop_bits())
    }

    /// Convert capabilities and `input_id` into `r20_core::dev_iface::InputSysfsCaps`.
    pub fn to_sysfs_caps(&self) -> InputSysfsCaps {
        InputSysfsCaps {
            ev: self.sysfs_ev_bitmap(),
            key: self.sysfs_key_bitmap(),
            rel: self.sysfs_rel_bitmap(),
            abs: self.sysfs_abs_bitmap(),
            prop: self.sysfs_prop_bitmap(),
            bustype: self.id.bustype,
            vendor: self.id.vendor,
            product: self.id.product,
            version: self.id.version,
        }
    }
}

/// Optional hardware poller hooked by `VirtioInput` so `read`/`poll` drain VirtIO rings.
pub trait InputHardwarePoller: Send + Sync {
    fn poll_hardware(&self) -> usize;
}

const EVDEV_RING_CAP: usize = 256;
const KEY_STATE_BYTES: usize = 96; // covers key codes 0..768
const LED_STATE_BYTES: usize = 8; // covers LED codes 0..64
const SW_STATE_BYTES: usize = 8; // covers SW codes 0..64

/// Push `ev` into `ring`, emitting a single `EV_SYN / SYN_DROPPED` marker on overflow so
/// `libevdev`/`libinput` resynchronize live key and axis states cleanly.
fn push_ring_with_syn_dropped(ring: &mut RingBuf<InputEvent>, dropped: &mut bool, ev: InputEvent) {
    if ring.is_full() {
        if let Some(old) = ring.pop() {
            if old.kind == EV_SYN && old.code == SYN_DROPPED {
                *dropped = false;
            }
        }
        if !*dropped {
            *dropped = true;
            let _ = ring.pop();
            let _ = ring.push(InputEvent {
                tv_sec: ev.tv_sec,
                tv_usec: ev.tv_usec,
                kind: EV_SYN,
                code: SYN_DROPPED,
                value: 0,
            });
        }
    } else {
        *dropped = false;
    }
    let _ = ring.push(ev);
}

struct ClientRingState {
    ring: RingBuf<InputEvent>,
    dropped: bool,
}

struct EvdevClientInner {
    id: u64,
    ring: IrqSpinLock<ClientRingState>,
    waitq: WaitQueue,
    flags: IrqSpinLock<OpenFlags>,
    clock_id: AtomicI32,
    revoked: AtomicBool,
}

impl EvdevClientInner {
    fn new(id: u64, flags: OpenFlags) -> Self {
        Self {
            id,
            ring: IrqSpinLock::with_rank(
                ClientRingState {
                    ring: RingBuf::with_capacity(EVDEV_RING_CAP),
                    dropped: false,
                },
                LockRank::File,
            ),
            waitq: WaitQueue::new(),
            flags: IrqSpinLock::with_rank(flags, LockRank::File),
            clock_id: AtomicI32::new(ClockId::Monotonic as i32),
            revoked: AtomicBool::new(false),
        }
    }
}

struct EvdevState {
    ring: RingBuf<InputEvent>,
    ring_dropped: bool,
    /// Exclusive grab owner (`Some(0)` = default handle, `Some(id)` = `EvdevClient`).
    grabbed_by: Option<u64>,
    clock_id: i32,
    key_state: [u8; KEY_STATE_BYTES],
    led_state: [u8; LED_STATE_BYTES],
    sw_state: [u8; SW_STATE_BYTES],
    abs_info: BTreeMap<u16, InputAbsInfo>,
    rep: [u32; 2],
    poller: Option<Arc<dyn InputHardwarePoller>>,
    clients: Vec<Weak<EvdevClientInner>>,
    next_client_id: u64,
}

/// Linux `/dev/input/eventN` device implementing `FileOps` and `InputDevice`, with per-open
/// [`EvdevClient`] fan-out queues so concurrent clients never steal events from each other.
pub struct EvdevDevice {
    minor: u32,
    uniq: String,
    caps: EvdevCaps,
    state: IrqSpinLock<EvdevState>,
    waitq: WaitQueue,
    open_flags: IrqSpinLock<OpenFlags>,
}

impl EvdevDevice {
    pub fn new(minor: u32, caps: EvdevCaps) -> Self {
        let abs_info = caps.abs_info.clone();
        Self {
            minor,
            uniq: format!("r20-input-{}", minor),
            caps,
            state: IrqSpinLock::with_rank(
                EvdevState {
                    ring: RingBuf::with_capacity(EVDEV_RING_CAP),
                    ring_dropped: false,
                    grabbed_by: None,
                    clock_id: ClockId::Monotonic as i32,
                    key_state: [0u8; KEY_STATE_BYTES],
                    led_state: [0u8; LED_STATE_BYTES],
                    sw_state: [0u8; SW_STATE_BYTES],
                    abs_info,
                    rep: [DEFAULT_REP_DELAY_MS, DEFAULT_REP_PERIOD_MS],
                    poller: None,
                    clients: Vec::new(),
                    next_client_id: 1,
                },
                LockRank::File,
            ),
            waitq: WaitQueue::new(),
            open_flags: IrqSpinLock::with_rank(OpenFlags::O_RDWR, LockRank::File),
        }
    }

    pub fn new_keyboard(minor: u32, name: impl Into<String>) -> Self {
        let phys = format!("r20/input{}", minor);
        Self::new(minor, EvdevCaps::keyboard(name, phys))
    }

    pub fn new_mouse(minor: u32, name: impl Into<String>) -> Self {
        let phys = format!("r20/input{}", minor);
        Self::new(minor, EvdevCaps::mouse(name, phys))
    }

    /// Open an independent per-FD [`EvdevClient`] with its own event ring, `O_NONBLOCK` flag,
    /// clock source, and `EVIOCREVOKE` state.
    pub fn open_client(self: &Arc<Self>, flags: OpenFlags) -> Arc<EvdevClient> {
        let inner = {
            let mut st = self.state.lock();
            let id = st.next_client_id;
            st.next_client_id = st.next_client_id.wrapping_add(1).max(1);
            let inner = Arc::new(EvdevClientInner::new(id, flags));
            st.clients.retain(|w| w.strong_count() > 0);
            st.clients.push(Arc::downgrade(&inner));
            inner
        };
        Arc::new(EvdevClient {
            device: self.clone(),
            inner,
        })
    }

    /// Number of currently active per-open [`EvdevClient`] subscribers.
    pub fn client_count(&self) -> usize {
        let mut st = self.state.lock();
        st.clients.retain(|w| w.strong_count() > 0);
        st.clients.len()
    }

    /// Attach a hardware poller (e.g. `VirtioInput`) invoked lazily on `read`/`poll`.
    pub fn attach_poller(&self, poller: Arc<dyn InputHardwarePoller>) {
        self.state.lock().poller = Some(poller);
    }

    #[inline]
    pub fn minor(&self) -> u32 {
        self.minor
    }

    /// Exact Linux evdev device number `makedev(13, 64 + minor)`.
    #[inline]
    pub fn rdev(&self) -> u64 {
        makedev(13, 64 + self.minor)
    }

    #[inline]
    pub fn caps(&self) -> &EvdevCaps {
        &self.caps
    }

    #[inline]
    pub fn clock_id(&self) -> i32 {
        self.state.lock().clock_id
    }

    /// Push a single 24-byte `InputEvent` into the device state (updating live key/LED/switch
    /// bitmaps and `abs_info[code].value`), fan it out to all active per-open [`EvdevClient`]
    /// rings (honoring exclusive `EVIOCGRAB` and emitting `EV_SYN/SYN_DROPPED` on overflow),
    /// and wake waiting tasks.
    pub fn push_event(&self, ev: InputEvent) {
        let (dev_clock_id, targets) = {
            let mut st = self.state.lock();
            match ev.kind {
                EV_KEY => {
                    let byte_idx = (ev.code as usize) / 8;
                    let bit_mask = 1u8 << ((ev.code as usize) % 8);
                    if byte_idx < KEY_STATE_BYTES {
                        if ev.value != 0 {
                            st.key_state[byte_idx] |= bit_mask;
                        } else {
                            st.key_state[byte_idx] &= !bit_mask;
                        }
                    }
                }
                EV_LED => {
                    let byte_idx = (ev.code as usize) / 8;
                    let bit_mask = 1u8 << ((ev.code as usize) % 8);
                    if byte_idx < LED_STATE_BYTES {
                        if ev.value != 0 {
                            st.led_state[byte_idx] |= bit_mask;
                        } else {
                            st.led_state[byte_idx] &= !bit_mask;
                        }
                    }
                }
                EV_SW => {
                    let byte_idx = (ev.code as usize) / 8;
                    let bit_mask = 1u8 << ((ev.code as usize) % 8);
                    if byte_idx < SW_STATE_BYTES {
                        if ev.value != 0 {
                            st.sw_state[byte_idx] |= bit_mask;
                        } else {
                            st.sw_state[byte_idx] &= !bit_mask;
                        }
                    }
                }
                EV_ABS => {
                    st.abs_info
                        .entry(ev.code)
                        .and_modify(|info| info.value = ev.value)
                        .or_insert(InputAbsInfo {
                            value: ev.value,
                            ..InputAbsInfo::default()
                        });
                }
                _ => {}
            }

            let grabber = st.grabbed_by;
            if grabber.is_none() || grabber == Some(0) {
                let mut dropped = st.ring_dropped;
                push_ring_with_syn_dropped(&mut st.ring, &mut dropped, ev);
                st.ring_dropped = dropped;
            }

            let mut live = Vec::new();
            st.clients.retain(|w| {
                if let Some(c) = w.upgrade() {
                    if !c.revoked.load(Ordering::Acquire)
                        && (grabber.is_none() || grabber == Some(c.id))
                    {
                        live.push(c);
                    }
                    true
                } else {
                    false
                }
            });
            (st.clock_id, live)
        };

        for client in targets {
            let mut client_ev = ev;
            let c_clk = client.clock_id.load(Ordering::Acquire);
            if c_clk != dev_clock_id && KernelServices::hal().is_some() {
                let (s, us) = current_timeval_for_clock(c_clk);
                client_ev.tv_sec = s;
                client_ev.tv_usec = us;
            }
            {
                let mut cr = client.ring.lock();
                let mut dropped = cr.dropped;
                push_ring_with_syn_dropped(&mut cr.ring, &mut dropped, client_ev);
                cr.dropped = dropped;
            }
            client.waitq.wake_all();
        }
        self.waitq.wake_all();
        if ev.kind == EV_SYN {
            KernelServices::notify_io_event();
        }
    }

    /// Convenience helper to construct a timestamped [`InputEvent`] and push it.
    pub fn push_raw(&self, kind: u16, code: u16, value: i32) {
        let cid = self.clock_id();
        let (tv_sec, tv_usec) = current_timeval_for_clock(cid);
        self.push_event(InputEvent {
            tv_sec,
            tv_usec,
            kind,
            code,
            value,
        });
    }

    fn drain_hardware(&self) {
        let poller = self.state.lock().poller.clone();
        if let Some(p) = poller {
            let _ = p.poll_hardware();
        }
    }

    pub fn pending_count(&self) -> usize {
        self.drain_hardware();
        self.state.lock().ring.len()
    }

    fn copy_cstr_ioctl(arg: usize, max_len: usize, s: &str) -> SysResult<usize> {
        if max_len == 0 {
            return Ok(0);
        }
        let bytes = s.as_bytes();
        let copy_len = bytes.len().min(max_len - 1);
        let mut out = vec![0u8; copy_len + 1];
        out[..copy_len].copy_from_slice(&bytes[..copy_len]);
        out[copy_len] = 0;
        copy_to_user_bytes(arg, &out)?;
        Ok(out.len())
    }

    fn copy_bits_ioctl(arg: usize, max_len: usize, src: &[u8]) -> SysResult<usize> {
        if max_len == 0 {
            return Ok(0);
        }
        let mut out = vec![0u8; max_len];
        let copy_len = src.len().min(max_len);
        out[..copy_len].copy_from_slice(&src[..copy_len]);
        copy_to_user_bytes(arg, &out)?;
        Ok(max_len)
    }
}

pub(crate) fn current_timeval_for_clock(clock_id: i32) -> (i64, i64) {
    if let Some(hal) = KernelServices::hal() {
        let vdso = KernelServices::read_vdso();
        let ts = if clock_id == ClockId::Realtime as i32 {
            vdso.read_realtime(hal.ticks())
        } else {
            vdso.read_monotonic(hal.ticks())
        };
        return (ts.tv_sec, ts.tv_nsec / 1000);
    }
    (0, 0)
}

impl InputDevice for EvdevDevice {
    fn poll_event(&self) -> Option<InputEvent> {
        self.drain_hardware();
        self.state.lock().ring.pop()
    }

    fn has_events(&self) -> bool {
        self.drain_hardware();
        !self.state.lock().ring.is_empty()
    }

    fn name(&self) -> &str {
        &self.caps.name
    }

    fn sysfs_caps(&self) -> Option<InputSysfsCaps> {
        Some(self.caps.to_sysfs_caps())
    }
}

impl EvdevDevice {
    /// Handle shared read/query `EVIOC*` ioctls common to both `EvdevDevice` and `EvdevClient`.
    fn common_evdev_ioctl(&self, ioc_dir: u32, ioc_nr: u32, ioc_size: usize, arg: usize) -> Option<SysResult<usize>> {
        match (ioc_dir, ioc_nr) {
            (IOC_READ, 0x01) => {
                // EVIOCGVERSION
                Some(write_user_struct(arg, &EV_VERSION).map(|()| 0))
            }
            (IOC_READ, 0x02) => {
                // EVIOCGID
                Some(write_user_struct(arg, &self.caps.id).map(|()| 0))
            }
            (IOC_READ, 0x03) => {
                // EVIOCGREP: keyboard auto-repeat [delay_ms, period_ms]
                let rep = self.state.lock().rep;
                Some(write_user_struct(arg, &rep).map(|()| 0))
            }
            (IOC_WRITE, 0x03) => {
                // EVIOCSREP: set keyboard auto-repeat [delay_ms, period_ms]
                match read_user_struct::<[u32; 2]>(arg) {
                    Ok(rep) => {
                        self.state.lock().rep = rep;
                        Some(Ok(0))
                    }
                    Err(e) => Some(Err(e)),
                }
            }
            (IOC_READ, 0x06) => {
                // EVIOCGNAME(len)
                Some(Self::copy_cstr_ioctl(arg, ioc_size, &self.caps.name))
            }
            (IOC_READ, 0x07) => {
                // EVIOCGPHYS(len)
                Some(Self::copy_cstr_ioctl(arg, ioc_size, &self.caps.phys))
            }
            (IOC_READ, 0x08) => {
                // EVIOCGUNIQ(len)
                Some(Self::copy_cstr_ioctl(arg, ioc_size, &self.uniq))
            }
            (IOC_READ, 0x09) => {
                // EVIOCGPROP(len)
                let props = self.caps.prop_bits();
                Some(Self::copy_bits_ioctl(arg, ioc_size, &props))
            }
            (IOC_READ, 0x18) => {
                // EVIOCGKEY(len): live pressed-key state bitmap
                self.drain_hardware();
                let snapshot = self.state.lock().key_state;
                Some(Self::copy_bits_ioctl(arg, ioc_size, &snapshot))
            }
            (IOC_READ, 0x19) => {
                // EVIOCGLED(len): live LED state bitmap
                self.drain_hardware();
                let snapshot = self.state.lock().led_state;
                Some(Self::copy_bits_ioctl(arg, ioc_size, &snapshot))
            }
            (IOC_READ, 0x1B) => {
                // EVIOCGSW(len): live switch state bitmap
                self.drain_hardware();
                let snapshot = self.state.lock().sw_state;
                Some(Self::copy_bits_ioctl(arg, ioc_size, &snapshot))
            }
            (IOC_READ, 0x20..=0x3F) => {
                // EVIOCGBIT(ev, len)
                let ev_type = (ioc_nr - 0x20) as u16;
                if ev_type == 0 {
                    Some(Self::copy_bits_ioctl(arg, ioc_size, &self.caps.ev_bits))
                } else {
                    let bits = self
                        .caps
                        .type_bits
                        .get(&ev_type)
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);
                    Some(Self::copy_bits_ioctl(arg, ioc_size, bits))
                }
            }
            (IOC_READ, 0x40..=0x7F) => {
                // EVIOCGABS(abs): return live `InputAbsInfo` (with latest `value`)
                self.drain_hardware();
                let axis = (ioc_nr - 0x40) as u16;
                let info = self
                    .state
                    .lock()
                    .abs_info
                    .get(&axis)
                    .copied()
                    .unwrap_or_default();
                Some(write_user_struct(arg, &info).map(|()| 0))
            }
            _ => None,
        }
    }

    fn write_events_bytes(&self, buf: &[u8]) -> SysResult<usize> {
        const EV_SZ: usize = size_of::<InputEvent>();
        if buf.len() < EV_SZ || buf.len() % EV_SZ != 0 {
            return Err(Errno::EINVAL);
        }
        let count = buf.len() / EV_SZ;
        for i in 0..count {
            let off = i * EV_SZ;
            let mut ev = InputEvent::default();
            unsafe {
                core::ptr::copy_nonoverlapping(
                    buf.as_ptr().add(off),
                    &mut ev as *mut InputEvent as *mut u8,
                    EV_SZ,
                );
            }
            self.push_event(ev);
        }
        Ok(buf.len())
    }
}

impl FileOps for EvdevDevice {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        const EV_SZ: usize = size_of::<InputEvent>();
        if buf.len() < EV_SZ {
            return Err(Errno::EINVAL);
        }

        loop {
            self.drain_hardware();
            {
                let mut st = self.state.lock();
                if !st.ring.is_empty() {
                    let mut written = 0usize;
                    while written + EV_SZ <= buf.len() {
                        let Some(ev) = st.ring.pop() else {
                            break;
                        };
                        let bytes = unsafe {
                            core::slice::from_raw_parts(&ev as *const InputEvent as *const u8, EV_SZ)
                        };
                        buf[written..written + EV_SZ].copy_from_slice(bytes);
                        written += EV_SZ;
                    }
                    if st.ring.is_empty() {
                        st.ring_dropped = false;
                    }
                    return Ok(written);
                }
            }

            if self.flags().is_nonblock() || KernelServices::sched().is_none() {
                return Err(Errno::EAGAIN);
            }
            self.waitq.wait_until(|| {
                self.drain_hardware();
                !self.state.lock().ring.is_empty()
            })?;
        }
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.write_events_bytes(buf)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        let ioc_type = ((cmd >> 8) & 0xFF) as u8;
        let ioc_nr = (cmd & 0xFF) as u32;
        let ioc_size = (cmd >> 16) & 0x3FFF;
        let ioc_dir = ((cmd >> 30) & 0x3) as u32;

        if ioc_type != b'E' {
            return Err(Errno::ENOTTY);
        }

        if let Some(res) = self.common_evdev_ioctl(ioc_dir, ioc_nr, ioc_size, arg) {
            return res;
        }

        match (ioc_dir, ioc_nr) {
            (IOC_WRITE, 0x90) => {
                // EVIOCGRAB: Linux passes a direct scalar (`0` or non-zero), not a user pointer.
                let mut st = self.state.lock();
                if arg != 0 {
                    if let Some(owner) = st.grabbed_by {
                        if owner != 0 {
                            return Err(Errno::EBUSY);
                        }
                    }
                    st.grabbed_by = Some(0);
                } else if st.grabbed_by == Some(0) {
                    st.grabbed_by = None;
                }
                Ok(0)
            }
            (IOC_WRITE, 0x91) => {
                // EVIOCREVOKE on direct shared device: flush default ring & release grab without
                // permanently bricking future opens (per-FD `EvdevClient` enforces `ENODEV`).
                {
                    let mut st = self.state.lock();
                    st.ring.clear();
                    st.ring_dropped = false;
                    if st.grabbed_by == Some(0) {
                        st.grabbed_by = None;
                    }
                }
                self.waitq.wake_all();
                Ok(0)
            }
            (IOC_WRITE, 0xA0) => {
                // EVIOCSCLOCKID: select clock source for input_event timestamps
                let cid: i32 = read_user_struct(arg)?;
                match ClockId::from_i32(cid) {
                    Some(ClockId::Realtime | ClockId::Monotonic | ClockId::Boottime) => {
                        self.state.lock().clock_id = cid;
                        Ok(0)
                    }
                    _ => Err(Errno::EINVAL),
                }
            }
            _ => Err(Errno::ENOTTY),
        }
    }

    fn poll(&self, _events: PollEvents) -> PollEvents {
        self.drain_hardware();
        let mut revents = PollEvents::POLLOUT | PollEvents::POLLWRNORM;
        if !self.state.lock().ring.is_empty() {
            revents |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
        }
        revents
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.waitq.subscribe(wq);
        true
    }

    fn hw_poll_flags(&self) -> u8 {
        r20_core::vfs_iface::POLL_HW_DRIVER
    }

    fn stat(&self) -> SysResult<KStat> {
        Ok(KStat {
            st_mode: FileMode::chr(0o660).bits(),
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

/// Independent per-open `/dev/input/eventN` file handle with its own event ring, `O_NONBLOCK`
/// status, `clock_id`, `EVIOCGRAB` identity, and `EVIOCREVOKE` revocation state.
pub struct EvdevClient {
    device: Arc<EvdevDevice>,
    inner: Arc<EvdevClientInner>,
}

impl EvdevClient {
    #[inline]
    pub fn device(&self) -> &Arc<EvdevDevice> {
        &self.device
    }

    #[inline]
    pub fn is_revoked(&self) -> bool {
        self.inner.revoked.load(Ordering::Acquire)
    }

    #[inline]
    pub fn clock_id(&self) -> i32 {
        self.inner.clock_id.load(Ordering::Acquire)
    }
}

impl Drop for EvdevClient {
    fn drop(&mut self) {
        let my_id = self.inner.id;
        let mut st = self.device.state.lock();
        if st.grabbed_by == Some(my_id) {
            st.grabbed_by = None;
        }
        st.clients.retain(|w| w.strong_count() > 0 && w.as_ptr() != Arc::as_ptr(&self.inner));
    }
}

impl FileOps for EvdevClient {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        const EV_SZ: usize = size_of::<InputEvent>();
        if self.is_revoked() {
            return Err(Errno::ENODEV);
        }
        if buf.len() < EV_SZ {
            return Err(Errno::EINVAL);
        }

        loop {
            self.device.drain_hardware();
            if self.is_revoked() {
                return Err(Errno::ENODEV);
            }
            {
                let mut cr = self.inner.ring.lock();
                if !cr.ring.is_empty() {
                    let mut written = 0usize;
                    while written + EV_SZ <= buf.len() {
                        let Some(ev) = cr.ring.pop() else {
                            break;
                        };
                        let bytes = unsafe {
                            core::slice::from_raw_parts(&ev as *const InputEvent as *const u8, EV_SZ)
                        };
                        buf[written..written + EV_SZ].copy_from_slice(bytes);
                        written += EV_SZ;
                    }
                    if cr.ring.is_empty() {
                        cr.dropped = false;
                    }
                    return Ok(written);
                }
            }

            if self.flags().is_nonblock() || KernelServices::sched().is_none() {
                return Err(Errno::EAGAIN);
            }
            self.inner.waitq.wait_until(|| {
                self.device.drain_hardware();
                self.is_revoked() || !self.inner.ring.lock().ring.is_empty()
            })?;
        }
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        if self.is_revoked() {
            return Err(Errno::ENODEV);
        }
        self.device.write_events_bytes(buf)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        if self.is_revoked() {
            return Err(Errno::ENODEV);
        }
        let ioc_type = ((cmd >> 8) & 0xFF) as u8;
        let ioc_nr = (cmd & 0xFF) as u32;
        let ioc_size = (cmd >> 16) & 0x3FFF;
        let ioc_dir = ((cmd >> 30) & 0x3) as u32;

        if ioc_type != b'E' {
            return Err(Errno::ENOTTY);
        }

        if let Some(res) = self.device.common_evdev_ioctl(ioc_dir, ioc_nr, ioc_size, arg) {
            return res;
        }

        match (ioc_dir, ioc_nr) {
            (IOC_WRITE, 0x90) => {
                // EVIOCGRAB: per-client exclusive grab (`EBUSY` if another client owns grab).
                let my_id = self.inner.id;
                let mut st = self.device.state.lock();
                if arg != 0 {
                    if let Some(owner) = st.grabbed_by {
                        if owner != my_id {
                            return Err(Errno::EBUSY);
                        }
                    }
                    st.grabbed_by = Some(my_id);
                } else if st.grabbed_by == Some(my_id) {
                    st.grabbed_by = None;
                }
                Ok(0)
            }
            (IOC_WRITE, 0x91) => {
                // EVIOCREVOKE: permanently revoke this open FD (`seatd` VT switch).
                self.inner.revoked.store(true, Ordering::Release);
                {
                    let mut st = self.device.state.lock();
                    if st.grabbed_by == Some(self.inner.id) {
                        st.grabbed_by = None;
                    }
                }
                {
                    let mut cr = self.inner.ring.lock();
                    cr.ring.clear();
                    cr.dropped = false;
                }
                self.inner.waitq.wake_all();
                Ok(0)
            }
            (IOC_WRITE, 0xA0) => {
                // EVIOCSCLOCKID: per-client timestamp clock source
                let cid: i32 = read_user_struct(arg)?;
                match ClockId::from_i32(cid) {
                    Some(ClockId::Realtime | ClockId::Monotonic | ClockId::Boottime) => {
                        self.inner.clock_id.store(cid, Ordering::Release);
                        Ok(0)
                    }
                    _ => Err(Errno::EINVAL),
                }
            }
            _ => Err(Errno::ENOTTY),
        }
    }

    fn poll(&self, _events: PollEvents) -> PollEvents {
        if self.is_revoked() {
            return PollEvents::POLLHUP | PollEvents::POLLERR;
        }
        self.device.drain_hardware();
        if self.is_revoked() {
            return PollEvents::POLLHUP | PollEvents::POLLERR;
        }
        let mut revents = PollEvents::POLLOUT | PollEvents::POLLWRNORM;
        if !self.inner.ring.lock().ring.is_empty() {
            revents |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
        }
        revents
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.inner.waitq.subscribe(wq);
        self.device.waitq.subscribe(wq);
        true
    }

    fn hw_poll_flags(&self) -> u8 {
        r20_core::vfs_iface::POLL_HW_DRIVER
    }

    fn stat(&self) -> SysResult<KStat> {
        self.device.stat()
    }

    fn flags(&self) -> OpenFlags {
        *self.inner.flags.lock()
    }

    fn set_flags(&self, flags: OpenFlags) -> SysResult<()> {
        *self.inner.flags.lock() = flags;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// [`CharDevice`] wrapper around an [`EvdevDevice`] exposing exact `dev_rdev = makedev(13, 64 + minor)`.
pub struct EvdevCharDevice {
    dev_name: String,
    evdev: Arc<EvdevDevice>,
}

impl EvdevCharDevice {
    pub fn new(evdev: Arc<EvdevDevice>) -> Self {
        let dev_name = format!("input/event{}", evdev.minor());
        Self { dev_name, evdev }
    }
}

impl CharDevice for EvdevCharDevice {
    fn read(&self, buf: &mut [u8]) -> SysResult<usize> {
        self.evdev.read(buf)
    }

    fn write(&self, buf: &[u8]) -> SysResult<usize> {
        self.evdev.write(buf)
    }

    fn ioctl(&self, cmd: usize, arg: usize) -> SysResult<usize> {
        self.evdev.ioctl(cmd, arg)
    }

    fn poll(&self, events: PollEvents) -> PollEvents {
        self.evdev.poll(events)
    }

    fn subscribe_poll(&self, wq: &Arc<r20_core::sync::WaitQueue>) -> bool {
        self.evdev.subscribe_poll(wq)
    }

    fn hw_poll_flags(&self) -> u8 {
        r20_core::vfs_iface::POLL_HW_DRIVER
    }

    fn dev_rdev(&self) -> u64 {
        self.evdev.rdev()
    }

    fn name(&self) -> &str {
        &self.dev_name
    }
}
