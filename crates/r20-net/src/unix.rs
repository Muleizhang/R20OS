//! Full `AF_UNIX` local IPC socket implementation:
//! - `SOCK_STREAM`, `SOCK_DGRAM`, `SOCK_SEQPACKET`, and `socketpair`
//! - Pathname and Linux abstract namespace (`\0...`) addressing
//! - Atomic `SCM_RIGHTS` file-descriptor (`Arc<dyn FileOps>`) passing via `sendmsg` / `recvmsg`
//!   preserving ancillary control boundaries (essential for Wayland `memfd` & DRM PRIME sharing).

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use r20_core::errno::{Errno, SysResult};
use r20_core::net_iface::{ScmAncillary, ScmRights, SockType, SocketAddr, UCred};
use r20_core::sync::{IrqSpinLock, LockRank, PollEvents, WaitQueue};
use r20_core::vfs_iface::{FileMode, FileOps};

use crate::ring::ByteRing;
use crate::socket::{
    NetStack, MSG_DONTWAIT, MSG_PEEK, MSG_TRUNC, SHUT_RD, SHUT_RDWR, SHUT_WR,
};
use crate::NetWaitQueue;

/// Default per-endpoint buffer capacity (256 KiB).
pub const UNIX_DEFAULT_BUF_SIZE: usize = 256 * 1024;
/// Maximum file descriptors per single `SCM_RIGHTS` control message (Linux `SCM_MAX_FD`).
pub const UNIX_MAX_RIGHTS_PER_MSG: usize = 253;
/// Maximum discrete messages queued on a `SOCK_DGRAM` / `SOCK_SEQPACKET` endpoint.
pub const UNIX_MAX_QUEUED_MSGS: usize = 256;

/// Registry mapping bound `AF_UNIX` pathname & abstract addresses to live sockets.
pub struct UnixRegistry {
    entries: IrqSpinLock<BTreeMap<String, Weak<UnixSocket>>>,
}

impl UnixRegistry {
    pub const fn new() -> Self {
        Self {
            entries: IrqSpinLock::with_rank(BTreeMap::new(), LockRank::Socket),
        }
    }

    pub fn bind(&self, name: &str, sock: &Arc<UnixSocket>) -> SysResult<()> {
        if name.is_empty() {
            return Err(Errno::EINVAL);
        }
        let is_abstract = name.as_bytes()[0] == 0;

        // If this is a pathname socket and VFS is active, opportunistically create an S_IFSOCK
        // entry in the parent directory so `stat` / `ls` observe the socket node.
        if !is_abstract {
            if let Some(vfs) = r20_core::services::vfs() {
                let (dir_path, file_name) = split_unix_path(name);
                if !file_name.is_empty() {
                    if let Ok(parent_inode) = vfs.lookup("/", dir_path, true) {
                        match parent_inode.create(file_name, FileMode::sock(0o777)) {
                            Ok(_) => {}
                            Err(Errno::EEXIST) => {
                                // Linux semantics: bind(AF_UNIX) ALWAYS fails with EADDRINUSE when
                                // the filesystem socket node already exists until explicitly unlinked.
                                return Err(Errno::EADDRINUSE);
                            }
                            Err(_) => {
                                // Filesystem may be read-only or not support S_IFSOCK; keep in-memory registry.
                            }
                        }
                    }
                }
            }
        }

        let mut map = self.entries.lock();
        if let Some(existing) = map.get(name) {
            if existing.strong_count() > 0 {
                return Err(Errno::EADDRINUSE);
            }
        }
        map.insert(name.to_string(), Arc::downgrade(sock));
        Ok(())
    }

    pub fn lookup(&self, name: &str) -> Option<Arc<UnixSocket>> {
        let mut map = self.entries.lock();
        let sock = map.get(name).and_then(|w| w.upgrade());
        if sock.is_none() {
            map.remove(name);
        }
        sock
    }

    pub fn unbind(&self, name: &str, sock_ptr: *const UnixSocket) {
        let mut map = self.entries.lock();
        let should_remove = map
            .get(name)
            .map(|w| w.strong_count() == 0 || w.as_ptr() == sock_ptr)
            .unwrap_or(false);
        if should_remove {
            map.remove(name);
        }
    }
}

impl Default for UnixRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn split_unix_path(path: &str) -> (&str, &str) {
    match path.rfind('/') {
        Some(0) => ("/", &path[1..]),
        Some(idx) => (&path[..idx], &path[idx + 1..]),
        None => (".", path),
    }
}

const UNIX_INLINE_CAP: usize = 64;

/// Small-buffer-optimized Unix message payload (zero heap alloc for <= 64 B control messages).
enum UnixBuf {
    Inline([u8; UNIX_INLINE_CAP], u8),
    Heap(Vec<u8>),
}

impl UnixBuf {
    #[inline]
    fn from_slice(src: &[u8]) -> Self {
        if src.len() <= UNIX_INLINE_CAP {
            let mut buf = [0u8; UNIX_INLINE_CAP];
            buf[..src.len()].copy_from_slice(src);
            Self::Inline(buf, src.len() as u8)
        } else {
            Self::Heap(src.to_vec())
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline(b, len) => &b[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline(_, len) => *len as usize,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    fn extend_from_slice(&mut self, extra: &[u8]) {
        if extra.is_empty() {
            return;
        }
        match self {
            Self::Inline(b, len) => {
                let cur = *len as usize;
                if cur + extra.len() <= UNIX_INLINE_CAP {
                    b[cur..cur + extra.len()].copy_from_slice(extra);
                    *len = (cur + extra.len()) as u8;
                } else {
                    let mut v = Vec::with_capacity(cur + extra.len());
                    v.extend_from_slice(&b[..cur]);
                    v.extend_from_slice(extra);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.extend_from_slice(extra),
        }
    }
}

struct UnixMessage {
    data: UnixBuf,
    offset: usize,
    rights: Vec<Arc<dyn FileOps>>,
    cred: Option<UCred>,
    sender: Option<SocketAddr>,
}

impl UnixMessage {
    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.offset)
    }
}

struct UnixRxInner {
    /// Zero-alloc bounded circular byte ring used for plain `SOCK_STREAM` traffic whenever no
    /// ancillary (`SCM_RIGHTS`/`SCM_CREDENTIALS`) message is pending in `queue`.
    stream_ring: ByteRing,
    queue: VecDeque<UnixMessage>,
    queued_bytes: usize,
    buf_cap: usize,
    local_shut_rd: bool,
    peer_closed: bool,
}

impl UnixRxInner {
    #[inline]
    fn has_readable(&self) -> bool {
        !self.stream_ring.is_empty() || !self.queue.is_empty()
    }
}

/// Independent receive queue owned by one `AF_UNIX` socket endpoint.
///
/// Senders lock only the peer's `UnixRxQueue`; receivers lock only their own `UnixRxQueue`.
/// Because two endpoints never lock each other simultaneously, full-duplex I/O is deadlock-free.
struct UnixRxQueue {
    inner: IrqSpinLock<UnixRxInner>,
    passcred: AtomicBool,
    rx_gen: AtomicU64,
    rx_wait: NetWaitQueue,
    tx_wait: NetWaitQueue,
}

impl UnixRxQueue {
    fn new(buf_cap: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: IrqSpinLock::with_rank(
                UnixRxInner {
                    stream_ring: ByteRing::with_capacity(buf_cap),
                    queue: VecDeque::new(),
                    queued_bytes: 0,
                    buf_cap,
                    local_shut_rd: false,
                    peer_closed: false,
                },
                LockRank::Socket,
            ),
            passcred: AtomicBool::new(false),
            rx_gen: AtomicU64::new(0),
            rx_wait: NetWaitQueue::new(),
            tx_wait: NetWaitQueue::new(),
        })
    }

    #[inline]
    fn bump_rx_gen(&self) {
        self.rx_gen.fetch_add(1, Ordering::Release);
    }

    fn readable_bytes(&self, sock_type: SockType) -> usize {
        let g = self.inner.lock();
        match sock_type {
            SockType::Stream => g.queued_bytes,
            _ => g.queue.front().map(|m| m.remaining()).unwrap_or(0),
        }
    }

    fn mark_peer_closed(&self) {
        {
            let mut g = self.inner.lock();
            g.peer_closed = true;
        }
        self.bump_rx_gen();
        self.rx_wait.wake_all();
        self.tx_wait.wake_all();
    }

    fn mark_local_shut_rd(&self) {
        {
            let mut g = self.inner.lock();
            g.local_shut_rd = true;
        }
        self.rx_wait.wake_all();
        self.tx_wait.wake_all();
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum UnixState {
    Unconnected,
    Listening,
    Connected,
}

#[inline]
fn current_cred() -> (u32, u32, u32) {
    if let Some(sched) = r20_core::services::KernelServices::sched() {
        (
            sched.current_pid().max(0) as u32,
            sched.current_uid(),
            sched.current_gid(),
        )
    } else {
        (0, 0, 0)
    }
}

struct UnixSocketInner {
    state: UnixState,
    local_addr: Option<String>,
    peer_addr: Option<String>,
    local_cred: (u32, u32, u32),
    peer_cred: Option<(u32, u32, u32)>,
    peer_rx: Option<Arc<UnixRxQueue>>,
    backlog: usize,
    accept_queue: VecDeque<Arc<UnixSocket>>,
    shut_wr: bool,
    sndbuf: usize,
    so_error: i32,
    rcv_timeout_ns: Option<u64>,
    snd_timeout_ns: Option<u64>,
}

/// Full `AF_UNIX` socket (`SOCK_STREAM`, `SOCK_DGRAM`, `SOCK_SEQPACKET`).
pub struct UnixSocket {
    sock_type: SockType,
    stack: Weak<NetStack>,
    rx: Arc<UnixRxQueue>,
    inner: IrqSpinLock<UnixSocketInner>,
    accept_gen: AtomicU64,
    accept_wait: NetWaitQueue,
}

impl UnixSocket {
    pub fn new(sock_type: SockType, stack: &Arc<NetStack>) -> SysResult<Arc<Self>> {
        match sock_type {
            SockType::Stream | SockType::Dgram | SockType::SeqPacket => {}
            _ => return Err(Errno::ESOCKTNOSUPPORT),
        }
        let cred = current_cred();
        Ok(Arc::new(Self {
            sock_type,
            stack: Arc::downgrade(stack),
            rx: UnixRxQueue::new(UNIX_DEFAULT_BUF_SIZE),
            inner: IrqSpinLock::with_rank(
                UnixSocketInner {
                    state: UnixState::Unconnected,
                    local_addr: None,
                    peer_addr: None,
                    local_cred: cred,
                    peer_cred: None,
                    peer_rx: None,
                    backlog: 128,
                    accept_queue: VecDeque::new(),
                    shut_wr: false,
                    sndbuf: UNIX_DEFAULT_BUF_SIZE,
                    so_error: 0,
                    rcv_timeout_ns: None,
                    snd_timeout_ns: None,
                },
                LockRank::Socket,
            ),
            accept_gen: AtomicU64::new(0),
            accept_wait: NetWaitQueue::new(),
        }))
    }

    #[inline]
    pub fn poll_event_gen(&self) -> u64 {
        self.rx
            .rx_gen
            .load(Ordering::Acquire)
            .wrapping_add(self.accept_gen.load(Ordering::Acquire))
    }

    pub fn subscribe_poll(&self, wq: &Arc<WaitQueue>) {
        self.rx.rx_wait.subscribe(wq);
        self.rx.tx_wait.subscribe(wq);
        self.accept_wait.subscribe(wq);
        let peer_opt = self.inner.lock().peer_rx.clone();
        if let Some(peer_rx) = peer_opt {
            peer_rx.tx_wait.subscribe(wq);
        }
    }

    /// Create a connected full-duplex `AF_UNIX` socket pair (`SOCK_STREAM`, `SOCK_DGRAM`, or
    /// `SOCK_SEQPACKET`).
    pub fn new_pair(
        sock_type: SockType,
        stack: &Arc<NetStack>,
    ) -> SysResult<(Arc<Self>, Arc<Self>)> {
        let cred = current_cred();
        let a = Self::new(sock_type, stack)?;
        let b = Self::new(sock_type, stack)?;
        {
            let mut ia = a.inner.lock();
            ia.state = UnixState::Connected;
            ia.local_cred = cred;
            ia.peer_cred = Some(cred);
            ia.peer_rx = Some(Arc::clone(&b.rx));
        }
        {
            let mut ib = b.inner.lock();
            ib.state = UnixState::Connected;
            ib.local_cred = cred;
            ib.peer_cred = Some(cred);
            ib.peer_rx = Some(Arc::clone(&a.rx));
        }
        Ok((a, b))
    }

    /// Return the peer credentials `(pid, uid, gid)` captured at `connect()` / `socketpair()` time.
    pub fn peer_cred(&self) -> SysResult<(u32, u32, u32)> {
        self.inner.lock().peer_cred.ok_or(Errno::ENOTCONN)
    }

    /// Override local credentials on this socket (useful for testing cross-PID `SO_PEERCRED`).
    pub fn set_local_cred(&self, pid: u32, uid: u32, gid: u32) {
        self.inner.lock().local_cred = (pid, uid, gid);
    }

    /// Enable or disable `SO_PASSCRED` (`SCM_CREDENTIALS` delivery on `recvmsg`).
    pub fn set_passcred(&self, val: bool) {
        self.rx.passcred.store(val, Ordering::Release);
    }

    /// Query whether `SO_PASSCRED` is enabled on this socket.
    pub fn passcred(&self) -> bool {
        self.rx.passcred.load(Ordering::Acquire)
    }

    /// Number of bytes immediately readable without blocking (`FIONREAD`).
    pub fn readable_bytes(&self) -> usize {
        self.rx.readable_bytes(self.sock_type)
    }

    #[inline]
    pub fn sock_type(&self) -> SockType {
        self.sock_type
    }

    pub fn bind(self: &Arc<Self>, addr: &SocketAddr) -> SysResult<()> {
        let path = match addr {
            SocketAddr::Unix(p) if !p.is_empty() => p.as_str(),
            SocketAddr::Unix(_) => return Err(Errno::EINVAL),
            _ => return Err(Errno::EAFNOSUPPORT),
        };
        let stack = self.stack.upgrade().ok_or(Errno::ENETDOWN)?;
        {
            let inner = self.inner.lock();
            if inner.local_addr.is_some() {
                return Err(Errno::EINVAL);
            }
        }
        stack.unix_registry().bind(path, self)?;
        let mut inner = self.inner.lock();
        if inner.local_addr.is_some() {
            drop(inner);
            stack.unix_registry().unbind(path, Arc::as_ptr(self));
            return Err(Errno::EINVAL);
        }
        inner.local_addr = Some(path.to_string());
        if r20_core::services::KernelServices::sched().is_some() {
            inner.local_cred = current_cred();
        }
        Ok(())
    }

    pub fn listen(&self, backlog: i32) -> SysResult<()> {
        if self.sock_type == SockType::Dgram {
            return Err(Errno::EOPNOTSUPP);
        }
        let bl = (backlog.max(1) as usize).clamp(1, 1024);
        let mut inner = self.inner.lock();
        if inner.local_addr.is_none() {
            return Err(Errno::EINVAL);
        }
        if inner.state == UnixState::Connected {
            return Err(Errno::EINVAL);
        }
        inner.backlog = bl;
        inner.state = UnixState::Listening;
        Ok(())
    }

    pub fn accept(&self, nonblock: bool) -> SysResult<(Arc<UnixSocket>, SocketAddr)> {
        if self.sock_type == SockType::Dgram {
            return Err(Errno::EOPNOTSUPP);
        }
        loop {
            let timeout_ns = {
                let mut inner = self.inner.lock();
                if inner.state != UnixState::Listening {
                    return Err(Errno::EINVAL);
                }
                if let Some(child) = inner.accept_queue.pop_front() {
                    drop(inner);
                    let peer = child.getpeername().unwrap_or(SocketAddr::Unspecified);
                    return Ok((child, peer));
                }
                if nonblock {
                    return Err(Errno::EAGAIN);
                }
                inner.rcv_timeout_ns
            };

            self.accept_wait.wait_until_with(
                || {
                    let inner = self.inner.lock();
                    !inner.accept_queue.is_empty() || inner.state != UnixState::Listening
                },
                || {},
                timeout_ns,
                false,
            )?;
        }
    }

    pub fn connect(self: &Arc<Self>, addr: &SocketAddr) -> SysResult<()> {
        let path = match addr {
            SocketAddr::Unix(p) if !p.is_empty() => p.as_str(),
            SocketAddr::Unix(_) => return Err(Errno::EINVAL),
            _ => return Err(Errno::EAFNOSUPPORT),
        };
        let stack = self.stack.upgrade().ok_or(Errno::ENETDOWN)?;
        let target = stack.unix_registry().lookup(path).ok_or(Errno::ENOENT)?;

        if target.sock_type != self.sock_type {
            return Err(Errno::EPROTOTYPE);
        }

        if self.sock_type == SockType::Dgram {
            // Connectionless DGRAM connect simply sets default peer destination.
            let target_rx = Arc::clone(&target.rx);
            let target_cred = target.inner.lock().local_cred;
            let mut inner = self.inner.lock();
            inner.peer_addr = Some(path.to_string());
            inner.peer_rx = Some(target_rx);
            inner.peer_cred = Some(target_cred);
            inner.state = UnixState::Connected;
            return Ok(());
        }

        // Stream / SeqPacket connect: check client state, create server child, push to listener.
        let (client_local, client_cred) = {
            let mut inner = self.inner.lock();
            match inner.state {
                UnixState::Connected => return Err(Errno::EISCONN),
                UnixState::Listening => return Err(Errno::EINVAL),
                UnixState::Unconnected => {
                    if r20_core::services::KernelServices::sched().is_some() {
                        inner.local_cred = current_cred();
                    }
                    (inner.local_addr.clone(), inner.local_cred)
                }
            }
        };

        let server_child = UnixSocket::new(self.sock_type, &stack)?;
        let child_rx = Arc::clone(&server_child.rx);

        // Read listener cred & validate listening state, then populate child and enqueue.
        let listener_cred = {
            let l = target.inner.lock();
            if l.state != UnixState::Listening {
                return Err(Errno::ECONNREFUSED);
            }
            if l.accept_queue.len() >= l.backlog {
                return Err(Errno::EAGAIN);
            }
            l.local_cred
        };

        {
            let mut sc = server_child.inner.lock();
            sc.state = UnixState::Connected;
            sc.local_addr = Some(path.to_string());
            sc.peer_addr = client_local;
            sc.local_cred = listener_cred;
            sc.peer_cred = Some(client_cred);
            sc.peer_rx = Some(Arc::clone(&self.rx));
        }

        // Enqueue onto listener's accept queue.
        {
            let mut l = target.inner.lock();
            if l.state != UnixState::Listening {
                return Err(Errno::ECONNREFUSED);
            }
            if l.accept_queue.len() >= l.backlog {
                return Err(Errno::EAGAIN);
            }
            l.accept_queue.push_back(server_child);
        }
        target.accept_gen.fetch_add(1, Ordering::Release);

        {
            let mut inner = self.inner.lock();
            inner.state = UnixState::Connected;
            inner.peer_addr = Some(path.to_string());
            inner.peer_cred = Some(listener_cred);
            inner.peer_rx = Some(child_rx);
        }

        target.accept_wait.wake_all();
        Ok(())
    }

    pub fn sendmsg(
        self: &Arc<Self>,
        data: &[u8],
        dest: Option<&SocketAddr>,
        rights: ScmRights,
        flags: u32,
        nonblock: bool,
    ) -> SysResult<usize> {
        self.sendmsg_ancillary(data, dest, ScmAncillary::from_rights(rights), flags, nonblock)
    }

    pub fn sendmsg_ancillary(
        self: &Arc<Self>,
        data: &[u8],
        dest: Option<&SocketAddr>,
        ancillary: ScmAncillary,
        flags: u32,
        nonblock: bool,
    ) -> SysResult<usize> {
        if ancillary.rights.len() > UNIX_MAX_RIGHTS_PER_MSG {
            return Err(Errno::EINVAL);
        }
        let dontwait = nonblock || (flags & MSG_DONTWAIT) != 0;

        let (peer_rx, sender_addr, timeout_ns, fallback_local_cred) = {
            let inner = self.inner.lock();
            if inner.shut_wr {
                return Err(Errno::EPIPE);
            }
            let sender = inner.local_addr.clone().map(SocketAddr::Unix);
            let timeout = inner.snd_timeout_ns;
            let local_cred = inner.local_cred;

            match self.sock_type {
                SockType::Stream | SockType::SeqPacket => {
                    if dest.is_some() {
                        return Err(Errno::EISCONN);
                    }
                    let prx = inner.peer_rx.clone().ok_or(Errno::ENOTCONN)?;
                    (prx, sender, timeout, local_cred)
                }
                SockType::Dgram => {
                    if let Some(daddr) = dest {
                        let path = match daddr {
                            SocketAddr::Unix(p) if !p.is_empty() => p.as_str(),
                            SocketAddr::Unix(_) => return Err(Errno::EINVAL),
                            _ => return Err(Errno::EAFNOSUPPORT),
                        };
                        drop(inner);
                        let stack = self.stack.upgrade().ok_or(Errno::ENETDOWN)?;
                        let target = stack.unix_registry().lookup(path).ok_or(Errno::ENOENT)?;
                        if target.sock_type != SockType::Dgram {
                            return Err(Errno::EPROTOTYPE);
                        }
                        (Arc::clone(&target.rx), sender, timeout, local_cred)
                    } else {
                        let prx = inner.peer_rx.clone().ok_or(Errno::EDESTADDRREQ)?;
                        (prx, sender, timeout, local_cred)
                    }
                }
                SockType::Raw => return Err(Errno::ESOCKTNOSUPPORT),
            }
        };

        // Resolve sender credentials (`SCM_CREDENTIALS` explicit or auto-populated for `SO_PASSCRED`).
        let actual_tuple = if r20_core::services::KernelServices::sched().is_some() {
            current_cred()
        } else {
            fallback_local_cred
        };
        let actual = UCred {
            pid: actual_tuple.0 as i32,
            uid: actual_tuple.1,
            gid: actual_tuple.2,
        };
        let msg_cred = if let Some(mut req) = ancillary.cred {
            if req.pid == 0 {
                req.pid = actual.pid;
            }
            if actual.uid != 0
                && (req.pid != actual.pid || req.uid != actual.uid || req.gid != actual.gid)
            {
                return Err(Errno::EPERM);
            }
            Some(req)
        } else if peer_rx.passcred.load(Ordering::Acquire)
            || self.rx.passcred.load(Ordering::Acquire)
        {
            Some(actual)
        } else {
            None
        };

        match self.sock_type {
            SockType::Stream => self.send_stream(
                &peer_rx,
                data,
                ancillary.rights,
                msg_cred,
                sender_addr,
                dontwait,
                timeout_ns,
            ),
            SockType::Dgram | SockType::SeqPacket => self.send_packet(
                &peer_rx,
                data,
                ancillary.rights,
                msg_cred,
                sender_addr,
                dontwait,
                timeout_ns,
            ),
            SockType::Raw => Err(Errno::ESOCKTNOSUPPORT),
        }
    }

    fn send_stream(
        &self,
        peer_rx: &Arc<UnixRxQueue>,
        data: &[u8],
        mut rights: ScmRights,
        cred: Option<UCred>,
        sender_addr: Option<SocketAddr>,
        dontwait: bool,
        timeout_ns: Option<u64>,
    ) -> SysResult<usize> {
        if data.is_empty() && rights.is_empty() && cred.is_none() {
            return Ok(0);
        }

        loop {
            let mut rx = peer_rx.inner.lock();
            if rx.local_shut_rd || rx.peer_closed {
                return Err(Errno::EPIPE);
            }
            let free = rx.buf_cap.saturating_sub(rx.queued_bytes);
            if free > 0 || data.is_empty() {
                let take = data.len().min(free);
                let files = core::mem::take(&mut rights.files);
                if files.is_empty() && cred.is_none() {
                    if rx.queue.is_empty() {
                        // Fast zero-alloc circular buffer path: bounded to `buf_cap`, never grows
                        // unboundedly under sustained streaming (eliminates OOM panic).
                        let written = rx.stream_ring.write_bytes(&data[..take]);
                        rx.queued_bytes += written;
                        drop(rx);
                        peer_rx.bump_rx_gen();
                        peer_rx.rx_wait.wake_all();
                        return Ok(written);
                    }
                    // Mixed ancillary + stream fallback: cap single-node coalescing at 64 KiB
                    // so `UnixBuf` can never grow unboundedly while a reader drains from the front.
                    if let Some(back) = rx.queue.back_mut() {
                        if back.rights.is_empty()
                            && back.cred.is_none()
                            && back.data.len() + take <= 65_536
                        {
                            back.data.extend_from_slice(&data[..take]);
                            rx.queued_bytes += take;
                            drop(rx);
                            peer_rx.bump_rx_gen();
                            peer_rx.rx_wait.wake_all();
                            return Ok(take);
                        }
                    }
                }
                rx.queue.push_back(UnixMessage {
                    data: UnixBuf::from_slice(&data[..take]),
                    offset: 0,
                    rights: files,
                    cred,
                    sender: sender_addr,
                });
                rx.queued_bytes += take;
                drop(rx);
                peer_rx.bump_rx_gen();
                peer_rx.rx_wait.wake_all();
                return Ok(take);
            }
            drop(rx);

            if dontwait {
                return Err(Errno::EAGAIN);
            }
            peer_rx.tx_wait.wait_until_with(
                || {
                    let rx = peer_rx.inner.lock();
                    rx.queued_bytes < rx.buf_cap || rx.local_shut_rd || rx.peer_closed
                },
                || {},
                timeout_ns,
                false,
            )?;
        }
    }

    fn send_packet(
        &self,
        peer_rx: &Arc<UnixRxQueue>,
        data: &[u8],
        mut rights: ScmRights,
        cred: Option<UCred>,
        sender_addr: Option<SocketAddr>,
        dontwait: bool,
        timeout_ns: Option<u64>,
    ) -> SysResult<usize> {
        loop {
            let mut rx = peer_rx.inner.lock();
            if data.len() > rx.buf_cap {
                return Err(Errno::EMSGSIZE);
            }
            if rx.local_shut_rd || (self.sock_type == SockType::SeqPacket && rx.peer_closed) {
                return Err(Errno::EPIPE);
            }
            let has_room = rx.queue.len() < UNIX_MAX_QUEUED_MSGS
                && (rx.queued_bytes + data.len() <= rx.buf_cap || rx.queue.is_empty());
            if has_room {
                let files = core::mem::take(&mut rights.files);
                rx.queued_bytes += data.len();
                rx.queue.push_back(UnixMessage {
                    data: UnixBuf::from_slice(data),
                    offset: 0,
                    rights: files,
                    cred,
                    sender: sender_addr,
                });
                drop(rx);
                peer_rx.bump_rx_gen();
                peer_rx.rx_wait.wake_all();
                return Ok(data.len());
            }
            drop(rx);

            if dontwait {
                return Err(Errno::EAGAIN);
            }
            peer_rx.tx_wait.wait_until_with(
                || {
                    let rx = peer_rx.inner.lock();
                    (rx.queue.len() < UNIX_MAX_QUEUED_MSGS
                        && (rx.queued_bytes + data.len() <= rx.buf_cap || rx.queue.is_empty()))
                        || rx.local_shut_rd
                        || rx.peer_closed
                },
                || {},
                timeout_ns,
                false,
            )?;
        }
    }

    pub fn recvmsg(
        &self,
        buf: &mut [u8],
        flags: u32,
        nonblock: bool,
    ) -> SysResult<(usize, Option<SocketAddr>, ScmRights)> {
        let (n, addr, anc) = self.recvmsg_ancillary(buf, flags, nonblock)?;
        Ok((n, addr, anc.rights))
    }

    pub fn recvmsg_ancillary(
        &self,
        buf: &mut [u8],
        flags: u32,
        nonblock: bool,
    ) -> SysResult<(usize, Option<SocketAddr>, ScmAncillary)> {
        let dontwait = nonblock || (flags & MSG_DONTWAIT) != 0;
        let peek = (flags & MSG_PEEK) != 0;
        let trunc = (flags & MSG_TRUNC) != 0;
        let want_cred = self.rx.passcred.load(Ordering::Acquire);

        let (peer_addr, timeout_ns, fallback_cred) = {
            let inner = self.inner.lock();
            if matches!(self.sock_type, SockType::Stream | SockType::SeqPacket)
                && inner.state != UnixState::Connected
            {
                return Err(Errno::ENOTCONN);
            }
            let fc = inner.peer_cred.map(|(p, u, g)| UCred {
                pid: p as i32,
                uid: u,
                gid: g,
            });
            (
                inner.peer_addr.clone().map(SocketAddr::Unix),
                inner.rcv_timeout_ns,
                fc,
            )
        };

        loop {
            {
                let mut rx = self.rx.inner.lock();
                if rx.has_readable() {
                    let res = match self.sock_type {
                        SockType::Stream => Self::recv_stream_locked(
                            &mut rx,
                            buf,
                            peek,
                            peer_addr.clone(),
                            want_cred,
                            fallback_cred,
                        ),
                        SockType::Dgram | SockType::SeqPacket => {
                            Self::recv_packet_locked(&mut rx, buf, peek, trunc, want_cred, fallback_cred)
                        }
                        SockType::Raw => return Err(Errno::ESOCKTNOSUPPORT),
                    };
                    drop(rx);
                    if !peek {
                        self.rx.tx_wait.wake_all();
                    }
                    return Ok(res);
                }
                if rx.local_shut_rd || (self.sock_type != SockType::Dgram && rx.peer_closed) {
                    return Ok((0, peer_addr, ScmAncillary::new()));
                }
                if dontwait {
                    return Err(Errno::EAGAIN);
                }
            }

            self.rx.rx_wait.wait_until_with(
                || {
                    let rx = self.rx.inner.lock();
                    rx.has_readable()
                        || rx.local_shut_rd
                        || (self.sock_type != SockType::Dgram && rx.peer_closed)
                },
                || {},
                timeout_ns,
                false,
            )?;
        }
    }

    /// Stream read preserving exact Linux `SCM_RIGHTS` & `SCM_CREDENTIALS` ancillary boundaries.
    fn recv_stream_locked(
        rx: &mut UnixRxInner,
        buf: &mut [u8],
        peek: bool,
        fallback_peer: Option<SocketAddr>,
        want_cred: bool,
        fallback_cred: Option<UCred>,
    ) -> (usize, Option<SocketAddr>, ScmAncillary) {
        let mut copied = 0usize;
        let mut rights = ScmRights::new();
        let mut cred: Option<UCred> = None;
        let mut sender = None;
        let mut first = true;

        // Always drain older plain-stream ring bytes before any subsequent ancillary messages.
        if !rx.stream_ring.is_empty() {
            let n = if peek {
                rx.stream_ring.peek_bytes(buf)
            } else {
                let r = rx.stream_ring.read_bytes(buf);
                rx.queued_bytes = rx.queued_bytes.saturating_sub(r);
                r
            };
            copied += n;
            if want_cred {
                cred = fallback_cred;
            }
            if peek || copied >= buf.len() || rx.queue.is_empty() {
                return (copied, fallback_peer, ScmAncillary { rights, cred });
            }
            first = false;
        }

        while let Some(front) = rx.queue.front_mut() {
            if !first
                && (!front.rights.is_empty() || (want_cred && front.cred != cred))
            {
                // Never coalesce across a new SCM_RIGHTS or differing SCM_CREDENTIALS boundary.
                break;
            }
            if sender.is_none() {
                sender = front.sender.clone();
            }
            if first {
                if !front.rights.is_empty() {
                    if peek {
                        rights.files = front.rights.clone();
                    } else {
                        rights.files = core::mem::take(&mut front.rights);
                    }
                }
                if want_cred {
                    cred = front.cred.or(fallback_cred);
                }
            }

            let avail = front.remaining();
            let space = buf.len().saturating_sub(copied);
            let take = avail.min(space);
            if take > 0 {
                buf[copied..copied + take]
                    .copy_from_slice(&front.data.as_slice()[front.offset..front.offset + take]);
                copied += take;
                if !peek {
                    front.offset += take;
                    rx.queued_bytes = rx.queued_bytes.saturating_sub(take);
                }
            }

            let exhausted = front.remaining() == 0;
            if peek {
                break;
            }
            if exhausted {
                rx.queue.pop_front();
            }
            first = false;

            if copied >= buf.len() {
                break;
            }
            // If a zero-byte control-only message delivered rights or credentials, return immediately.
            if (!rights.is_empty() || cred.is_some()) && copied == 0 {
                break;
            }
        }

        (copied, sender.or(fallback_peer), ScmAncillary { rights, cred })
    }

    /// Discrete message read for `SOCK_DGRAM` and `SOCK_SEQPACKET`.
    fn recv_packet_locked(
        rx: &mut UnixRxInner,
        buf: &mut [u8],
        peek: bool,
        trunc: bool,
        want_cred: bool,
        fallback_cred: Option<UCred>,
    ) -> (usize, Option<SocketAddr>, ScmAncillary) {
        if peek {
            let front = rx.queue.front().unwrap();
            let full_len = front.data.len();
            let copy = full_len.min(buf.len());
            buf[..copy].copy_from_slice(&front.data.as_slice()[..copy]);
            let ret = if trunc { full_len } else { copy };
            let cred = if want_cred {
                front.cred.or(fallback_cred)
            } else {
                None
            };
            return (
                ret,
                front.sender.clone(),
                ScmAncillary {
                    rights: ScmRights {
                        files: front.rights.clone(),
                    },
                    cred,
                },
            );
        }

        let msg = rx.queue.pop_front().unwrap();
        let full_len = msg.data.len();
        rx.queued_bytes = rx.queued_bytes.saturating_sub(full_len);
        let copy = full_len.min(buf.len());
        buf[..copy].copy_from_slice(&msg.data.as_slice()[..copy]);
        let ret = if trunc { full_len } else { copy };
        let cred = if want_cred {
            msg.cred.or(fallback_cred)
        } else {
            None
        };
        (
            ret,
            msg.sender,
            ScmAncillary {
                rights: ScmRights { files: msg.rights },
                cred,
            },
        )
    }

    pub fn shutdown(&self, how: i32) -> SysResult<()> {
        let mut notify_peer: Option<Arc<UnixRxQueue>> = None;
        let shut_rd;
        let shut_wr;
        match how {
            SHUT_RD => {
                shut_rd = true;
                shut_wr = false;
            }
            SHUT_WR => {
                shut_rd = false;
                shut_wr = true;
            }
            SHUT_RDWR => {
                shut_rd = true;
                shut_wr = true;
            }
            _ => return Err(Errno::EINVAL),
        }

        if shut_rd {
            self.rx.mark_local_shut_rd();
        }
        if shut_wr {
            let mut inner = self.inner.lock();
            inner.shut_wr = true;
            if self.sock_type != SockType::Dgram {
                notify_peer = inner.peer_rx.clone();
            }
        }
        if let Some(prx) = notify_peer {
            prx.mark_peer_closed();
        }
        Ok(())
    }

    pub fn getsockname(&self) -> SysResult<SocketAddr> {
        let inner = self.inner.lock();
        Ok(inner
            .local_addr
            .clone()
            .map(SocketAddr::Unix)
            .unwrap_or(SocketAddr::Unspecified))
    }

    pub fn getpeername(&self) -> SysResult<SocketAddr> {
        let inner = self.inner.lock();
        if inner.state != UnixState::Connected {
            return Err(Errno::ENOTCONN);
        }
        Ok(inner
            .peer_addr
            .clone()
            .map(SocketAddr::Unix)
            .unwrap_or(SocketAddr::Unspecified))
    }

    pub fn poll(&self, events: PollEvents) -> PollEvents {
        let (state, shut_wr, has_accept, peer_rx) = {
            let inner = self.inner.lock();
            (
                inner.state,
                inner.shut_wr,
                !inner.accept_queue.is_empty(),
                inner.peer_rx.clone(),
            )
        };

        let mut ready = PollEvents::EMPTY;
        match state {
            UnixState::Listening => {
                if has_accept {
                    ready |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
                }
            }
            UnixState::Connected | UnixState::Unconnected => {
                let (has_data, peer_closed, local_shut_rd) = {
                    let rx = self.rx.inner.lock();
                    (rx.has_readable(), rx.peer_closed, rx.local_shut_rd)
                };
                if has_data || local_shut_rd || (self.sock_type != SockType::Dgram && peer_closed) {
                    ready |= PollEvents::POLLIN | PollEvents::POLLRDNORM;
                }
                if self.sock_type != SockType::Dgram && peer_closed {
                    ready |= PollEvents::POLLRDHUP;
                }

                if self.sock_type == SockType::Dgram {
                    if !shut_wr {
                        ready |= PollEvents::POLLOUT | PollEvents::POLLWRNORM;
                    }
                } else if let Some(ref prx) = peer_rx {
                    let (peer_shut_rd, has_space) = {
                        let p = prx.inner.lock();
                        (p.local_shut_rd, p.queued_bytes < p.buf_cap)
                    };
                    if peer_shut_rd {
                        ready |= PollEvents::POLLHUP | PollEvents::POLLERR;
                    } else if !shut_wr && has_space {
                        ready |= PollEvents::POLLOUT | PollEvents::POLLWRNORM;
                    }
                    if peer_closed && (shut_wr || peer_shut_rd) {
                        ready |= PollEvents::POLLHUP;
                    }
                }
            }
        }

        let always = PollEvents::POLLERR | PollEvents::POLLHUP | PollEvents::POLLNVAL;
        ready & (events | always)
    }

    pub fn set_rcvbuf(&self, bytes: usize) {
        let cap = bytes.clamp(4096, 4 * 1024 * 1024);
        let mut rx = self.rx.inner.lock();
        rx.buf_cap = cap;
        rx.stream_ring.set_capacity(cap);
    }

    pub fn rcvbuf(&self) -> usize {
        self.rx.inner.lock().buf_cap
    }

    pub fn set_sndbuf(&self, bytes: usize) {
        self.inner.lock().sndbuf = bytes.clamp(4096, 4 * 1024 * 1024);
    }

    pub fn sndbuf(&self) -> usize {
        self.inner.lock().sndbuf
    }

    pub fn set_rcv_timeout(&self, ns: Option<u64>) {
        self.inner.lock().rcv_timeout_ns = ns;
    }

    pub fn rcv_timeout(&self) -> Option<u64> {
        self.inner.lock().rcv_timeout_ns
    }

    pub fn set_snd_timeout(&self, ns: Option<u64>) {
        self.inner.lock().snd_timeout_ns = ns;
    }

    pub fn snd_timeout(&self) -> Option<u64> {
        self.inner.lock().snd_timeout_ns
    }

    pub fn is_listening(&self) -> bool {
        self.inner.lock().state == UnixState::Listening
    }

    pub fn take_error(&self) -> i32 {
        let mut inner = self.inner.lock();
        let e = inner.so_error;
        inner.so_error = 0;
        e
    }
}

impl Drop for UnixSocket {
    fn drop(&mut self) {
        self.rx.mark_local_shut_rd();
        let (local_addr, peer_rx) = {
            let mut inner = self.inner.lock();
            (inner.local_addr.take(), inner.peer_rx.take())
        };
        if self.sock_type != SockType::Dgram {
            if let Some(prx) = peer_rx {
                prx.mark_peer_closed();
            }
        }
        if let Some(name) = local_addr {
            if let Some(stack) = self.stack.upgrade() {
                stack.unix_registry().unbind(&name, self as *const UnixSocket);
            }
        }
    }
}
