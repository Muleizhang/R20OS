#!/usr/bin/env python3
"""Rootless (fakeroot) Alpine v3.21 x86_64 minimal modern desktop ext4 builder for R20.

Builds r20/build/desktop-x86_64.img (768 MiB ext4, 4 KiB blocks, e2fsck -fn verified)
containing a zero-OpenRC, zero-dbus, zero-elogind, zero-polkit Wayland + XWayland
desktop stack:
  seatd + labwc + xwayland + Mesa (llvmpipe/swrast) + wbg + yambar + foot + fuzzel +
  galculator + mousepad + xclock + xeyes + xdpyinfo + xsetroot + dillo + curl + apk.

Caches apk-tools-static and downloaded .apk files under r20/build/cache/ so rebuilds
are fast and reproducible. Zero external Python dependencies (stdlib only).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zlib
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_ROOT = SCRIPT_DIR.parent
DEFAULT_BUILD_DIR = R20_ROOT / "build"
DEFAULT_CACHE_DIR = DEFAULT_BUILD_DIR / "cache"
DEFAULT_OUTPUT = DEFAULT_BUILD_DIR / "desktop-x86_64.img"

DEFAULT_MIRROR = "https://dl-cdn.alpinelinux.org/alpine"
DEFAULT_RELEASE = "v3.21"
DEFAULT_SIZE_MB = 1536

# Minimal zero-OpenRC / zero-dbus / zero-elogind / zero-polkit Alpine v3.21 desktop stack.
DESKTOP_PACKAGES: tuple[str, ...] = (
    # Base + networking + package management
    "musl",
    "busybox",
    "alpine-baselayout",
    "alpine-keys",
    "apk-tools",
    "ca-certificates",
    "curl",
    # Wayland + XWayland + Mesa software GL/EGL/GBM
    "seatd",
    "labwc",
    "xwayland",
    "mesa-dri-gallium",
    "mesa-egl",
    "mesa-gles",
    "mesa-gbm",
    "mesa-gl",
    "font-dejavu",
    "font-noto",
    "swaybg",
    # Terminal, panel, launcher
    "foot",
    "yambar",
    "fuzzel",
    # Real GUI apps: Firefox + GTK3 Wayland + X11 XWayland + ultra-light fallback browser
    "firefox",
    "galculator",
    "mousepad",
    "xclock",
    "xeyes",
    "xdpyinfo",
    "xsetroot",
    "dillo",
)

LABWC_RC_XML = """<?xml version="1.0" encoding="UTF-8"?>
<labwc_config>
  <core>
    <xwayland>yes</xwayland>
  </core>

  <theme>
    <name>R20-Dark</name>
    <cornerRadius>8</cornerRadius>
    <font name="DejaVu Sans" size="10" />
  </theme>

  <keyboard>
    <!-- <default /> MUST come first so labwc keeps built-in window/focus bindings -->
    <default />
    <keybind key="A-Return">
      <action name="Execute" command="foot" />
    </keybind>
    <keybind key="W-Return">
      <action name="Execute" command="foot" />
    </keybind>
    <keybind key="A-d">
      <action name="Execute" command="fuzzel" />
    </keybind>
    <keybind key="W-d">
      <action name="Execute" command="fuzzel" />
    </keybind>
    <keybind key="A-b">
      <action name="Execute" command="r20-firefox" />
    </keybind>
    <keybind key="W-b">
      <action name="Execute" command="r20-firefox" />
    </keybind>
    <keybind key="A-F4">
      <action name="Close" />
    </keybind>
    <keybind key="W-q">
      <action name="Close" />
    </keybind>
    <keybind key="W-Escape">
      <action name="Exit" />
    </keybind>
  </keyboard>

  <mouse>
    <!-- <default /> MUST come first so titlebar drag, click-to-focus, resize, buttons work -->
    <default />
    <context name="Root">
      <mousebind button="Right" action="Press">
        <action name="ShowMenu" menu="root-menu" />
      </mousebind>
    </context>
  </mouse>
</labwc_config>
"""

LABWC_MENU_XML = """<?xml version="1.0" encoding="UTF-8"?>
<openbox_menu>
  <menu id="root-menu" label="R20 Desktop">
    <item label="Terminal (foot)">
      <action name="Execute" command="foot" />
    </item>
    <item label="Launcher (fuzzel)">
      <action name="Execute" command="fuzzel" />
    </item>
    <separator />
    <item label="Calculator (galculator)">
      <action name="Execute" command="galculator" />
    </item>
    <item label="Text Editor (mousepad)">
      <action name="Execute" command="mousepad" />
    </item>
    <item label="Web Browser (Firefox)">
      <action name="Execute" command="r20-firefox" />
    </item>
    <item label="Lite Browser (dillo)">
      <action name="Execute" command="dillo https://example.com" />
    </item>
    <separator />
    <item label="X11 Clock (xclock)">
      <action name="Execute" command="xclock" />
    </item>
    <item label="X11 Eyes (xeyes)">
      <action name="Execute" command="xeyes" />
    </item>
    <separator />
    <item label="Reconfigure">
      <action name="Reconfigure" />
    </item>
    <item label="Exit Desktop">
      <action name="Exit" />
    </item>
  </menu>
</openbox_menu>
"""

LABWC_THEMERC = """# R20-Dark Openbox/labwc theme
border.width: 2
padding.width: 8
window.titlebar.padding.width: 8
window.titlebar.padding.height: 4

window.active.title.bg.color: #1e293b
window.active.label.text.color: #f8fafc
window.active.button.unpressed.image.color: #cbd5e1
window.active.border.color: #38bdf8

window.inactive.title.bg.color: #0f172a
window.inactive.label.text.color: #94a3b8
window.inactive.button.unpressed.image.color: #64748b
window.inactive.border.color: #334155

menu.overlap.x: 0
menu.items.bg.color: #0f172a
menu.items.text.color: #e2e8f0
menu.items.active.bg.color: #0284c7
menu.items.active.text.color: #ffffff
menu.separator.color: #334155
menu.border.width: 1
menu.border.color: #38bdf8
"""

LABWC_AUTOSTART = """#!/bin/sh
# R20 labwc session autostart
swaybg -c '#131d36' >/tmp/swaybg.log 2>&1 &
yambar >/tmp/yambar.log 2>&1 &

if [ "${R20_DESKTOP_MODE:-desktop}" = "desktop-smoke" ]; then
    /usr/local/bin/r20-desktop-smoke &
else
    foot >/tmp/foot.log 2>&1 &
fi
"""

YAMBAR_CONFIG_YML = """bar:
  height: 30
  location: top
  background: 0f172aff
  foreground: e2e8f0ff
  font: DejaVu Sans:pixelsize=13
  spacing: 8
  margin: 12
  border:
    bottom-width: 1
    color: 38bdf8ff

  left:
    - label:
        content:
          string:
            text: " R20 Pure-Rust OS "
            foreground: 38bdf8ff
            font: DejaVu Sans:style=Bold:pixelsize=13
    - label:
        content:
          string:
            text: "Alt+Enter: Terminal  |  Alt+B: Firefox  |  Alt+D: Launcher  |  Right-Click: Menu"
            foreground: 94a3b8ff

  center:
    - clock:
        time-format: "%H:%M:%S"
        date-format: "%Y-%m-%d"
        content:
          string:
            text: "{date}  {time}"
            foreground: f8fafcff

  right:
    - mem:
        poll-interval: 2000
        content:
          string:
            text: "MEM {used:mb}M/{total:mb}M"
            foreground: 7dd3fcff
    - cpu:
        poll-interval: 2000
        content:
          map:
            conditions:
              id < 0:
                string:
                  text: "CPU {cpu}%"
                  foreground: 86efacff
    - script:
        path: /usr/local/bin/r20-bar-net
        poll-interval: 5000
        content:
          string:
            text: "NET {ip}"
            foreground: a5f3fcff
"""

BAR_NET_SCRIPT = """#!/bin/sh
IP="$(ip -4 -o addr show eth0 2>/dev/null | awk '{print $4}' | cut -d/ -f1)"
[ -n "$IP" ] || IP="down"
printf 'ip|string|%s\n\n' "$IP"
"""

FOOT_INI = """[main]
font=DejaVu Sans Mono:size=11
pad=10x8
initial-window-size-pixels=920x580

[colors]
alpha=1.0
background=0f172a
foreground=e2e8f0
regular0=1e293b
regular1=f87171
regular2=4ade80
regular3=facc15
regular4=60a5fa
regular5=c084fc
regular6=22d3ee
regular7=e2e8f0
bright0=475569
bright1=fca5a5
bright2=86efac
bright3=fde047
bright4=93c5fd
bright5=d8b4fe
bright6=67e8f9
bright7=f8fafc
"""

FUZZEL_INI = """[main]
font=DejaVu Sans:size=12
terminal=foot
prompt="R20 > "
width=36
horizontal-pad=16
vertical-pad=12
inner-pad=6

[colors]
background=0f172af2
text=e2e8f0ff
match=38bdf8ff
selection=0284c7ff
selection-text=ffffffff
border=38bdf8ff

[border]
width=2
radius=8
"""

FONTS_LOCAL_CONF = """<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <alias>
    <family>sans-serif</family>
    <prefer><family>DejaVu Sans</family></prefer>
  </alias>
  <alias>
    <family>serif</family>
    <prefer><family>DejaVu Serif</family></prefer>
  </alias>
  <alias>
    <family>monospace</family>
    <prefer><family>DejaVu Sans Mono</family></prefer>
  </alias>
</fontconfig>
"""

DESKTOP_INIT_SCRIPT = """#!/bin/sh
# R20 Alpine Wayland + XWayland Desktop PID 1 Init (zero OpenRC/dbus/elogind)

export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HOME=/root
export USER=root
export LOGNAME=root
export TERM=xterm-256color
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

# Ensure pseudo filesystems and runtime directories exist
for d in /proc /sys /dev /dev/pts /dev/shm /tmp /run /tmp/.X11-unix; do
    [ -d "$d" ] || mkdir -p "$d"
done
chmod 1777 /tmp /dev/shm /tmp/.X11-unix 2>/dev/null || true

[ -e /proc/cmdline ] || mount -t proc proc /proc 2>/dev/null || true
[ -e /sys/kernel ]   || mount -t sysfs sysfs /sys 2>/dev/null || true
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mount -t devpts devpts /dev/pts 2>/dev/null || true
mount -t tmpfs tmpfs /dev/shm 2>/dev/null || true
mount -t tmpfs tmpfs /run 2>/dev/null || true
mount -t tmpfs tmpfs /tmp 2>/dev/null || true
mkdir -p /tmp/.X11-unix /tmp/xdg-root /run/udev/data
chmod 1777 /tmp /dev/shm /tmp/.X11-unix 2>/dev/null || true
chmod 0700 /tmp/xdg-root 2>/dev/null || true

# Populate minimal /run/udev/data database from live kernel /sys attributes so
# libudev + libinput + wlroots classify DRM & VirtIO-Input devices with zero udevd daemon.
populate_udev_db() {
    mkdir -p /run/udev/data
    if [ -r /sys/class/drm/card0/dev ]; then
        DEV="$(cat /sys/class/drm/card0/dev)"
        cat > "/run/udev/data/c${DEV}" <<'EOF'
I:100000
E:ID_PATH=pci-0000:00:02.0
E:ID_PATH_TAG=pci-0000_00_02_0
E:ID_SEAT=seat0
E:ID_FOR_SEAT=drm-pci-0000_00_02_0
G:seat
G:master-of-seat
G:uaccess
EOF
    fi
    if [ -r /sys/class/drm/renderD128/dev ]; then
        DEV="$(cat /sys/class/drm/renderD128/dev)"
        cat > "/run/udev/data/c${DEV}" <<'EOF'
I:100000
E:ID_PATH=pci-0000:00:02.0
E:ID_PATH_TAG=pci-0000_00_02_0
G:uaccess
EOF
    fi
    for ev in /sys/class/input/event*; do
        [ -r "$ev/dev" ] || continue
        DEV="$(cat "$ev/dev")"
        NAME="$(cat "$ev/device/name" 2>/dev/null || cat "$ev/name" 2>/dev/null || true)"
        REL="$(cat "$ev/device/capabilities/rel" 2>/dev/null || echo 0)"
        ABS="$(cat "$ev/device/capabilities/abs" 2>/dev/null || echo 0)"
        IS_PTR=0
        case "$REL:$ABS" in
            0:0|0:|":0"|":") ;;
            *) IS_PTR=1 ;;
        esac
        case "$NAME" in
            *[Mm]ouse*|*[Tt]ablet*|*[Pp]ointer*) IS_PTR=1 ;;
        esac
        if [ "$IS_PTR" -eq 1 ]; then
            cat > "/run/udev/data/c${DEV}" <<EOF
I:100000
E:ID_INPUT=1
E:ID_INPUT_MOUSE=1
E:ID_BUS=pci
E:ID_SEAT=seat0
E:ID_PATH=pci-0000:00:03.0
E:ID_PATH_TAG=pci-0000_00_03_0
G:seat
G:uaccess
EOF
        else
            cat > "/run/udev/data/c${DEV}" <<EOF
I:100000
E:ID_INPUT=1
E:ID_INPUT_KEY=1
E:ID_INPUT_KEYBOARD=1
E:ID_BUS=pci
E:ID_SEAT=seat0
E:ID_PATH=pci-0000:00:03.0
E:ID_PATH_TAG=pci-0000_00_03_0
G:seat
G:uaccess
EOF
        fi
    done
}
populate_udev_db

# Parse kernel cmdline (r20.mode=..., r20.proxy=..., r20.desktop_hold=..., r20.host_http=..., r20.expect_input=...)
MODE="${R20_MODE:-}"
PROXY_URL=""
DESKTOP_HOLD="1"
HOST_HTTP_URL=""
EXPECT_INPUT="0"
if [ -r /proc/cmdline ]; then
    CMDLINE="$(cat /proc/cmdline 2>/dev/null || true)"
    for tok in $CMDLINE; do
        case "$tok" in
            r20.mode=*)         [ -n "$MODE" ] || MODE="${tok#r20.mode=}" ;;
            r20.proxy=*)        PROXY_URL="${tok#r20.proxy=}" ;;
            r20.desktop_hold=*) DESKTOP_HOLD="${tok#r20.desktop_hold=}" ;;
            r20.host_http=*)    HOST_HTTP_URL="${tok#r20.host_http=}" ;;
            r20.expect_input=*) EXPECT_INPUT="${tok#r20.expect_input=}" ;;
        esac
    done
fi
[ -n "$MODE" ] || MODE="desktop"
export R20_DESKTOP_HOLD="$DESKTOP_HOLD"
export R20_HOST_HTTP_URL="$HOST_HTTP_URL"
export R20_EXPECT_INPUT="$EXPECT_INPUT"

if [ -n "$PROXY_URL" ]; then
    export http_proxy="$PROXY_URL"
    export https_proxy="$PROXY_URL"
    export HTTP_PROXY="$PROXY_URL"
    export HTTPS_PROXY="$PROXY_URL"
    export no_proxy="localhost,127.0.0.1,10.0.2.2,10.0.2.3"
    echo "[r20-desktop] inherited proxy: $PROXY_URL"
fi

echo "R20_USERSPACE_READY"
echo "[r20-desktop] mode=$MODE root=ext4-alpine-v3.21"

if [ "$MODE" = "interactive" ] || [ "$MODE" = "shell" ]; then
    echo "R20_INTERACTIVE_SHELL"
    exec /bin/sh
fi

# Start seatd (zero elogind/polkit/dbus)
rm -f /run/seatd.sock
seatd -u root -g root >/tmp/seatd.log 2>&1 &
SEATD_PID=$!

i=0
while [ ! -S /run/seatd.sock ] && [ "$i" -lt 50 ]; do
    usleep 100000 2>/dev/null || sleep 1
    i=$((i + 1))
done
if [ -S /run/seatd.sock ]; then
    echo "[r20-desktop] seatd ready at /run/seatd.sock (pid=$SEATD_PID)"
else
    echo "[r20-desktop] WARNING: /run/seatd.sock did not appear; seatd log:"
    cat /tmp/seatd.log 2>/dev/null || true
fi

export XDG_RUNTIME_DIR=/tmp/xdg-root
export XDG_CONFIG_HOME=/root/.config
export XDG_CACHE_HOME=/root/.cache
export XDG_DATA_HOME=/root/.local/share
export WLR_RENDERER=pixman
export WLR_NO_HARDWARE_CURSORS=1
export LIBSEAT_BACKEND=seatd
export SEATD_SOCK=/run/seatd.sock
export GDK_BACKEND=wayland
export QT_QPA_PLATFORM=wayland
export MOZ_ENABLE_WAYLAND=1
export MOZ_DISABLE_CONTENT_SANDBOX=1
export MOZ_DISABLE_GMP_SANDBOX=1
export MOZ_DISABLE_RDD_SANDBOX=1
export MOZ_DISABLE_SOCKET_PROCESS_SANDBOX=1
export MOZ_DISABLE_UTILITY_SANDBOX=1
export MOZ_DBUS_REMOTE=0
export NO_AT_BRIDGE=1
export XKB_DEFAULT_LAYOUT=us
export R20_DESKTOP_MODE="$MODE"

mkdir -p "$XDG_CACHE_HOME" "$XDG_DATA_HOME"

echo "[r20-desktop] launching labwc (WLR_RENDERER=$WLR_RENDERER, XWayland enabled)..."
labwc >/tmp/labwc.log 2>&1
LABWC_RC=$?
echo "[r20-desktop] labwc exited with rc=$LABWC_RC"
if [ "$LABWC_RC" -ne 0 ]; then
    cat /tmp/labwc.log 2>/dev/null || true
fi

kill "$SEATD_PID" 2>/dev/null || true

if [ "$MODE" = "desktop-smoke" ]; then
    sync 2>/dev/null || true
    poweroff -f 2>/dev/null || poweroff 2>/dev/null || halt -f 2>/dev/null || true
    sleep 1 2>/dev/null || true
else
    echo "R20_INTERACTIVE_SHELL"
    exec /bin/sh
fi
"""

DESKTOP_SMOKE_SCRIPT = """#!/bin/sh
# Automated end-to-end desktop + network verification launched by labwc autostart
# when kernel cmdline specifies r20.mode=desktop-smoke.

OUT="/dev/console"
[ -w "$OUT" ] || OUT="/dev/ttyS0"
[ -w "$OUT" ] || OUT="/proc/self/fd/1"

log() { echo "$1" > "$OUT" 2>/dev/null || echo "$1"; }
FAIL=0
pass() { log "[DESKTOP PASS] $1"; }
fail() { log "[DESKTOP FAIL] $1"; FAIL=$((FAIL + 1)); }

log "[desktop-smoke] starting automated Alpine labwc + XWayland + SLIRP verification..."
sleep 1

# 1. Verify seatd + Wayland compositor display
if [ -S /run/seatd.sock ] && [ -n "${WAYLAND_DISPLAY:-}" ] && [ -S "$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY" ]; then
    pass "seatd + labwc WAYLAND_DISPLAY=$WAYLAND_DISPLAY"
else
    fail "seatd/labwc missing (WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-unset})"
fi

# 2. Verify yambar top bar running
if ps | grep -v grep | grep -q yambar; then
    pass "yambar panel active"
else
    fail "yambar panel not running (see /tmp/yambar.log)"
    cat /tmp/yambar.log > "$OUT" 2>/dev/null || true
fi

# 3. Real HTTPS networking via curl (DNS 10.0.2.3 + TLS + SLIRP)
if curl -fsSL --max-time 20 \
    https://dl-cdn.alpinelinux.org/alpine/v3.21/main/x86_64/APKINDEX.tar.gz \
    -o /tmp/smoke_apkindex.tar.gz 2>/tmp/curl.err; then
    SZ="$(wc -c < /tmp/smoke_apkindex.tar.gz | tr -d ' \\t')"
    if [ "${SZ:-0}" -gt 100000 ]; then
        pass "curl HTTPS download (${SZ} bytes)"
    else
        fail "curl HTTPS download too small (${SZ:-0} bytes)"
    fi
else
    fail "curl HTTPS failed: $(cat /tmp/curl.err 2>/dev/null)"
fi

# 4. Real Alpine apk update over HTTPS
if apk update >/tmp/apk_update.log 2>&1; then
    pass "apk update over HTTPS"
else
    fail "apk update failed: $(cat /tmp/apk_update.log 2>/dev/null)"
fi

# 4b. Optional 4 MiB host SLIRP HTTP integrity check (r20.host_http=http://10.0.2.2:<port>/...)
if [ -n "${R20_HOST_HTTP_URL:-}" ]; then
    if curl -fsSL --max-time 25 "$R20_HOST_HTTP_URL" -o /tmp/host_4m.bin 2>/tmp/host_curl.err; then
        HSZ="$(wc -c < /tmp/host_4m.bin | tr -d ' \t')"
        HSHA="$(sha256sum /tmp/host_4m.bin | awk '{print $1}')"
        pass "SLIRP host HTTP ${HSZ} bytes sha256=${HSHA}"
    else
        fail "SLIRP host HTTP failed: $(cat /tmp/host_curl.err 2>/dev/null)"
    fi
fi

# 5. Launch real Wayland terminal (foot) and verify live POSIX PTY execution
rm -f /tmp/foot_pty.out
foot -e /bin/sh -c 'printf "R20_FOOT_PTY_OK tty=%s\n" "$(tty)" > /tmp/foot_pty.out; echo "=== R20 Pure-Rust OS (labwc + XWayland) ==="; uname -a; ip -4 addr show eth0 2>/dev/null || ifconfig eth0 2>/dev/null || true; sleep 60' >/tmp/smoke_foot.log 2>&1 &
FOOT_PID=$!
i=0
while [ ! -s /tmp/foot_pty.out ] && [ "$i" -lt 30 ]; do
    usleep 100000 2>/dev/null || sleep 1
    i=$((i + 1))
done
if kill -0 "$FOOT_PID" 2>/dev/null && grep -q "R20_FOOT_PTY_OK tty=/dev/pts/" /tmp/foot_pty.out 2>/dev/null; then
    pass "foot Wayland terminal + live PTY ($(cat /tmp/foot_pty.out))"
elif kill -0 "$FOOT_PID" 2>/dev/null; then
    fail "foot alive (pid=$FOOT_PID) but PTY check failed ($(cat /tmp/foot_pty.out 2>/dev/null)): $(cat /tmp/smoke_foot.log 2>/dev/null)"
else
    fail "foot exited early: $(cat /tmp/smoke_foot.log 2>/dev/null)"
fi

# 6. Launch real GTK3 Wayland app (galculator)
galculator >/tmp/smoke_galc.log 2>&1 &
GALC_PID=$!
sleep 1
if kill -0 "$GALC_PID" 2>/dev/null; then
    pass "galculator GTK3 Wayland app alive (pid=$GALC_PID)"
else
    fail "galculator exited early: $(cat /tmp/smoke_galc.log 2>/dev/null)"
fi

# 7. Verify XWayland via xdpyinfo + xclock
if [ -n "${DISPLAY:-}" ]; then
    if timeout 10 xdpyinfo >/tmp/xdpyinfo.log 2>&1; then
        pass "XWayland xdpyinfo OK (DISPLAY=$DISPLAY)"
    else
        fail "XWayland xdpyinfo failed (DISPLAY=$DISPLAY): $(cat /tmp/xdpyinfo.log 2>/dev/null)"
        log "[diag labwc] $(cat /tmp/labwc.log 2>/dev/null | tr '\n' ' ')"
        log "[diag ps] $(ps 2>/dev/null | tr '\n' '; ')"
    fi
    xclock -geometry 180x180+36+56 >/tmp/smoke_xclock.log 2>&1 &
    XCLK_PID=$!
    sleep 1
    if kill -0 "$XCLK_PID" 2>/dev/null; then
        pass "xclock X11 app alive via XWayland (pid=$XCLK_PID)"
    else
        fail "xclock exited early: $(cat /tmp/smoke_xclock.log 2>/dev/null)"
    fi
else
    fail "XWayland DISPLAY unset"
fi

# 8. Launch lightweight web browser (dillo)
dillo -g 460x340+790+56 >/tmp/smoke_dillo.log 2>&1 &
DILLO_PID=$!
sleep 1
if kill -0 "$DILLO_PID" 2>/dev/null; then
    pass "dillo browser alive (pid=$DILLO_PID)"
else
    fail "dillo exited early: $(cat /tmp/smoke_dillo.log 2>/dev/null)"
fi

# Signal readiness for optional QMP screenshot + live input injection
log "R20_DESKTOP_WINDOWS_VISIBLE hold=${R20_DESKTOP_HOLD:-1}"
sleep "${R20_DESKTOP_HOLD:-1}"

# Optional live QMP keyboard shortcut verification (Alt+Return spawns a 2nd foot terminal)
if [ "${R20_EXPECT_INPUT:-0}" = "1" ]; then
    FOOT_CNT="$(ps | awk '/foot/ && !/awk/' | wc -l | tr -d ' \t')"
    if [ "${FOOT_CNT:-0}" -ge 2 ]; then
        pass "live QMP Alt+Return input received by labwc (foot_count=${FOOT_CNT})"
    else
        fail "live QMP Alt+Return input did not spawn 2nd foot (foot_count=${FOOT_CNT})"
    fi
    for lf in /tmp/swaybg.log /tmp/yambar.log /tmp/smoke_xclock.log /tmp/smoke_dillo.log /tmp/labwc.log; do
        if [ -s "$lf" ]; then
            log "[diag $lf] $(head -n 20 "$lf" | tr '\n' ' ')"
        fi
    done
fi

# Persist a verification record on the ext4 root filesystem (checked after shutdown + e2fsck -fn)
mkdir -p /var/log
printf "R20_EXT4_PERSIST_OK fail=%s date=%s\n" "$FAIL" "$(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo unknown)" > /var/log/r20-desktop-smoke.txt 2>/dev/null || true

if [ "$FAIL" -eq 0 ]; then
    log "R20_DESKTOP_SMOKE_OK"
    log "R20_ALL_TESTS_PASSED"
else
    log "R20_DESKTOP_SMOKE_FAILED count=$FAIL"
    log "R20_TESTS_FAILED count=$FAIL"
fi

pkill -TERM foot 2>/dev/null || kill "$FOOT_PID" 2>/dev/null || true
kill "$GALC_PID" "${XCLK_PID:-}" "$DILLO_PID" 2>/dev/null || true
pkill -TERM labwc 2>/dev/null || killall -TERM labwc 2>/dev/null || true
"""


def make_gradient_wallpaper_bmp(width: int = 1920, height: int = 1080) -> bytes:
    """Generate a crisp modern dark slate-to-indigo 24-bit BMP wallpaper (loaded natively by gdk-pixbuf)."""
    row_stride = (width * 3 + 3) & ~3
    pad = b"\x00" * (row_stride - width * 3)
    pixels = bytearray(row_stride * height)
    for y in range(height):
        ty = y / max(height - 1, 1)
        row_off = (height - 1 - y) * row_stride
        pos = row_off
        for x in range(width):
            tx = x / max(width - 1, 1)
            dx = tx - 0.72
            dy = ty - 0.28
            dist2 = dx * dx + dy * dy
            glow = max(0.0, 1.0 - dist2 * 2.4)
            r = min(255, int(15 + 18 * tx + 26 * glow))
            g = min(255, int(25 + 26 * ty + 64 * glow))
            b = min(255, int(48 + 44 * (1.0 - ty) + 108 * glow))
            pixels[pos] = b
            pixels[pos + 1] = g
            pixels[pos + 2] = r
            pos += 3
        if pad:
            pixels[pos : pos + len(pad)] = pad
    file_size = 54 + len(pixels)
    header = struct.pack(
        "<2sIHHI IIIHHIIIIII",
        b"BM",
        file_size,
        0,
        0,
        54,
        40,
        width,
        height,
        1,
        24,
        0,
        len(pixels),
        2835,
        2835,
        0,
        0,
    )
    return header + bytes(pixels)


def make_gradient_wallpaper_png(width: int = 1920, height: int = 1080) -> bytes:
    """Generate a crisp modern dark slate-to-indigo PNG wallpaper with pure stdlib."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0 (None)
        ty = y / max(height - 1, 1)
        for x in range(width):
            tx = x / max(width - 1, 1)
            # Subtle radial glow near upper-right on a deep slate-indigo backdrop
            dx = tx - 0.72
            dy = ty - 0.28
            dist2 = dx * dx + dy * dy
            glow = max(0.0, 1.0 - dist2 * 2.4)
            r = min(255, int(13 + 16 * tx + 20 * glow))
            g = min(255, int(22 + 24 * ty + 52 * glow))
            b = min(255, int(44 + 42 * (1.0 - ty) + 90 * glow))
            rows.append(r)
            rows.append(g)
            rows.append(b)

    def png_chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", idat)
        + png_chunk(b"IEND", b"")
    )


def find_tool(names: tuple[str, ...]) -> str:
    for name in names:
        p = shutil.which(name)
        if p:
            return p
        for d in ("/usr/sbin", "/sbin", "/usr/bin", "/bin"):
            cand = Path(d) / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    raise RuntimeError(f"required host tool not found: {' / '.join(names)}")


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
        )
    return proc


def ensure_apk_static(mirror: str, release: str, cache_dir: Path) -> Path:
    """Download and extract apk.static into cache_dir/apk-tools/x86_64/."""
    tools_dir = cache_dir / "apk-tools" / "x86_64"
    apk_bin = tools_dir / "extract" / "sbin" / "apk.static"
    if apk_bin.is_file() and os.access(apk_bin, os.X_OK):
        return apk_bin

    tools_dir.mkdir(parents=True, exist_ok=True)
    index_url = f"{mirror.rstrip('/')}/{release}/main/x86_64/"
    print(f"[mk_desktop_rootfs] resolving apk-tools-static from {index_url} ...")
    html = urllib.request.urlopen(index_url, timeout=30).read().decode("utf-8", errors="replace")
    matches = sorted(set(re.findall(r'apk-tools-static-[0-9][^"<>]*\.apk', html)))
    if not matches:
        raise RuntimeError(f"could not find apk-tools-static-*.apk in {index_url}")
    pkg_name = matches[-1]
    apk_file = tools_dir / pkg_name
    if not apk_file.is_file():
        url = f"{index_url}{pkg_name}"
        print(f"[mk_desktop_rootfs] downloading {url} ...")
        tmp = apk_file.with_suffix(".apk.tmp")
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        os.replace(tmp, apk_file)

    extract_dir = tools_dir / "extract"
    extract_tmp = tools_dir / "extract.tmp"
    shutil.rmtree(extract_tmp, ignore_errors=True)
    extract_tmp.mkdir(parents=True, exist_ok=True)
    # APKv2 archives are concatenated gzip tar streams; use host tar -xzf.
    run_cmd(["tar", "-xzf", str(apk_file), "-C", str(extract_tmp)])
    shutil.rmtree(extract_dir, ignore_errors=True)
    os.replace(extract_tmp, extract_dir)

    if not apk_bin.is_file():
        raise RuntimeError(f"apk.static missing after extraction: {apk_bin}")
    apk_bin.chmod(0o755)
    return apk_bin


def synthesize_busybox_symlinks(stage: Path) -> int:
    """Create /bin/*, /sbin/*, /usr/bin/*, /usr/sbin/* busybox symlinks without clobbering."""
    bb = stage / "bin" / "busybox"
    ld = stage / "lib" / "ld-musl-x86_64.so.1"
    applets: list[str] = []
    if bb.is_file() and ld.is_file():
        p = run_cmd(
            [str(ld), "--library-path", f"{stage}/lib:{stage}/usr/lib", str(bb), "--list-full"],
            check=False,
        )
        if p.returncode == 0:
            applets = [l.strip() for l in p.stdout.splitlines() if l.strip()]

    if not applets:
        applets = [
            f"bin/{a}"
            for a in (
                "sh", "ash", "cat", "chmod", "chown", "cp", "dd", "df", "dmesg", "echo",
                "false", "grep", "gzip", "hostname", "kill", "ln", "ls", "mkdir", "mknod",
                "mktemp", "more", "mount", "mv", "netstat", "pidof", "ping", "ps", "pwd",
                "rm", "rmdir", "sed", "sleep", "stat", "stty", "su", "sync", "tar", "touch",
                "true", "umount", "uname", "usleep", "vi",
            )
        ] + [
            f"sbin/{a}" for a in ("halt", "ifconfig", "ip", "poweroff", "reboot", "route")
        ] + [
            f"usr/bin/{a}"
            for a in (
                "[", "[[", "awk", "basename", "clear", "cmp", "cut", "diff", "dirname",
                "du", "env", "expr", "find", "free", "head", "hexdump", "id", "killall",
                "less", "md5sum", "nc", "nproc", "pgrep", "pkill", "printf", "readlink",
                "realpath", "seq", "sha256sum", "sort", "tail", "tee", "test", "top",
                "tr", "tty", "uniq", "uptime", "wc", "wget", "which", "xargs", "yes",
            )
        ]

    created = 0
    for rel in applets:
        dst = stage / rel.lstrip("/")
        if dst.exists() or dst.is_symlink():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink("/bin/busybox", dst)
        created += 1
    return created


def synthesize_ca_bundle(stage: Path) -> int:
    """Concatenate installed Mozilla CA certificates into /etc/ssl/certs/ca-certificates.crt."""
    ca_root = stage / "usr" / "share" / "ca-certificates"
    certs_dir = stage / "etc" / "ssl" / "certs"
    certs_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = certs_dir / "ca-certificates.crt"

    crt_files = sorted(ca_root.rglob("*.crt")) if ca_root.is_dir() else []
    chunks: list[bytes] = []
    for f in crt_files:
        data = f.read_bytes().strip()
        if data:
            chunks.append(data + b"\n")
    bundle_path.write_bytes(b"".join(chunks))

    for link_path, target in (
        (stage / "etc" / "ssl" / "cert.pem", "certs/ca-certificates.crt"),
        (certs_dir / "ca-bundle.crt", "ca-certificates.crt"),
    ):
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(target, link_path)
    return len(crt_files)


def synthesize_gtk_caches(stage: Path) -> list[str]:
    """Generate GLib gschemas.compiled and Gdk-Pixbuf loaders.cache rootlessly on x86_64."""
    notes: list[str] = []
    ld = stage / "lib" / "ld-musl-x86_64.so.1"
    if not ld.is_file():
        return notes
    lib_path = f"{stage}/lib:{stage}/usr/lib"

    # 1. GLib schemas (required by GTK3 apps like mousepad/galculator)
    schema_compiler = stage / "usr" / "bin" / "glib-compile-schemas"
    schema_dir = stage / "usr" / "share" / "glib-2.0" / "schemas"
    if schema_compiler.is_file() and schema_dir.is_dir():
        p = run_cmd([str(ld), "--library-path", lib_path, str(schema_compiler), str(schema_dir)], check=False)
        if p.returncode == 0:
            notes.append("glib-compile-schemas ok")
        else:
            notes.append(f"glib-compile-schemas warn (rc={p.returncode})")

    # 2. Gdk-Pixbuf loaders.cache (required for PNG/SVG icons in GTK3 & labwc)
    query_loaders = stage / "usr" / "bin" / "gdk-pixbuf-query-loaders"
    pixbuf_base = stage / "usr" / "lib" / "gdk-pixbuf-2.0" / "2.10.0"
    loaders_dir = pixbuf_base / "loaders"
    if query_loaders.is_file() and loaders_dir.is_dir():
        env = dict(os.environ, GDK_PIXBUF_MODULEDIR=str(loaders_dir))
        p = run_cmd([str(ld), "--library-path", lib_path, str(query_loaders)], env=env, check=False)
        if p.returncode == 0 and p.stdout.strip():
            # Strip staging prefix so paths inside the guest point to /usr/lib/...
            cleaned = p.stdout.replace(str(stage), "")
            (pixbuf_base / "loaders.cache").write_text(cleaned, encoding="utf-8")
            notes.append("gdk-pixbuf loaders.cache ok")
        else:
            notes.append(f"gdk-pixbuf-query-loaders warn (rc={p.returncode})")

    return notes


def write_text(path: Path, content: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    os.chmod(path, mode)


def install_r20_desktop_overlay(stage: Path, mirror: str, release: str) -> None:
    """Write minimal, modern dark R20 desktop configs, wallpaper, and init scripts."""
    # Core directories
    for rel, mode in (
        ("dev", 0o755),
        ("dev/pts", 0o755),
        ("dev/shm", 0o1777),
        ("proc", 0o755),
        ("sys", 0o755),
        ("run", 0o755),
        ("tmp", 0o1777),
        ("mnt", 0o755),
        ("root", 0o700),
        ("usr/local/bin", 0o755),
    ):
        d = stage / rel
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, mode)

    # System config files
    write_text(stage / "etc" / "resolv.conf", "nameserver 10.0.2.3\n")
    write_text(stage / "etc" / "hosts", "127.0.0.1 localhost r20\n::1 localhost\n")
    write_text(stage / "etc" / "hostname", "r20\n")
    repo_base = f"{mirror.rstrip('/')}/{release}"
    write_text(
        stage / "etc" / "apk" / "repositories",
        f"{repo_base}/main\n{repo_base}/community\n",
    )
    write_text(
        stage / "etc" / "profile",
        "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
        "export HOME=/root\n"
        "export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt\n",
    )

    # Ensure root + seat/video/input/render groups exist cleanly
    passwd = stage / "etc" / "passwd"
    if not passwd.is_file():
        write_text(
            passwd,
            "root:x:0:0:root:/root:/bin/sh\nnobody:x:65534:65534:nobody:/:/sbin/nologin\n",
        )
    group = stage / "etc" / "group"
    existing_groups = group.read_text(encoding="utf-8", errors="replace") if group.is_file() else ""
    extra_groups = []
    for name, gid in (
        ("root", 0),
        ("tty", 5),
        ("wheel", 10),
        ("video", 27),
        ("input", 101),
        ("seat", 102),
        ("render", 103),
    ):
        if not re.search(rf"^{name}:", existing_groups, re.MULTILINE):
            extra_groups.append(f"{name}:x:{gid}:root\n")
    if extra_groups:
        write_text(group, existing_groups + "".join(extra_groups))

    # Wallpaper BMP + PNG (1080p)
    bg_dir = stage / "usr" / "share" / "backgrounds"
    bg_dir.mkdir(parents=True, exist_ok=True)
    bg_bmp = bg_dir / "r20-wallpaper.bmp"
    bg_bmp.write_bytes(make_gradient_wallpaper_bmp(1920, 1080))
    os.chmod(bg_bmp, 0o644)
    bg_path = bg_dir / "r20-wallpaper.png"
    bg_path.write_bytes(make_gradient_wallpaper_png(1920, 1080))
    os.chmod(bg_path, 0o644)

    # labwc config + dark theme
    write_text(stage / "root" / ".config" / "labwc" / "rc.xml", LABWC_RC_XML)
    write_text(stage / "root" / ".config" / "labwc" / "menu.xml", LABWC_MENU_XML)
    write_text(stage / "root" / ".config" / "labwc" / "themerc", LABWC_THEMERC)
    write_text(
        stage / "usr" / "share" / "themes" / "R20-Dark" / "openbox-3" / "themerc",
        LABWC_THEMERC,
    )
    write_text(stage / "root" / ".config" / "labwc" / "autostart", LABWC_AUTOSTART, mode=0o755)

    # Panel, terminal, launcher, fontconfig
    write_text(stage / "root" / ".config" / "yambar" / "config.yml", YAMBAR_CONFIG_YML)
    write_text(stage / "root" / ".config" / "foot" / "foot.ini", FOOT_INI)
    write_text(stage / "root" / ".config" / "fuzzel" / "fuzzel.ini", FUZZEL_INI)
    write_text(stage / "etc" / "fonts" / "local.conf", FONTS_LOCAL_CONF)

    # PID 1 init + panel helper + Firefox Wayland launcher/prefs + automated smoke script
    write_text(stage / "sbin" / "r20-desktop-init", DESKTOP_INIT_SCRIPT, mode=0o755)
    write_text(stage / "usr" / "local" / "bin" / "r20-bar-net", BAR_NET_SCRIPT, mode=0o755)
    write_text(stage / "usr" / "local" / "bin" / "r20-desktop-smoke", DESKTOP_SMOKE_SCRIPT, mode=0o755)
    write_text(
        stage / "usr" / "local" / "bin" / "r20-firefox",
        "#!/bin/sh\n"
        "export HOME=\"${HOME:-/root}\"\n"
        "export XDG_RUNTIME_DIR=\"${XDG_RUNTIME_DIR:-/tmp/xdg-root}\"\n"
        "export TMPDIR=\"${TMPDIR:-/tmp}\"\n"
        "export GDK_BACKEND=wayland\n"
        "export MOZ_ENABLE_WAYLAND=1\n"
        "export MOZ_DISABLE_CONTENT_SANDBOX=1\n"
        "export MOZ_DISABLE_GMP_SANDBOX=1\n"
        "export MOZ_DISABLE_RDD_SANDBOX=1\n"
        "export MOZ_DISABLE_SOCKET_PROCESS_SANDBOX=1\n"
        "export MOZ_DISABLE_UTILITY_SANDBOX=1\n"
        "export MOZ_DBUS_REMOTE=0\n"
        "export NO_AT_BRIDGE=1\n"
        "exec /usr/bin/firefox \"$@\"\n",
        mode=0o755,
    )
    write_text(
        stage / "usr" / "lib" / "firefox" / "defaults" / "pref" / "r20-prefs.js",
        'pref("gfx.webrender.software", true);\n'
        'pref("gfx.webrender.software.opengl", false);\n'
        'pref("gfx.webrender.max-partial-present-rects", 1);\n'
        'pref("layers.acceleration.disabled", true);\n'
        'pref("layout.frame_rate", 60);\n'
        'pref("widget.dmabuf.force-enabled", false);\n'
        'pref("media.hardware-video-decoding.enabled", false);\n'
        'pref("media.cubeb.sandbox", false);\n'
        'pref("media.cubeb.backend", "null");\n'
        'pref("security.sandbox.content.level", 0);\n'
        'pref("security.sandbox.socket.process.level", 0);\n'
        'pref("security.sandbox.gpu.level", 0);\n'
        'pref("security.sandbox.rdd.level", 0);\n'
        'pref("security.sandbox.warn_unprivileged_namespaces", false);\n'
        'pref("toolkit.telemetry.enabled", false);\n'
        'pref("datareporting.healthreport.uploadEnabled", false);\n'
        'pref("datareporting.policy.firstRunURL", "");\n'
        'pref("datareporting.policy.dataSubmissionPolicyBypassNotification", true);\n'
        'pref("app.normandy.enabled", false);\n'
        'pref("app.update.enabled", false);\n'
        'pref("app.update.auto", false);\n'
        'pref("browser.shell.checkDefaultBrowser", false);\n'
        'pref("browser.tabs.warnOnClose", false);\n'
        'pref("browser.startup.homepage_override.mstone", "ignore");\n'
        'pref("browser.aboutwelcome.enabled", false);\n'
        'pref("browser.startup.firstrunSkipsHomepage", true);\n'
        'pref("browser.newtabpage.activity-stream.feeds.telemetry", false);\n'
        'pref("browser.safebrowsing.malware.enabled", false);\n'
        'pref("browser.safebrowsing.phishing.enabled", false);\n'
        'pref("browser.safebrowsing.downloads.enabled", false);\n'
        'pref("browser.safebrowsing.blockedURIs.enabled", false);\n'
        'pref("browser.region.network.url", "");\n'
        'pref("services.settings.server", "");\n'
        'pref("extensions.pocket.enabled", false);\n'
        'pref("extensions.getAddons.cache.enabled", false);\n'
        'pref("extensions.blocklist.enabled", false);\n'
        'pref("network.http.http3.enable", false);\n'
        'pref("network.trr.mode", 5);\n'
        'pref("network.captive-portal-service.enabled", false);\n'
        'pref("network.connectivity-service.enabled", false);\n'
        'pref("network.prefetch-next", false);\n'
        'pref("browser.cache.disk.enable", false);\n'
        'pref("browser.cache.memory.enable", true);\n'
        'pref("browser.cache.memory.capacity", 131072);\n'
        'pref("browser.sessionstore.interval", 60000);\n'
        'pref("apz.overscroll.enabled", false);\n'
        'pref("general.smoothScroll.msdPhysics.enabled", false);\n'
        'pref("general.smoothScroll.durationToIntervalRatio", 150);\n'
        'pref("dom.ipc.processCount", 2);\n'
        'pref("widget.wayland.opaque-region.enabled", true);\n',
    )
    # Static 32-hex machine-id silences harmless DBus/a11y warnings in GTK/Firefox.
    write_text(stage / "etc" / "machine-id", "5232306f736465736b746f7030303031\n", mode=0o444)
    write_text(stage / "var" / "lib" / "dbus" / "machine-id", "5232306f736465736b746f7030303031\n", mode=0o444)
    ff_desktop = stage / "usr" / "share" / "applications" / "firefox.desktop"
    if ff_desktop.is_file():
        txt = ff_desktop.read_text(encoding="utf-8", errors="replace")
        txt = re.sub(r"^Exec=/usr/bin/firefox\b", "Exec=/usr/local/bin/r20-firefox", txt, flags=re.MULTILINE)
        txt = re.sub(r"^Exec=firefox\b", "Exec=/usr/local/bin/r20-firefox", txt, flags=re.MULTILINE)
        write_text(ff_desktop, txt)

    for link in (stage / "sbin" / "init", stage / "init"):
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink("/sbin/r20-desktop-init", link)


def build_desktop_rootfs(args: argparse.Namespace) -> Path:
    fakeroot = find_tool(("fakeroot",))
    mkfs_ext4 = find_tool(("mkfs.ext4", "mke2fs"))
    e2fsck = find_tool(("e2fsck", "fsck.ext4"))

    apk_static = ensure_apk_static(args.mirror, args.release, args.cache_dir)
    pkg_cache = args.cache_dir / "apk" / "x86_64"
    pkg_cache.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    repo_base = f"{args.mirror.rstrip('/')}/{args.release}"
    packages = list(DESKTOP_PACKAGES)
    if args.extra_pkg:
        packages.extend(args.extra_pkg)

    with tempfile.TemporaryDirectory(prefix="r20-desktop-stage-") as td_str:
        td = Path(td_str)
        stage = td / "rootfs"
        stage.mkdir(parents=True, exist_ok=True)
        fk_state = td / "fakeroot.state"

        print(
            f"[mk_desktop_rootfs] installing {len(packages)} root packages from "
            f"{repo_base} (cache={pkg_cache}) ..."
        )
        # Prefer rootless user namespace (`unshare -r`) for static apk.static so
        # archive extraction never hits EPERM on chown; fall back to direct exec.
        apk_prefix: list[str] = []
        unshare_bin = shutil.which("unshare")
        if unshare_bin:
            probe = run_cmd([unshare_bin, "-r", "true"], check=False)
            if probe.returncode == 0:
                apk_prefix = [unshare_bin, "-r"]

        apk_cmd = [
            *apk_prefix,
            str(apk_static),
            "--arch",
            "x86_64",
            "-U",
            "--allow-untrusted",
            "--no-scripts",
            "--root",
            str(stage),
            "--cache-dir",
            str(pkg_cache),
            "-X",
            f"{repo_base}/main",
            "-X",
            f"{repo_base}/community",
            "--initdb",
            "add",
            *packages,
        ]
        res = run_cmd(apk_cmd)
        # Print last 2 summary lines from apk
        for line in res.stdout.strip().splitlines()[-2:]:
            print(f"  [apk] {line}")

        # Post---no-scripts synthesis
        n_bb = synthesize_busybox_symlinks(stage)
        n_ca = synthesize_ca_bundle(stage)
        gtk_notes = synthesize_gtk_caches(stage)
        install_r20_desktop_overlay(stage, args.mirror, args.release)

        # Normalize ownership under fakeroot so mkfs.ext4 writes clean root:root inodes
        run_cmd(
            [
                fakeroot,
                "-s",
                str(fk_state),
                "--",
                "sh",
                "-c",
                f'chown -R 0:0 "{stage}" && chmod 1777 "{stage}/tmp" "{stage}/dev/shm"',
            ]
        )

        # Verify staging size fits comfortably inside requested ext4 image
        du = run_cmd(["du", "-sm", str(stage)])
        used_mb = int(du.stdout.split()[0])
        if used_mb + 64 > args.size_mb:
            raise RuntimeError(
                f"staged rootfs ({used_mb} MiB) exceeds safe budget for {args.size_mb} MiB image"
            )

        tmp_img = args.out.with_suffix(".img.tmp")
        with open(tmp_img, "wb") as f:
            f.truncate(args.size_mb * 1024 * 1024)

        print(
            f"[mk_desktop_rootfs] creating {args.size_mb} MiB ext4 image "
            f"(payload={used_mb} MiB, busybox_links={n_bb}, ca_certs={n_ca}, "
            f"{', '.join(gtk_notes) or 'no-gtk-cache'}) ..."
        )
        run_cmd(
            [
                fakeroot,
                "-i",
                str(fk_state),
                "--",
                mkfs_ext4,
                "-q",
                "-F",
                "-b",
                "4096",
                "-I",
                "256",
                "-O",
                "extent,64bit,flex_bg,huge_file,dir_nlink,extra_isize,dir_index,"
                "metadata_csum,^has_journal,^quota,^metadata_csum_seed,"
                "^orphan_file,^inline_data,^ea_inode",
                "-E",
                "lazy_itable_init=0",
                "-L",
                "R20_DESKTOP",
                "-d",
                str(stage),
                str(tmp_img),
            ]
        )

        # Verify filesystem integrity cleanly with e2fsck -fn
        fsck = run_cmd([e2fsck, "-fn", str(tmp_img)])
        fsck_summary = fsck.stdout.strip().splitlines()[-1] if fsck.stdout.strip() else "ok"
        os.replace(tmp_img, args.out)

    print(
        f"[mk_desktop_rootfs] DONE -> {args.out} "
        f"({args.out.stat().st_size:,} bytes, e2fsck -fn: {fsck_summary})"
    )
    return args.out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build rootless Alpine v3.21 x86_64 Wayland+XWayland desktop ext4 image for R20."
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help=f"Output ext4 path (default: {DEFAULT_OUTPUT}).")
    ap.add_argument("--size-mb", type=int, default=DEFAULT_SIZE_MB, help=f"Ext4 size in MiB (default: {DEFAULT_SIZE_MB}).")
    ap.add_argument("--mirror", default=DEFAULT_MIRROR, help=f"Alpine mirror base URL (default: {DEFAULT_MIRROR}).")
    ap.add_argument("--release", default=DEFAULT_RELEASE, help=f"Alpine release (default: {DEFAULT_RELEASE}).")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help=f"APK cache directory (default: {DEFAULT_CACHE_DIR}).")
    ap.add_argument("--extra-pkg", action="append", default=[], help="Extra Alpine package(s) to include.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    build_desktop_rootfs(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
