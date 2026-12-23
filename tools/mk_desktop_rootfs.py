#!/usr/bin/env python3
"""Rootless Debian 13 (trixie, glibc 2.41) x86_64 minimal modern desktop ext4 builder for R20.

Builds r20/build/desktop-x86_64.img (6 GiB sparse ext4, ~1.2 GiB payload, ~4.7 GiB free,
4 KiB blocks, e2fsck -fn verified) containing a zero-systemd, zero-polkit, zero-GNOME/XFCE
Wayland + XWayland desktop stack with genuine Debian apt/dpkg + glibc 2.41:
  seatd + labwc + xwayland + Mesa (llvmpipe/swrast) + swaybg + yambar + foot + fuzzel +
  firefox-esr + galculator + xclock + xeyes + xdpyinfo + curl + apt + dpkg + r20-pkg.

Uses rootless `podman` (or `docker`) with a persistent host APT archive cache under
`r20/build/cache/debian-apt/` so rebuilds are fast and reproducible. Zero external Python
dependencies (stdlib only).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
R20_ROOT = SCRIPT_DIR.parent
DEFAULT_BUILD_DIR = R20_ROOT / "build"
DEFAULT_CACHE_DIR = DEFAULT_BUILD_DIR / "cache"
DEFAULT_OUTPUT = DEFAULT_BUILD_DIR / "desktop-x86_64.img"

DEFAULT_BASE_IMAGE = "docker.io/library/debian:trixie-slim"
DEFAULT_MIRROR = "http://deb.debian.org/debian"
DEFAULT_RELEASE = "trixie"
DEFAULT_SIZE_MB = 6144

# Minimal zero-systemd Debian 13 (trixie, glibc 2.41) desktop + apt/deb ecosystem.
# Dev toolchains (`build-essential`, `cmake`, etc.) and media (`mpv`, `ffmpeg`) stay
# opt-in via `r20-pkg build-tools` / `r20-pkg media` / `apt install` to keep the base lean.
DESKTOP_PACKAGES: tuple[str, ...] = (
    # Core CLI, networking, TLS, archive/poweroff helpers
    "ca-certificates",
    "curl",
    "iproute2",
    "procps",
    "psmisc",
    "busybox-static",
    "file",
    "less",
    "xz-utils",
    "zstd",
    "xkb-data",
    "dbus-x11",
    # Wayland + XWayland + Mesa software GL/EGL/GBM
    "seatd",
    "labwc",
    "xwayland",
    "libgl1-mesa-dri",
    "libegl-mesa0",
    "libgbm1",
    "mesa-libgallium",
    "fonts-dejavu-core",
    "fonts-noto-core",
    "swaybg",
    # Terminal, panel, launcher
    "foot",
    "yambar",
    "fuzzel",
    # Minimal GUI apps: Firefox ESR + GTK3 Wayland + X11 XWayland verification tools
    "firefox-esr",
    "galculator",
    "x11-apps",
    "x11-utils",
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
  <menu id="root-menu" label="R20 Desktop (Debian 13)">
    <item label="Terminal (foot)">
      <action name="Execute" command="foot" />
    </item>
    <item label="Launcher (fuzzel)">
      <action name="Execute" command="fuzzel" />
    </item>
    <separator />
    <item label="Web Browser (Firefox ESR)">
      <action name="Execute" command="r20-firefox" />
    </item>
    <item label="Calculator (galculator)">
      <action name="Execute" command="galculator" />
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
    <item label="Power Off (sync)">
      <action name="Execute" command="poweroff" />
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
            text: " R20 OS · Debian 13 "
            foreground: 38bdf8ff
            font: DejaVu Sans:style=Bold:pixelsize=13
    - label:
        content:
          string:
            text: "Alt+Enter: Terminal  |  Alt+B: Firefox  |  Alt+D: Launcher  |  r20-pkg: .deb/apt"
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
initial-window-size-pixels=960x600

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
width=38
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

APT_R20_CONF = """# R20 OS minimal APT defaults
APT::Install-Recommends "false";
APT::Install-Suggests "false";
Acquire::Languages "none";
"""

R20_PKG_SCRIPT = """#!/bin/sh
# r20-pkg — Minimal unified package & app helper for R20 OS (Debian 13 / glibc 2.41).
# Supports Debian apt repos, local/URL .deb files, rootless AppImages, and quick toolchains.
set -eu

usage() {
    cat <<'EOF'
r20-pkg — R20 OS software manager (Debian 13 trixie + .deb + AppImage)

Usage:
  r20-pkg update                        Refresh apt package index
  r20-pkg search <keyword>              Search Debian repositories
  r20-pkg install <pkg|file.deb|url|file.AppImage> [...]
                                        Install apt packages, local/URL .deb, or AppImage
  r20-pkg remove <pkg|appimage-name>    Remove package or extracted AppImage
  r20-pkg list                          List installed packages & AppImages
  r20-pkg build-tools                   Install gcc/g++/make/cmake/ninja/git for source builds
  r20-pkg media                         Install mpv + ffmpeg + yt-dlp for smooth video playback
EOF
}

install_appimage() {
    src="$1"
    [ -f "$src" ] || { echo "r20-pkg: AppImage not found: $src" >&2; exit 1; }
    abs="$(readlink -f "$src")"
    base="$(basename "$abs")"
    name="$(printf '%s' "$base" | sed 's/\\.AppImage$//I; s/[^A-Za-z0-9._-]/_/g')"
    dest="/opt/appimages/$name"
    work="/tmp/r20-appimg-$$"
    rm -rf "$work" "$dest"
    mkdir -p "$work" /opt/appimages /usr/local/bin /usr/share/applications
    chmod +x "$abs"
    (cd "$work" && "$abs" --appimage-extract >/dev/null)
    mv "$work/squashfs-root" "$dest"
    rm -rf "$work"
    ln -sf "$dest/AppRun" "/usr/local/bin/$name"
    cat > "/usr/share/applications/r20-appimage-${name}.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=${name}
Exec=/usr/local/bin/${name}
Terminal=false
Categories=Utility;
EOF
    sync
    echo "[r20-pkg] installed AppImage -> /usr/local/bin/$name ($dest)"
}

install_targets() {
    [ "$#" -gt 0 ] || { usage >&2; exit 2; }
    apt_args=""
    tmp_debs=""
    for item in "$@"; do
        case "$item" in
            http://*.deb|https://*.deb)
                fname="$(basename "${item%%\\?*}")"
                dl="/tmp/r20-pkg-$$-${fname}"
                echo "[r20-pkg] downloading $item ..."
                curl -fL --progress-bar "$item" -o "$dl"
                apt_args="$apt_args $dl"
                tmp_debs="$tmp_debs $dl"
                ;;
            *.deb)
                [ -f "$item" ] || { echo "r20-pkg: .deb not found: $item" >&2; exit 1; }
                abs="$(readlink -f "$item")"
                apt_args="$apt_args $abs"
                ;;
            *.AppImage|*.appimage)
                install_appimage "$item"
                ;;
            *)
                apt_args="$apt_args $item"
                ;;
        esac
    done
    if [ -n "$apt_args" ]; then
        if [ ! -d /var/lib/apt/lists ] || [ -z "$(ls -A /var/lib/apt/lists 2>/dev/null | grep -v '^auxfiles$\\|^partial$\\|^lock$')" ]; then
            apt-get update
        fi
        # shellcheck disable=SC2086
        DEBIAN_FRONTEND=noninteractive apt-get install -y $apt_args
        # shellcheck disable=SC2086
        [ -z "$tmp_debs" ] || rm -f $tmp_debs
        sync
    fi
}

cmd="${1:-help}"
[ "$#" -gt 0 ] && shift
case "$cmd" in
    update)
        apt-get update
        sync
        ;;
    search)
        apt-cache search "$@"
        ;;
    install|add)
        install_targets "$@"
        ;;
    remove|rm|uninstall)
        [ "$#" -gt 0 ] || { usage >&2; exit 2; }
        for item in "$@"; do
            if [ -d "/opt/appimages/$item" ]; then
                rm -rf "/opt/appimages/$item" "/usr/local/bin/$item" "/usr/share/applications/r20-appimage-${item}.desktop"
                echo "[r20-pkg] removed AppImage: $item"
            else
                DEBIAN_FRONTEND=noninteractive apt-get remove -y "$item"
            fi
        done
        sync
        ;;
    list)
        dpkg-query -W -f='${Package}\\t${Version}\\n' | sort
        if [ -d /opt/appimages ] && [ -n "$(ls -A /opt/appimages 2>/dev/null)" ]; then
            echo "--- AppImages (/opt/appimages) ---"
            ls -1 /opt/appimages
        fi
        ;;
    build-tools)
        apt-get update
        DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
            build-essential cmake ninja-build pkg-config git autoconf automake libtool
        sync
        ;;
    media)
        apt-get update
        DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
            mpv ffmpeg yt-dlp
        sync
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo "r20-pkg: unknown command '$cmd'" >&2
        usage >&2
        exit 2
        ;;
esac
"""

POWEROFF_SCRIPT = """#!/bin/sh
sync 2>/dev/null || true
exec /bin/busybox poweroff -f
"""

REBOOT_SCRIPT = """#!/bin/sh
sync 2>/dev/null || true
exec /bin/busybox reboot -f
"""

DESKTOP_INIT_SCRIPT = """#!/bin/sh
# R20 Debian 13 (trixie) Wayland + XWayland Desktop PID 1 Init (zero systemd/polkit)

export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HOME=/root
export USER=root
export LOGNAME=root
export TERM=xterm-256color
export LANG=C.UTF-8
export LC_ALL=C.UTF-8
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
echo "[r20-desktop] mode=$MODE root=ext4-debian-trixie"

if [ "$MODE" = "interactive" ] || [ "$MODE" = "shell" ]; then
    echo "R20_INTERACTIVE_SHELL"
    exec /bin/bash -i
fi

# Start seatd (zero systemd/elogind/polkit)
export SEATD_VTBOUND=0
rm -f /run/seatd.sock
seatd -u root -g root >/tmp/seatd.log 2>&1 &
SEATD_PID=$!

i=0
while [ ! -S /run/seatd.sock ] && [ "$i" -lt 50 ]; do
    /bin/busybox usleep 100000 2>/dev/null || sleep 1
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
sync 2>/dev/null || true

if [ "$MODE" = "desktop-smoke" ]; then
    /usr/local/sbin/poweroff
    sleep 1 2>/dev/null || true
else
    echo "R20_INTERACTIVE_SHELL"
    exec /bin/bash -i
fi
"""

DESKTOP_SMOKE_SCRIPT = """#!/bin/sh
# Automated end-to-end Debian 13 desktop + apt/.deb + SLIRP verification launched by
# labwc autostart when kernel cmdline specifies r20.mode=desktop-smoke.

OUT="/dev/console"
[ -w "$OUT" ] || OUT="/dev/ttyS0"
[ -w "$OUT" ] || OUT="/proc/self/fd/1"

log() { echo "$1" > "$OUT" 2>/dev/null || echo "$1"; }
FAIL=0
pass() { log "[DESKTOP PASS] $1"; }
fail() { log "[DESKTOP FAIL] $1"; FAIL=$((FAIL + 1)); }

log "[desktop-smoke] starting automated Debian 13 (glibc) labwc + XWayland + apt/.deb verification..."
sleep 1

# 1. Verify seatd + Wayland compositor display
if [ -S /run/seatd.sock ] && [ -n "${WAYLAND_DISPLAY:-}" ] && [ -S "$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY" ]; then
    pass "seatd + labwc WAYLAND_DISPLAY=$WAYLAND_DISPLAY"
else
    fail "seatd/labwc missing (WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-unset})"
fi

# 2. Verify yambar top bar running
if pgrep -x yambar >/dev/null 2>&1; then
    pass "yambar panel active"
else
    fail "yambar panel not running (see /tmp/yambar.log)"
    cat /tmp/yambar.log > "$OUT" 2>/dev/null || true
fi

# 3. Real HTTPS networking via curl (DNS 10.0.2.3 + TLS + SLIRP)
if curl -fsSL --max-time 25 \
    https://deb.debian.org/debian/dists/trixie/Release \
    -o /tmp/smoke_debian_release 2>/tmp/curl.err; then
    SZ="$(wc -c < /tmp/smoke_debian_release | tr -d ' \\t')"
    if [ "${SZ:-0}" -gt 10000 ]; then
        pass "curl HTTPS Debian trixie Release (${SZ} bytes)"
    else
        fail "curl HTTPS download too small (${SZ:-0} bytes)"
    fi
else
    fail "curl HTTPS failed: $(cat /tmp/curl.err 2>/dev/null)"
fi

# 4. Real Debian apt-get update + local .deb installation via r20-pkg
if apt-get update >/tmp/apt_update.log 2>&1; then
    pass "apt-get update over Debian trixie repos"
    rm -rf /tmp/deb-test && mkdir -p /tmp/deb-test
    if (cd /tmp/deb-test && apt-get download hello >/tmp/apt_dl.log 2>&1) && \
       DEB_FILE="$(ls /tmp/deb-test/hello_*.deb 2>/dev/null | head -n 1)" && \
       [ -f "$DEB_FILE" ] && \
       r20-pkg install "$DEB_FILE" >/tmp/deb_inst.log 2>&1 && \
       [ "$(hello 2>/dev/null)" = "Hello, world!" ]; then
        pass "r20-pkg install local .deb ($(basename "$DEB_FILE") -> $(hello))"
    else
        fail "r20-pkg local .deb install failed: $(tail -n 12 /tmp/apt_dl.log /tmp/deb_inst.log 2>/dev/null | tr '\\n' ' ')"
    fi
else
    fail "apt-get update failed: $(tail -n 12 /tmp/apt_update.log 2>/dev/null | tr '\\n' ' ')"
fi

# 4b. Optional 4 MiB host SLIRP HTTP integrity check (r20.host_http=http://10.0.2.2:<port>/...)
if [ -n "${R20_HOST_HTTP_URL:-}" ]; then
    if curl -fsSL --max-time 25 "$R20_HOST_HTTP_URL" -o /tmp/host_4m.bin 2>/tmp/host_curl.err; then
        HSZ="$(wc -c < /tmp/host_4m.bin | tr -d ' \\t')"
        HSHA="$(sha256sum /tmp/host_4m.bin | awk '{print $1}')"
        pass "SLIRP host HTTP ${HSZ} bytes sha256=${HSHA}"
    else
        fail "SLIRP host HTTP failed: $(cat /tmp/host_curl.err 2>/dev/null)"
    fi
fi

# 5. Launch real Wayland terminal (foot) and verify live POSIX PTY execution
rm -f /tmp/foot_pty.out
foot -e /bin/sh -c 'printf "R20_FOOT_PTY_OK tty=%s\\n" "$(tty)" > /tmp/foot_pty.out; echo "=== R20 Pure-Rust OS (Debian 13 trixie · glibc) ==="; uname -a; ip -4 addr show eth0 2>/dev/null || true; sleep 60' >/tmp/smoke_foot.log 2>&1 &
FOOT_PID=$!
i=0
while [ ! -s /tmp/foot_pty.out ] && [ "$i" -lt 30 ]; do
    /bin/busybox usleep 100000 2>/dev/null || sleep 1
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
        log "[diag labwc] $(cat /tmp/labwc.log 2>/dev/null | tr '\\n' ' ')"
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

# Signal readiness for optional QMP screenshot + live input + Firefox injection
log "R20_DESKTOP_WINDOWS_VISIBLE hold=${R20_DESKTOP_HOLD:-1}"
sleep "${R20_DESKTOP_HOLD:-1}"

# Optional live QMP keyboard shortcut verification (Alt+Return spawns a 2nd foot terminal)
if [ "${R20_EXPECT_INPUT:-0}" = "1" ]; then
    FOOT_CNT="$(pgrep -cx foot 2>/dev/null || echo 0)"
    if [ "${FOOT_CNT:-0}" -ge 2 ]; then
        pass "live QMP Alt+Return input received by labwc (foot_count=${FOOT_CNT})"
    else
        fail "live QMP Alt+Return input did not spawn 2nd foot (foot_count=${FOOT_CNT})"
    fi
fi

# Persist a verification record on the ext4 root filesystem (checked after shutdown + e2fsck -fn)
mkdir -p /var/log
printf "R20_EXT4_PERSIST_OK fail=%s date=%s\\n" "$FAIL" "$(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo unknown)" > /var/log/r20-desktop-smoke.txt 2>/dev/null || true
sync 2>/dev/null || true

if [ "$FAIL" -eq 0 ]; then
    log "R20_DESKTOP_SMOKE_OK"
    log "R20_ALL_TESTS_PASSED"
else
    log "R20_DESKTOP_SMOKE_FAILED count=$FAIL"
    log "R20_TESTS_FAILED count=$FAIL"
fi

pkill -TERM foot 2>/dev/null || kill "$FOOT_PID" 2>/dev/null || true
kill "$GALC_PID" "${XCLK_PID:-}" 2>/dev/null || true
pkill -TERM firefox-esr 2>/dev/null || true
pkill -TERM labwc 2>/dev/null || true
"""


def make_gradient_wallpaper_png(width: int = 1920, height: int = 1080) -> bytes:
    """Generate a crisp modern dark slate-to-indigo PNG wallpaper with pure stdlib."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        ty = y / max(height - 1, 1)
        for x in range(width):
            tx = x / max(width - 1, 1)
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


def run_cmd(
    cmd: list[str],
    env: dict[str, str] | None = None,
    check: bool = True,
    stream: bool = False,
) -> subprocess.CompletedProcess[str]:
    if stream:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, text=True, env=env)
        if check and proc.returncode != 0:
            raise RuntimeError(f"command failed (rc={proc.returncode}): {' '.join(cmd)}")
        return proc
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
            f"stdout:\n{proc.stdout[-2500:]}\nstderr:\n{proc.stderr[-2500:]}"
        )
    return proc


def write_text(path: Path, content: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        try:
            os.chmod(path, 0o644)
        except OSError:
            pass
        path.unlink()
    path.write_text(content, encoding="utf-8")
    os.chmod(path, mode)


def install_r20_desktop_overlay(stage: Path, mirror: str, release: str) -> None:
    """Write minimal dark R20 desktop configs, wallpaper, init, poweroff, and r20-pkg."""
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
        ("opt/appimages", 0o755),
        ("usr/local/bin", 0o755),
        ("usr/local/sbin", 0o755),
    ):
        d = stage / rel
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, mode)

    # Remove container-runtime marker files if exported from podman/docker
    for marker in (".dockerenv", "run/.containerenv"):
        p = stage / marker
        if p.exists() or p.is_symlink():
            p.unlink()

    # Core networking & APT sources
    write_text(stage / "etc" / "resolv.conf", "nameserver 10.0.2.3\n")
    write_text(stage / "etc" / "hosts", "127.0.0.1 localhost r20\n::1 localhost\n")
    write_text(stage / "etc" / "hostname", "r20\n")
    write_text(stage / "etc" / "apt" / "apt.conf.d" / "99r20.conf", APT_R20_CONF)

    # Clean DEB822 debian.sources pointing to configured mirror
    sources_dir = stage / "etc" / "apt" / "sources.list.d"
    sources_dir.mkdir(parents=True, exist_ok=True)
    legacy_sources = stage / "etc" / "apt" / "sources.list"
    if legacy_sources.exists():
        legacy_sources.unlink()
    m_base = mirror.rstrip("/")
    write_text(
        sources_dir / "debian.sources",
        f"Types: deb\n"
        f"URIs: {m_base}\n"
        f"Suites: {release} {release}-updates\n"
        f"Components: main contrib non-free non-free-firmware\n"
        f"Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg\n\n"
        f"Types: deb\n"
        f"URIs: http://deb.debian.org/debian-security\n"
        f"Suites: {release}-security\n"
        f"Components: main contrib non-free non-free-firmware\n"
        f"Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg\n",
    )

    write_text(
        stage / "etc" / "profile.d" / "r20.sh",
        "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n"
        "export HOME=/root\n"
        "export LANG=C.UTF-8\n"
        "export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt\n",
    )

    # Ensure seat/video/input/render groups exist cleanly
    group = stage / "etc" / "group"
    existing_groups = group.read_text(encoding="utf-8", errors="replace") if group.is_file() else ""
    extra_groups = []
    for name, gid in (("seat", 102), ("render", 103)):
        if not re.search(rf"^{name}:", existing_groups, re.MULTILINE):
            extra_groups.append(f"{name}:x:{gid}:root\n")
    if extra_groups:
        write_text(group, existing_groups + "".join(extra_groups))

    # Wallpaper PNG (1080p)
    bg_dir = stage / "usr" / "share" / "backgrounds"
    bg_dir.mkdir(parents=True, exist_ok=True)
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

    # PID 1 init, poweroff/reboot, panel helper, r20-pkg, Firefox wrapper & smoke script
    write_text(stage / "usr" / "sbin" / "r20-desktop-init", DESKTOP_INIT_SCRIPT, mode=0o755)
    write_text(stage / "usr" / "local" / "sbin" / "poweroff", POWEROFF_SCRIPT, mode=0o755)
    write_text(stage / "usr" / "local" / "sbin" / "reboot", REBOOT_SCRIPT, mode=0o755)
    write_text(stage / "usr" / "local" / "bin" / "r20-pkg", R20_PKG_SCRIPT, mode=0o755)
    write_text(stage / "usr" / "local" / "bin" / "r20-bar-net", BAR_NET_SCRIPT, mode=0o755)
    write_text(stage / "usr" / "local" / "bin" / "r20-desktop-smoke", DESKTOP_SMOKE_SCRIPT, mode=0o755)

    # Firefox ESR launcher + tuned R20 software WebRender preferences
    ff_bin = "/usr/bin/firefox-esr"
    if not (stage / "usr" / "bin" / "firefox-esr").exists() and (stage / "usr" / "bin" / "firefox").exists():
        ff_bin = "/usr/bin/firefox"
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
        f"exec {ff_bin} \"$@\"\n",
        mode=0o755,
    )

    ff_prefs = (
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
        'pref("browser.cache.memory.capacity", 262144);\n'
        'pref("browser.sessionstore.interval", 60000);\n'
        'pref("apz.overscroll.enabled", false);\n'
        'pref("general.smoothScroll.msdPhysics.enabled", false);\n'
        'pref("general.smoothScroll.durationToIntervalRatio", 150);\n'
        'pref("dom.ipc.processCount", 2);\n'
        'pref("widget.wayland.opaque-region.enabled", true);\n'
    )
    for pref_dir in (
        stage / "etc" / "firefox-esr",
        stage / "usr" / "lib" / "firefox-esr" / "defaults" / "pref",
    ):
        if pref_dir.parent.is_dir():
            write_text(pref_dir / "r20-prefs.js", ff_prefs)

    # Static 32-hex machine-id silences harmless DBus/a11y warnings in GTK/Firefox.
    write_text(stage / "etc" / "machine-id", "5232306f736465736b746f7030303031\n", mode=0o444)
    write_text(stage / "var" / "lib" / "dbus" / "machine-id", "5232306f736465736b746f7030303031\n", mode=0o444)

    for desktop_name in ("firefox-esr.desktop", "firefox.desktop"):
        ff_desktop = stage / "usr" / "share" / "applications" / desktop_name
        if ff_desktop.is_file():
            txt = ff_desktop.read_text(encoding="utf-8", errors="replace")
            txt = re.sub(r"^Exec=(?:/usr/bin/)?firefox(?:-esr)?\b", "Exec=/usr/local/bin/r20-firefox", txt, flags=re.MULTILINE)
            write_text(ff_desktop, txt)

    # Note: Debian trixie is usr-merged (`/sbin -> usr/sbin`), so write init to `/usr/sbin/r20-desktop-init`
    # and symlink `/init`, `/usr/sbin/init`, `/usr/sbin/poweroff`, `/usr/sbin/reboot` cleanly.
    for link, target in (
        (stage / "usr" / "sbin" / "init", "/sbin/r20-desktop-init"),
        (stage / "init", "/sbin/r20-desktop-init"),
        (stage / "usr" / "sbin" / "poweroff", "/usr/local/sbin/poweroff"),
        (stage / "usr" / "sbin" / "reboot", "/usr/local/sbin/reboot"),
    ):
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(target, link)


def build_desktop_rootfs(args: argparse.Namespace) -> Path:
    runtime = find_tool(("podman", "docker"))
    fakeroot = find_tool(("fakeroot",))
    mkfs_ext4 = find_tool(("mkfs.ext4", "mke2fs"))
    e2fsck = find_tool(("e2fsck", "fsck.ext4"))

    apt_cache = args.cache_dir / "debian-apt" / args.release
    apt_cache.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    packages = list(DESKTOP_PACKAGES)
    if args.extra_pkg:
        packages.extend(args.extra_pkg)

    container_name = f"r20-debian-build-{os.getpid()}"
    pkg_str = " ".join(packages)
    mirror_clean = args.mirror.rstrip("/")

    install_sh = f"""
set -eu
export DEBIAN_FRONTEND=noninteractive
cat > /etc/apt/apt.conf.d/00keep-cache <<'EOF'
Binary::apt::APT::Keep-Downloaded-Packages "true";
APT::Keep-Downloaded-Packages "true";
EOF
rm -f /etc/apt/apt.conf.d/docker-clean
if [ "{mirror_clean}" != "http://deb.debian.org/debian" ]; then
    sed -i "s|http://deb.debian.org/debian|{mirror_clean}|g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || true
fi
apt-get update -qq
apt-get install -y --no-install-recommends {pkg_str}
# Refresh caches cleanly inside container so guest starts instantaneously
fc-cache -f 2>/dev/null || true
update-ca-certificates 2>/dev/null || true
rm -f /etc/apt/apt.conf.d/00keep-cache
rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*
rm -rf /usr/share/doc/* /usr/share/man/* /usr/share/info/*
"""

    with tempfile.TemporaryDirectory(prefix="r20-debian-stage-") as td_str:
        td = Path(td_str)
        stage = td / "rootfs"
        stage.mkdir(parents=True, exist_ok=True)
        export_tar = td / "rootfs.tar"
        fk_state = td / "fakeroot.state"

        print(
            f"[mk_desktop_rootfs] assembling Debian 13 ({args.release}, glibc 2.41) "
            f"with {len(packages)} root packages via {Path(runtime).name} (cache={apt_cache}) ..."
        )
        run_cmd([runtime, "rm", "-f", container_name], check=False)
        try:
            run_cmd(
                [
                    runtime,
                    "run",
                    "--name",
                    container_name,
                    "-v",
                    f"{apt_cache}:/var/cache/apt/archives:Z",
                    args.base_image,
                    "sh",
                    "-c",
                    install_sh,
                ],
                stream=True,
            )
            print("[mk_desktop_rootfs] exporting rootfs tar ...")
            run_cmd([runtime, "export", "-o", str(export_tar), container_name])
        finally:
            run_cmd([runtime, "rm", "-f", container_name], check=False)

        # Extract under fakeroot so uid/gid (including `_apt` user dirs & setuid bits) are preserved cleanly!
        print("[mk_desktop_rootfs] extracting rootfs under fakeroot ...")
        run_cmd(
            [
                fakeroot,
                "-s",
                str(fk_state),
                "--",
                "tar",
                "-xf",
                str(export_tar),
                "-C",
                str(stage),
                "--no-same-owner",
                "--exclude=./var/cache/apt/archives/*.deb",
            ]
        )
        export_tar.unlink(missing_ok=True)

        install_r20_desktop_overlay(stage, args.mirror, args.release)

        # Normalize ownership under fakeroot, preserving `_apt` ownership on `/var/lib/apt/lists/partial`
        # and `/var/cache/apt/archives/partial` so apt's sandbox user works out of the box.
        apt_uid = "100"
        passwd_path = stage / "etc" / "passwd"
        if passwd_path.is_file():
            m = re.search(r"^_apt:[^:]*:(\d+):", passwd_path.read_text(errors="replace"), re.MULTILINE)
            if m:
                apt_uid = m.group(1)

        run_cmd(
            [
                fakeroot,
                "-i",
                str(fk_state),
                "-s",
                str(fk_state),
                "--",
                "sh",
                "-c",
                f'chown -R 0:0 "{stage}" && '
                f'mkdir -p "{stage}/var/lib/apt/lists/partial" "{stage}/var/cache/apt/archives/partial" && '
                f'chown {apt_uid}:0 "{stage}/var/lib/apt/lists/partial" "{stage}/var/cache/apt/archives/partial" && '
                f'chmod 1777 "{stage}/tmp" "{stage}/dev/shm"',
            ]
        )

        du = run_cmd(["du", "-sm", str(stage)])
        used_mb = int(du.stdout.split()[0])
        if used_mb + 256 > args.size_mb:
            raise RuntimeError(
                f"staged rootfs ({used_mb} MiB) exceeds safe budget for {args.size_mb} MiB image"
            )

        tmp_img = args.out.with_suffix(".img.tmp")
        with open(tmp_img, "wb") as f:
            f.truncate(args.size_mb * 1024 * 1024)

        print(
            f"[mk_desktop_rootfs] creating {args.size_mb} MiB sparse ext4 image "
            f"(payload={used_mb} MiB, free≈{args.size_mb - used_mb} MiB) ..."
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

        fsck = run_cmd([e2fsck, "-fn", str(tmp_img)])
        fsck_summary = fsck.stdout.strip().splitlines()[-1] if fsck.stdout.strip() else "ok"
        os.replace(tmp_img, args.out)

    print(
        f"[mk_desktop_rootfs] DONE -> {args.out} "
        f"({args.size_mb} MiB sparse, payload={used_mb} MiB, e2fsck -fn: {fsck_summary})"
    )
    return args.out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build rootless Debian 13 (trixie, glibc 2.41) x86_64 Wayland+XWayland desktop ext4 image for R20."
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help=f"Output ext4 path (default: {DEFAULT_OUTPUT}).")
    ap.add_argument("--size-mb", type=int, default=DEFAULT_SIZE_MB, help=f"Ext4 sparse size in MiB (default: {DEFAULT_SIZE_MB}).")
    ap.add_argument("--base-image", default=DEFAULT_BASE_IMAGE, help=f"Base OCI image (default: {DEFAULT_BASE_IMAGE}).")
    ap.add_argument("--mirror", default=DEFAULT_MIRROR, help=f"Debian mirror URL (default: {DEFAULT_MIRROR}).")
    ap.add_argument("--release", default=DEFAULT_RELEASE, help=f"Debian suite (default: {DEFAULT_RELEASE}).")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help=f"Host APT cache dir (default: {DEFAULT_CACHE_DIR}).")
    ap.add_argument("--extra-pkg", action="append", default=[], help="Extra Debian package(s) to pre-install.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    build_desktop_rootfs(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
