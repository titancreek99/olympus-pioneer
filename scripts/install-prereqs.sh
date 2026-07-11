#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# Olympus prerequisite installer (Linux + macOS).
#
# Installs everything needed to build and run Olympus:
#   * C toolchain (gcc/clang, make)
#   * pkg-config + fontconfig/freetype dev headers (Linux GUI text stack)
#   * protoc + the well-known .proto includes (lancedb's build-time dep, for
#     context memory)
#   * Rust via rustup
#
# Version policy: ONLY stable releases are used.
#   * System packages come from the distro's stable repositories.
#   * Rust defaults to the current *stable* channel (never beta/nightly).
#   * Pass --previous to pin Rust to the previous stable minor
#     (latest - 1), e.g. 1.93.x when stable is 1.94.x.
#
# Usage:
#   ./scripts/install-prereqs.sh [--previous] [--dry-run]
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

MIN_RUST_MINOR=85           # Olympus needs Rust >= 1.85
RUST_MODE="stable"          # stable | previous
DRY_RUN=0

for arg in "$@"; do
    case "$arg" in
        --previous) RUST_MODE="previous" ;;
        --dry-run)  DRY_RUN=1 ;;
        -h|--help)
            grep '^#' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
    esac
done

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

run() {
    if [ "$DRY_RUN" = 1 ]; then
        echo "  [dry-run] $*"
    else
        "$@"
    fi
}

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    if command -v sudo >/dev/null 2>&1; then
        SUDO="sudo"
    else
        warn "not root and sudo not found — system package installation may fail"
    fi
fi

# ── 1. System packages ───────────────────────────────────────────────
install_system_packages() {
    local os
    os="$(uname -s)"

    if [ "$os" = "Darwin" ]; then
        # macOS: Xcode Command Line Tools provide clang + make. No
        # fontconfig headers needed (Slint uses the system text stack).
        if xcode-select -p >/dev/null 2>&1; then
            log "Xcode Command Line Tools already installed"
        else
            log "installing Xcode Command Line Tools (a dialog may appear)…"
            run xcode-select --install || true
            warn "re-run this script once the Command Line Tools install finishes"
        fi
        if command -v brew >/dev/null 2>&1; then
            log "installing protoc via Homebrew (needed for context memory / lancedb)…"
            run brew install protobuf
        else
            warn "Homebrew not found — install protoc manually if you want context memory (brew install protobuf)"
        fi
        return
    fi

    if [ "$os" != "Linux" ]; then
        die "unsupported OS '$os' — on Windows install the MSVC Build Tools and rustup manually"
    fi

    # All packages come from the distro's stable repositories. protoc +
    # protobuf dev headers are needed at build time by lancedb (context
    # memory) — on Fedora/RHEL the well-known .proto includes ship in a
    # separate protobuf-devel package from the protoc binary itself.
    if command -v apt-get >/dev/null 2>&1; then
        log "installing packages with apt (Debian/Ubuntu)…"
        run $SUDO apt-get update -qq
        run $SUDO apt-get install -y --no-install-recommends \
            build-essential pkg-config libfontconfig1-dev protobuf-compiler curl ca-certificates
    elif command -v dnf >/dev/null 2>&1; then
        log "installing packages with dnf (Fedora/RHEL)…"
        run $SUDO dnf install -y gcc gcc-c++ make pkgconf-pkg-config fontconfig-devel protobuf-compiler protobuf-devel curl ca-certificates
    elif command -v pacman >/dev/null 2>&1; then
        log "installing packages with pacman (Arch)…"
        run $SUDO pacman -S --needed --noconfirm base-devel pkgconf fontconfig protobuf curl ca-certificates
    elif command -v zypper >/dev/null 2>&1; then
        log "installing packages with zypper (openSUSE)…"
        run $SUDO zypper --non-interactive install gcc gcc-c++ make pkg-config fontconfig-devel protobuf-devel curl ca-certificates
    elif command -v apk >/dev/null 2>&1; then
        log "installing packages with apk (Alpine)…"
        run $SUDO apk add --no-cache build-base pkgconf fontconfig-dev protobuf-dev curl ca-certificates
    else
        die "no supported package manager found (apt/dnf/pacman/zypper/apk) — install a C compiler, pkg-config, fontconfig dev headers and protoc manually"
    fi
}

# ── 2. Rust toolchain via rustup ─────────────────────────────────────
install_rust() {
    export PATH="$HOME/.cargo/bin:$PATH"

    if ! command -v rustup >/dev/null 2>&1; then
        log "installing rustup (official installer, stable channel)…"
        if [ "$DRY_RUN" = 1 ]; then
            echo "  [dry-run] curl https://sh.rustup.rs | sh -s -- -y --default-toolchain none"
        else
            curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
                | sh -s -- -y --no-modify-path --default-toolchain none
        fi
    else
        log "rustup already installed"
    fi
    # Always resolve the current stable first; never beta/nightly.
    log "installing Rust stable…"
    run rustup toolchain install stable --profile minimal
    run rustup default stable

    if [ "$RUST_MODE" = "previous" ]; then
        # Pin to latest-minus-one: take stable's minor version and step
        # back by one; rustup resolves "1.NN" to the newest 1.NN.x patch.
        if [ "$DRY_RUN" = 1 ] && ! command -v rustc >/dev/null 2>&1; then
            echo "  [dry-run] would pin Rust to the previous stable minor (stable - 1)"
            return 0
        fi
        local stable_version minor prev
        stable_version="$(rustc +stable --version | awk '{print $2}')"
        minor="$(echo "$stable_version" | cut -d. -f2)"
        prev="1.$((minor - 1))"
        log "pinning Rust to previous stable ($prev, latest patch)…"
        run rustup toolchain install "$prev" --profile minimal
        run rustup default "$prev"
    fi
}

# ── 3. Verify ────────────────────────────────────────────────────────
verify() {
    [ "$DRY_RUN" = 1 ] && { log "dry run complete"; return; }
    export PATH="$HOME/.cargo/bin:$PATH"

    local failures=0

    if command -v cc >/dev/null 2>&1 || command -v gcc >/dev/null 2>&1 || command -v clang >/dev/null 2>&1; then
        log "C compiler: $( (cc --version || gcc --version || clang --version) 2>/dev/null | head -1)"
    else
        warn "no C compiler found on PATH"; failures=1
    fi

    if [ "$(uname -s)" = "Linux" ]; then
        if pkg-config --exists fontconfig 2>/dev/null; then
            log "fontconfig dev headers: $(pkg-config --modversion fontconfig)"
        else
            warn "pkg-config cannot find fontconfig — GUI build will fail"; failures=1
        fi
    fi

    if command -v protoc >/dev/null 2>&1; then
        log "protoc: $(protoc --version)"
    else
        warn "protoc not found — lancedb (context memory) will fail to build"; failures=1
    fi

    if command -v rustc >/dev/null 2>&1; then
        local version channel minor
        version="$(rustc --version | awk '{print $2}')"
        channel="$(rustc --version)"
        case "$channel" in
            *nightly*|*beta*) warn "active toolchain is not stable: $channel"; failures=1 ;;
            *) log "Rust: $channel" ;;
        esac
        minor="$(echo "$version" | cut -d. -f2)"
        if [ "$minor" -lt "$MIN_RUST_MINOR" ]; then
            warn "Rust $version is older than the required 1.$MIN_RUST_MINOR"; failures=1
        fi
    else
        warn "rustc not found on PATH — open a new shell or 'source \$HOME/.cargo/env'"; failures=1
    fi

    if [ "$failures" = 0 ]; then
        log "all prerequisites installed ✔  — build with: cargo build --release"
        if ! echo "$PATH" | tr ':' '\n' | grep -qx "$HOME/.cargo/bin"; then
            log "note: add \$HOME/.cargo/bin to PATH (e.g. 'source \$HOME/.cargo/env')"
        fi
    else
        die "some prerequisites are missing (see warnings above)"
    fi
}

install_system_packages
install_rust
verify
