<#
.SYNOPSIS
    Olympus prerequisite installer for Windows.

.DESCRIPTION
    Installs everything needed to build and run Olympus on Windows:
      * Visual Studio Build Tools with the C++ workload (MSVC linker)
      * protoc (lancedb's build-time dependency, for context memory)
      * Rust via rustup (MSVC host toolchain)

    Version policy: ONLY stable releases are used.
      * Build Tools come from Microsoft's stable release channel.
      * Rust defaults to the current *stable* channel (never beta/nightly).
      * Pass -Previous to pin Rust to the previous stable minor
        (latest - 1), e.g. 1.93.x when stable is 1.94.x.

.PARAMETER Previous
    Pin Rust to the previous stable minor version instead of current stable.

.PARAMETER DryRun
    Print the actions that would be taken without executing them.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install-prereqs.ps1
    powershell -ExecutionPolicy Bypass -File scripts\install-prereqs.ps1 -Previous
#>
[CmdletBinding()]
param(
    [switch]$Previous,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$MinRustMinor = 85   # Olympus needs Rust >= 1.85

# Windows PowerShell 5.1 defaults to old TLS; rustup/winget downloads need 1.2+.
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }

function Log($msg)  { Write-Host "==> $msg" -ForegroundColor Cyan }
function Warn($msg) { Write-Host "warning: $msg" -ForegroundColor Yellow }
function Fail($msg) { Write-Host "error: $msg" -ForegroundColor Red; exit 1 }

function Invoke-Step {
    param([string]$Description, [scriptblock]$Action)
    if ($DryRun) {
        Write-Host "  [dry-run] $Description"
    } else {
        & $Action
    }
}

# ── 1. Visual Studio Build Tools (MSVC C++ toolchain) ────────────────
function Test-MsvcInstalled {
    $pf86 = ${env:ProgramFiles(x86)}
    if (-not $pf86) { $pf86 = $env:ProgramFiles }
    $vswhere = Join-Path $pf86 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        $found = & $vswhere -products * `
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
            -latest -property installationPath 2>$null
        if ($found) { return $true }
    }
    # Fallback: rustup's own check is authoritative for what cargo needs.
    return [bool](Get-Command 'link.exe' -ErrorAction SilentlyContinue)
}

function Install-BuildTools {
    if (Test-MsvcInstalled) {
        Log 'MSVC C++ Build Tools already installed'
        return
    }

    if (Get-Command 'winget' -ErrorAction SilentlyContinue) {
        Log 'installing Visual Studio 2022 Build Tools (C++ workload) via winget…'
        Invoke-Step 'winget install Microsoft.VisualStudio.2022.BuildTools (C++ workload)' {
            winget install --id Microsoft.VisualStudio.2022.BuildTools --exact `
                --accept-source-agreements --accept-package-agreements `
                --override '--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
            if ($LASTEXITCODE -ne 0) {
                Warn "winget exited with code $LASTEXITCODE — verify the Build Tools installed correctly"
            }
        }
    } elseif (Get-Command 'choco' -ErrorAction SilentlyContinue) {
        Log 'installing Visual Studio 2022 Build Tools (C++ workload) via Chocolatey…'
        Invoke-Step 'choco install visualstudio2022buildtools + VC workload' {
            choco install -y visualstudio2022buildtools --package-parameters `
                '--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --quiet --norestart'
        }
    } else {
        Warn 'neither winget nor Chocolatey found.'
        Warn 'Install "Build Tools for Visual Studio 2022" manually (select the'
        Warn '"Desktop development with C++" workload):'
        Warn '  https://visualstudio.microsoft.com/visual-cpp-build-tools/'
        if (-not $DryRun) { Fail 'MSVC Build Tools are required to continue' }
    }
}

# ── 2. protoc (lancedb build-time dependency) ─────────────────────────
function Install-Protoc {
    if (Get-Command 'protoc' -ErrorAction SilentlyContinue) {
        Log 'protoc already installed'
        return
    }

    if (Get-Command 'winget' -ErrorAction SilentlyContinue) {
        Log 'installing protoc via winget…'
        Invoke-Step 'winget install Google.Protobuf' {
            winget install --id Google.Protobuf --exact `
                --accept-source-agreements --accept-package-agreements
            if ($LASTEXITCODE -ne 0) {
                Warn "winget exited with code $LASTEXITCODE — verify protoc installed correctly"
            }
        }
    } elseif (Get-Command 'choco' -ErrorAction SilentlyContinue) {
        Log 'installing protoc via Chocolatey…'
        Invoke-Step 'choco install protoc' {
            choco install -y protoc
        }
    } else {
        Warn 'neither winget nor Chocolatey found.'
        Warn 'Install protoc manually: https://github.com/protocolbuffers/protobuf/releases'
        Warn '(context memory / lancedb will fail to build without it)'
    }
}

# ── 3. Rust toolchain via rustup ─────────────────────────────────────
function Install-Rust {
    $cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
    if ($env:Path -notlike "*$cargoBin*") { $env:Path = "$cargoBin;$env:Path" }

    if (-not (Get-Command 'rustup' -ErrorAction SilentlyContinue)) {
        Log 'installing rustup (official installer, stable channel)…'
        Invoke-Step 'download and run rustup-init.exe -y --default-toolchain none' {
            $rustupInit = Join-Path $env:TEMP 'rustup-init.exe'
            Invoke-WebRequest -Uri 'https://win.rustup.rs/x86_64' -OutFile $rustupInit
            & $rustupInit -y --no-modify-path --default-toolchain none --profile minimal
            if ($LASTEXITCODE -ne 0) { Fail "rustup-init failed with code $LASTEXITCODE" }
        }
    } else {
        Log 'rustup already installed'
    }

    # Always resolve the current stable first; never beta/nightly.
    Log 'installing Rust stable (MSVC host toolchain)…'
    Invoke-Step 'rustup toolchain install stable + rustup default stable' {
        rustup toolchain install stable --profile minimal
        rustup default stable
    }

    if ($Previous) {
        # Pin to latest-minus-one: take stable's minor version and step
        # back by one; rustup resolves "1.NN" to the newest 1.NN.x patch.
        if ($DryRun -and -not (Get-Command 'rustc' -ErrorAction SilentlyContinue)) {
            Write-Host '  [dry-run] would pin Rust to the previous stable minor (stable - 1)'
            return
        }
        $stableVersion = (& rustc +stable --version).Split(' ')[1]
        $minor = [int]$stableVersion.Split('.')[1]
        $prev = "1.$($minor - 1)"
        Log "pinning Rust to previous stable ($prev, latest patch)…"
        Invoke-Step "rustup toolchain install $prev + rustup default $prev" {
            rustup toolchain install $prev --profile minimal
            rustup default $prev
        }
    }
}

# ── 4. Verify ────────────────────────────────────────────────────────
function Test-Prerequisites {
    if ($DryRun) { Log 'dry run complete'; return }

    $failures = 0

    if (Test-MsvcInstalled) {
        Log 'MSVC C++ Build Tools: found'
    } else {
        Warn 'MSVC C++ Build Tools not detected — cargo will fail to link.'
        Warn 'A reboot or new terminal may be needed after installation.'
        $failures++
    }

    if (Get-Command 'protoc' -ErrorAction SilentlyContinue) {
        Log "protoc: $(protoc --version)"
    } else {
        Warn 'protoc not found — lancedb (context memory) will fail to build'
        $failures++
    }

    if (Get-Command 'rustc' -ErrorAction SilentlyContinue) {
        $versionLine = (& rustc --version)
        if ($versionLine -match 'nightly|beta') {
            Warn "active toolchain is not stable: $versionLine"
            $failures++
        } else {
            Log "Rust: $versionLine"
        }
        $minor = [int]$versionLine.Split(' ')[1].Split('.')[1]
        if ($minor -lt $MinRustMinor) {
            Warn "Rust is older than the required 1.$MinRustMinor"
            $failures++
        }
    } else {
        Warn 'rustc not found on PATH — open a new terminal and re-run this script to verify'
        $failures++
    }

    if ($failures -eq 0) {
        Log 'all prerequisites installed ✔  — build with: cargo build --release'
    } else {
        Fail 'some prerequisites are missing (see warnings above)'
    }
}

Install-BuildTools
Install-Protoc
Install-Rust
Test-Prerequisites
