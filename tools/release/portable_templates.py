"""Platform launcher script and README templates for portable ``uv`` desktop bundles."""

from __future__ import annotations

import dataclasses
import re

SUPPORTED_PLATFORMS: tuple[str, ...] = (
    "windows-x64",
    "macos-arm64",
    "linux-x64",
)

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
_SAFE_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_STAMP_COMPONENTS_RE = re.compile(
    r"^.+_py(?P<py>[0-9.]+)_(?P<whl>[A-Za-z0-9]+)_(?P<req>[A-Za-z0-9]+)$"
)


def normalize_release_channel(channel: str | None) -> str:
    """Normalize a desktop release channel token to ``"stable"`` or ``"nightly"``."""
    return "nightly" if str(channel or "").strip().lower() == "nightly" else "stable"


def resolve_app_display_name(channel: str | None = "stable") -> str:
    """Return the user-facing desktop app name for ``channel``."""
    return (
        "StepCOVNet Nightly"
        if normalize_release_channel(channel) == "nightly"
        else "StepCOVNet"
    )


def extract_stamp_req_hash(stamp_id: str) -> str:
    """Return the requirements digest token from a structured ``stamp_id``, or ``""``."""
    match = _STAMP_COMPONENTS_RE.fullmatch(str(stamp_id).strip())
    return match.group("req") if match is not None else ""


@dataclasses.dataclass(frozen=True)
class LauncherFile:
    """Single generated launcher or documentation file inside a portable bundle.

    Attributes:
        rel_path: POSIX relative path inside the bundle root directory.
        content: UTF-8 text content of the generated file.
        executable: Whether POSIX execute bits (``0o755``) should be set.
        crlf: Whether line endings should be normalized to Windows CRLF.
    """

    rel_path: str
    content: str
    executable: bool = False
    crlf: bool = False


def validate_template_token(value: str, *, field_name: str) -> str:
    """Validate that a launcher template parameter contains only safe characters.

    Prevents shell, batch, PowerShell, or URL path injection when interpolating
    version/filename/stamp tokens into generated launcher scripts.

    Args:
        value: Raw token string to validate.
        field_name: Parameter name included in error messages.

    Returns:
        Validated trimmed token string.

    Raises:
        ValueError: If ``value`` is empty, contains ``..``, starts with ``.`` or
            ``-``, or includes characters outside ``[A-Za-z0-9._+-]``.
    """
    cleaned = str(value).strip()
    if (
        not cleaned
        or ".." in cleaned
        or cleaned.startswith((".", "-"))
        or not _SAFE_TOKEN_RE.fullmatch(cleaned)
    ):
        raise ValueError(
            f"Unsafe characters in portable template {field_name!r}: {value!r}"
        )
    return cleaned


def _validate_optional_sha256(value: str) -> str:
    """Validate an optional 64-character hex SHA-256 digest.

    Args:
        value: Optional hex SHA-256 digest string (empty string disables check).

    Returns:
        Normalized lowercase 64-char hex digest, or ``""`` when empty.

    Raises:
        ValueError: If ``value`` is non-empty and not a 64-character hex string.
    """
    cleaned = str(value).strip().lower()
    if not cleaned:
        return ""
    if not _SAFE_SHA256_RE.fullmatch(cleaned):
        raise ValueError(f"Expected 64-char hex SHA-256 digest, got {value!r}")
    return cleaned


def render_windows_first_run_gui_ps1(
    *,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    uv_version: str,
    uv_archive_sha256: str = "",
    release_channel: str = "stable",
) -> str:
    """Render ``app/first_run_setup.ps1`` dark native WinForms setup window.

    Runs ``uv`` with ``CreateNoWindow=$true`` and streams stdout/stderr via
    .NET ``ReadLineAsync()`` tasks polled on a WinForms timer (no PowerShell
    threadpool scriptblocks, compatible with Windows PowerShell 5.1).

    Args:
        wheel_filename: Filename of the bundled StepCOVNet ``.whl`` under ``app/``.
        python_version: Python minor version installed via ``uv`` (e.g. ``"3.13"``).
        stamp_id: Deterministic bundle version + wheel digest stamp string.
        uv_version: Pinned ``uv`` release version used if ``bin\\uv.exe`` is fetched.
        uv_archive_sha256: Optional 64-char hex SHA-256 of the Windows ``uv`` zip.

    Returns:
        PowerShell 5.1+ script source text (LF; convert to CRLF when writing).
    """
    wheel = validate_template_token(wheel_filename, field_name="wheel_filename")
    py_ver = validate_template_token(python_version, field_name="python_version")
    stamp = validate_template_token(stamp_id, field_name="stamp_id")
    expected_req = extract_stamp_req_hash(stamp)
    uv_ver = validate_template_token(uv_version, field_name="uv_version")
    uv_sha = _validate_optional_sha256(uv_archive_sha256)
    app_name = resolve_app_display_name(release_channel)

    return f"""param(
    [string]$AppRoot = "",
    [string]$BundleRoot = "",
    [switch]$Cpu,
    [switch]$Gpu,
    [switch]$Offline,
    [switch]$Online,
    [switch]$Reinstall,
    [switch]$TorchOnly,
    [int]$WaitPid = 0
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

if ([string]::IsNullOrWhiteSpace($BundleRoot)) {{
    if (-not [string]::IsNullOrWhiteSpace($env:STEPCOVNET_BUNDLE_ROOT) -and (Test-Path -LiteralPath $env:STEPCOVNET_BUNDLE_ROOT)) {{
        $BundleRoot = $env:STEPCOVNET_BUNDLE_ROOT
    }} else {{
        $BundleRoot = Split-Path -Parent $PSScriptRoot
    }}
}}
if ([string]::IsNullOrWhiteSpace($AppRoot)) {{
    $AppRoot = $BundleRoot
}}
if (-not (Test-Path -LiteralPath $AppRoot)) {{
    New-Item -ItemType Directory -Force -Path $AppRoot | Out-Null
}}
$RootNorm = (Resolve-Path -LiteralPath $AppRoot).Path.TrimEnd('\\')
$BundleNorm = (Resolve-Path -LiteralPath $BundleRoot).Path.TrimEnd('\\')
$RootArg = if ($RootNorm.Length -eq 2 -and $RootNorm[1] -eq ':') {{ "$RootNorm\\" }} else {{ $RootNorm }}
$AppRootDot = "$RootNorm\\."

$env:STEPCOVNET_APP_ROOT = $RootArg
$env:STEPCOVNET_BUNDLE_ROOT = $BundleNorm
$env:STEPCOVNET_CACHE_DIR = "$RootNorm\\cache"
$env:STEPCOVNET_MODELS_BASE_DIR = $RootArg
$env:STEPCOVNET_PRESETS_DIR = "$RootNorm\\app\\configs\\generation"
$env:HF_HOME = "$RootNorm\\cache\\hf_cache"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TORCH_HOME = "$RootNorm\\cache\\torch_cache"
$env:STEPCOVNET_MERT_CACHE_DIR = "$RootNorm\\cache\\mert_cache"
$env:UV_PYTHON_INSTALL_DIR = "$RootNorm\\python"
$env:UV_CACHE_DIR = "$RootNorm\\cache\\uv_cache"

$script:ExpectedUvSha = "{uv_sha}"
$script:UvVersion = "{uv_ver}"
$script:PythonVersion = "{py_ver}"
$script:WheelPath = "$BundleNorm\\app\\{wheel}"
$script:ReqPath = "$BundleNorm\\app\\requirements-desktop.txt"
$script:OnlineReqPath = "$BundleNorm\\app\\requirements-desktop-online.txt"
$script:VenvDir = "$RootNorm\\.venv"
$script:VenvPy = "$RootNorm\\.venv\\Scripts\\python.exe"
$script:StampFile = "$RootNorm\\.venv\\.stepcovnet-stamp"
$script:StampPrefix = "{stamp}"
$script:ExpectedReq = "{expected_req}"
$script:OldPy = ""
$script:OldReq = ""
$script:OldBackend = ""
if (Test-Path -LiteralPath $script:StampFile) {{
    $rawStamp = Get-Content -LiteralPath $script:StampFile -Raw -ErrorAction SilentlyContinue
    if ($null -ne $rawStamp) {{
        $rawStamp = $rawStamp.Trim()
        if ($rawStamp -match '^.+_py([0-9.]+)_[A-Za-z0-9]+_([A-Za-z0-9]+)_([A-Za-z0-9._+-]+)$') {{
            $script:OldPy = $Matches[1]
            $script:OldReq = $Matches[2]
            $script:OldBackend = $Matches[3]
        }} elseif ($rawStamp.StartsWith("$($script:StampPrefix)_", [System.StringComparison]::OrdinalIgnoreCase)) {{
            $tail = $rawStamp.Substring($script:StampPrefix.Length + 1)
            if ($tail -match '^[A-Za-z0-9._+-]+$') {{
                $script:OldBackend = $tail
            }}
        }}
    }}
}}
$script:HasExistingRuntime = (-not $Reinstall) -and (Test-Path -LiteralPath $script:VenvPy) -and (-not [string]::IsNullOrEmpty($script:OldBackend))
$script:HasNvidiaGpu = (Test-Path -LiteralPath "$env:SystemRoot\\System32\\nvml.dll") -or (Test-Path -LiteralPath "$env:SystemRoot\\Sysnative\\nvml.dll") -or (Test-Path -LiteralPath "$env:SystemRoot\\Sysnative\\nvidia-smi.exe") -or ($null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue))
$script:ExplicitBackend = $Cpu -or $Gpu -or $Offline -or $Online -or (-not [string]::IsNullOrWhiteSpace($env:STEPCOVNET_TORCH_BACKEND))
$script:TorchBackend = if ($Gpu) {{ "auto" }} elseif ($Cpu) {{ "cpu" }} elseif ($Offline) {{ if ($script:HasExistingRuntime -and ($script:OldBackend -ine "online")) {{ $script:OldBackend }} else {{ "cpu" }} }} elseif ($Online) {{ "online" }} elseif (-not [string]::IsNullOrWhiteSpace($env:STEPCOVNET_TORCH_BACKEND)) {{ $env:STEPCOVNET_TORCH_BACKEND }} elseif ($script:HasExistingRuntime) {{ $script:OldBackend }} else {{ "online" }}
$script:TorchOnlyMode = [bool]$TorchOnly
$script:ForceFullSetup = [bool]$Reinstall
$script:CurrentUpdateMode = "full"
$script:DepsRetryCount = 0
$script:WaitParentPid = [int]$WaitPid
$script:IsClosing = $false

$BgMain = [System.Drawing.Color]::FromArgb(6, 8, 12)
$BgCard = [System.Drawing.Color]::FromArgb(12, 16, 25)
$BgInput = [System.Drawing.Color]::FromArgb(10, 14, 21)
$BgPillActive = [System.Drawing.Color]::FromArgb(19, 25, 39)
$BgPillDone = [System.Drawing.Color]::FromArgb(12, 35, 29)
$BgPillErr = [System.Drawing.Color]::FromArgb(42, 18, 21)
$BorderSubtle = [System.Drawing.Color]::FromArgb(30, 41, 59)
$Accent = [System.Drawing.Color]::FromArgb(56, 189, 248)
$OkColor = [System.Drawing.Color]::FromArgb(52, 211, 153)
$ErrColor = [System.Drawing.Color]::FromArgb(248, 113, 113)
$TextMain = [System.Drawing.Color]::FromArgb(241, 245, 249)
$TextMuted = [System.Drawing.Color]::FromArgb(148, 163, 184)

$CollapsedHeight = 258
$ExpandedHeight = 452
$script:DetailsOpen = $false

$form = New-Object System.Windows.Forms.Form
$form.Text = "{app_name} Setup"
$form.StartPosition = "CenterScreen"
$form.FormBorderStyle = "FixedDialog"
$form.MaximizeBox = $false
$form.MinimizeBox = $true
$form.ClientSize = New-Object System.Drawing.Size(520, $CollapsedHeight)
$form.BackColor = $BgMain
$form.ForeColor = $TextMain
$form.Font = New-Object System.Drawing.Font("Segoe UI", 9.5)

$icoPath = "$BundleNorm\\resources\\icon.ico"
if (-not (Test-Path -LiteralPath $icoPath)) {{
    $icoPath = "$RootNorm\\resources\\icon.ico"
}}
if (Test-Path -LiteralPath $icoPath) {{
    try {{ $form.Icon = New-Object System.Drawing.Icon($icoPath) }} catch {{}}
}}

$card = New-Object System.Windows.Forms.Panel
$card.Location = New-Object System.Drawing.Point(20, 18)
$card.Size = New-Object System.Drawing.Size(480, 182)
$card.BackColor = $BgCard
$form.Controls.Add($card)

$titleLabel = New-Object System.Windows.Forms.Label
$titleLabel.Text = "{app_name} Setup"
$titleLabel.Font = New-Object System.Drawing.Font("Segoe UI", 13.5, [System.Drawing.FontStyle]::Bold)
$titleLabel.ForeColor = $TextMain
$titleLabel.Location = New-Object System.Drawing.Point(20, 18)
$titleLabel.Size = New-Object System.Drawing.Size(320, 28)
$card.Controls.Add($titleLabel)

$stageBadge = New-Object System.Windows.Forms.Label
$stageBadge.Text = "Python"
$stageBadge.TextAlign = "MiddleRight"
$stageBadge.Font = New-Object System.Drawing.Font("Segoe UI", 9, [System.Drawing.FontStyle]::Bold)
$stageBadge.ForeColor = $Accent
$stageBadge.Location = New-Object System.Drawing.Point(340, 22)
$stageBadge.Size = New-Object System.Drawing.Size(120, 20)
$card.Controls.Add($stageBadge)

$stageNames = @("Python", "Environment", "PyTorch", "Launch")
$stagePills = @()
$pillWidth = 104
$pillGap = 8
for ($i = 0; $i -lt 4; $i++) {{
    $pill = New-Object System.Windows.Forms.Label
    $pill.Text = $stageNames[$i]
    $pill.TextAlign = "MiddleCenter"
    $pill.Font = New-Object System.Drawing.Font("Segoe UI", 8.5, [System.Drawing.FontStyle]::Bold)
    $pill.Location = New-Object System.Drawing.Point((20 + $i * ($pillWidth + $pillGap)), 62)
    $pill.Size = New-Object System.Drawing.Size($pillWidth, 30)
    $pill.BackColor = $BgInput
    $pill.ForeColor = $TextMuted
    $card.Controls.Add($pill)
    $stagePills += $pill
}}

$progressTrack = New-Object System.Windows.Forms.Panel
$progressTrack.Location = New-Object System.Drawing.Point(20, 108)
$progressTrack.Size = New-Object System.Drawing.Size(440, 8)
$progressTrack.BackColor = $BorderSubtle
$card.Controls.Add($progressTrack)

$progressFill = New-Object System.Windows.Forms.Panel
$progressFill.Location = New-Object System.Drawing.Point(0, 0)
$progressFill.Size = New-Object System.Drawing.Size(0, 8)
$progressFill.BackColor = $Accent
$progressTrack.Controls.Add($progressFill)

$statusLine = New-Object System.Windows.Forms.Label
$statusLine.Text = "Starting..."
$statusLine.ForeColor = $TextMuted
$statusLine.Font = New-Object System.Drawing.Font("Segoe UI", 8.5)
$statusLine.Location = New-Object System.Drawing.Point(20, 124)
$statusLine.Size = New-Object System.Drawing.Size(440, 18)
$card.Controls.Add($statusLine)

$gpuCheck = New-Object System.Windows.Forms.CheckBox
$gpuCheck.Text = "Install NVIDIA GPU acceleration (~2.5 GB)"
$gpuCheck.ForeColor = $TextMain
$gpuCheck.BackColor = $BgCard
$gpuCheck.Font = New-Object System.Drawing.Font("Segoe UI", 8.5)
$gpuCheck.Location = New-Object System.Drawing.Point(20, 148)
$gpuCheck.Size = New-Object System.Drawing.Size(440, 22)
$gpuCheck.Checked = $false
$gpuCheck.Visible = $false
$card.Controls.Add($gpuCheck)

$detailsBtn = New-Object System.Windows.Forms.Button
$detailsBtn.Text = "Details"
$detailsBtn.FlatStyle = "Flat"
$detailsBtn.FlatAppearance.BorderColor = $BorderSubtle
$detailsBtn.BackColor = $BgCard
$detailsBtn.ForeColor = $TextMuted
$detailsBtn.Location = New-Object System.Drawing.Point(20, 214)
$detailsBtn.Size = New-Object System.Drawing.Size(86, 28)
$form.Controls.Add($detailsBtn)

$installBtn = New-Object System.Windows.Forms.Button
$installBtn.Text = "Install"
$installBtn.FlatStyle = "Flat"
$installBtn.FlatAppearance.BorderColor = $Accent
$installBtn.BackColor = $BgPillActive
$installBtn.ForeColor = $TextMain
$installBtn.Location = New-Object System.Drawing.Point(400, 214)
$installBtn.Size = New-Object System.Drawing.Size(100, 28)
$installBtn.Visible = $false
$form.Controls.Add($installBtn)

$retryBtn = New-Object System.Windows.Forms.Button
$retryBtn.Text = "Retry"
$retryBtn.FlatStyle = "Flat"
$retryBtn.FlatAppearance.BorderColor = $Accent
$retryBtn.BackColor = $BgPillActive
$retryBtn.ForeColor = $TextMain
$retryBtn.Location = New-Object System.Drawing.Point(234, 214)
$retryBtn.Size = New-Object System.Drawing.Size(80, 28)
$retryBtn.Visible = $false
$form.Controls.Add($retryBtn)

$retryCpuBtn = New-Object System.Windows.Forms.Button
$retryCpuBtn.Text = "Retry CPU"
$retryCpuBtn.FlatStyle = "Flat"
$retryCpuBtn.FlatAppearance.BorderColor = $BorderSubtle
$retryCpuBtn.BackColor = $BgCard
$retryCpuBtn.ForeColor = $TextMain
$retryCpuBtn.Location = New-Object System.Drawing.Point(322, 214)
$retryCpuBtn.Size = New-Object System.Drawing.Size(92, 28)
$retryCpuBtn.Visible = $false
$form.Controls.Add($retryCpuBtn)

$closeBtn = New-Object System.Windows.Forms.Button
$closeBtn.Text = "Close"
$closeBtn.FlatStyle = "Flat"
$closeBtn.FlatAppearance.BorderColor = $BorderSubtle
$closeBtn.BackColor = $BgCard
$closeBtn.ForeColor = $TextMuted
$closeBtn.Location = New-Object System.Drawing.Point(422, 214)
$closeBtn.Size = New-Object System.Drawing.Size(78, 28)
$closeBtn.Visible = $false
$form.Controls.Add($closeBtn)

$logBox = New-Object System.Windows.Forms.TextBox
$logBox.Multiline = $true
$logBox.ReadOnly = $true
$logBox.ScrollBars = "Vertical"
$logBox.WordWrap = $true
$logBox.BackColor = $BgInput
$logBox.ForeColor = $TextMuted
$logBox.BorderStyle = "FixedSingle"
$logBox.Font = New-Object System.Drawing.Font("Consolas", 8.25)
$logBox.Location = New-Object System.Drawing.Point(20, 254)
$logBox.Size = New-Object System.Drawing.Size(480, 180)
$logBox.Visible = $false
$form.Controls.Add($logBox)

function Set-DetailsOpen([bool]$open) {{
    $script:DetailsOpen = $open
    $logBox.Visible = $open
    $targetH = if ($open) {{ $ExpandedHeight }} else {{ $CollapsedHeight }}
    $form.ClientSize = New-Object System.Drawing.Size(520, $targetH)
    $detailsBtn.Text = if ($open) {{ "Hide Details" }} else {{ "Details" }}
}}

function Append-Log([string]$line) {{
    if ([string]::IsNullOrEmpty($line)) {{ return }}
    $logBox.AppendText($line + "`r`n")
    $statusLine.Text = $line
}}

function Set-Progress([int]$pct) {{
    $clamped = [Math]::Max(0, [Math]::Min(100, $pct))
    $progressFill.Width = [int]([Math]::Round($progressTrack.Width * ($clamped / 100.0)))
}}

function Update-Pills([int]$activeIdx, [bool]$failed = $false) {{
    for ($i = 0; $i -lt 4; $i++) {{
        if ($i -lt $activeIdx) {{
            $stagePills[$i].BackColor = $BgPillDone
            $stagePills[$i].ForeColor = $OkColor
        }} elseif ($i -eq $activeIdx) {{
            if ($failed) {{
                $stagePills[$i].BackColor = $BgPillErr
                $stagePills[$i].ForeColor = $ErrColor
            }} else {{
                $stagePills[$i].BackColor = $BgPillActive
                $stagePills[$i].ForeColor = $Accent
            }}
        }} else {{
            $stagePills[$i].BackColor = $BgInput
            $stagePills[$i].ForeColor = $TextMuted
        }}
    }}
}}

function Sync-BundleMetadata() {{
    if ($BundleNorm -ieq $RootNorm) {{ return }}
    foreach ($sub in @("app", "resources")) {{
        $srcDir = Join-Path $BundleNorm $sub
        if (Test-Path -LiteralPath $srcDir) {{
            $dstDir = Join-Path $RootNorm $sub
            if (Test-Path -LiteralPath $dstDir) {{
                Remove-Item -LiteralPath $dstDir -Recurse -Force
            }}
            Copy-Item -LiteralPath $srcDir -Destination $dstDir -Recurse -Force
        }}
    }}
    $bundleUv = "$BundleNorm\\bin\\uv.exe"
    if (Test-Path -LiteralPath $bundleUv) {{
        $dstBin = "$RootNorm\\bin"
        $dstUv = "$dstBin\\uv.exe"
        New-Item -ItemType Directory -Force -Path $dstBin | Out-Null
        $needCopy = -not (Test-Path -LiteralPath $dstUv)
        if (-not $needCopy) {{
            $srcHash = (Get-FileHash -LiteralPath $bundleUv -Algorithm SHA256).Hash
            $dstHash = (Get-FileHash -LiteralPath $dstUv -Algorithm SHA256).Hash
            $needCopy = ($srcHash -ne $dstHash)
        }}
        if ($needCopy) {{
            Copy-Item -LiteralPath $bundleUv -Destination $dstUv -Force
        }}
        try {{ (Get-Item -LiteralPath $dstUv).IsReadOnly = $false }} catch {{}}
    }}
}}

function Resolve-UvBinary() {{
    $localUv = "$RootNorm\\bin\\uv.exe"
    if (Test-Path -LiteralPath $localUv) {{ return $localUv }}
    if ($BundleNorm -ieq $RootNorm) {{
        $bundleUv = "$BundleNorm\\bin\\uv.exe"
        if (Test-Path -LiteralPath $bundleUv) {{ return $bundleUv }}
    }}
    $cmd = Get-Command uv.exe -ErrorAction SilentlyContinue
    if ($cmd -and (Test-Path -LiteralPath $cmd.Source)) {{ return $cmd.Source }}

    Append-Log "Downloading uv $($script:UvVersion)..."
    $binDir = "$RootNorm\\bin"
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $zip = Join-Path ([System.IO.Path]::GetTempPath()) ("stepcovnet-uv-" + [guid]::NewGuid().ToString("N") + ".zip")
    try {{
        $url = "https://github.com/astral-sh/uv/releases/download/$($script:UvVersion)/uv-x86_64-pc-windows-msvc.zip"
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
        if (-not [string]::IsNullOrEmpty($script:ExpectedUvSha)) {{
            $hash = (Get-FileHash -Path $zip -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($hash -ne $script:ExpectedUvSha) {{
                throw "uv zip SHA-256 mismatch: $hash"
            }}
        }}
        Expand-Archive -Path $zip -DestinationPath $binDir -Force
    }} finally {{
        Remove-Item -Path $zip -Force -ErrorAction SilentlyContinue
    }}
    if (-not (Test-Path -LiteralPath $localUv)) {{
        throw "uv.exe not found after extraction"
    }}
    return $localUv
}}

function Quote-Arg([string]$arg) {{
    if ($arg -match '[\\s"]') {{
        $escaped = [regex]::Replace($arg, '(\\\\+)"', '$1$1\\"')
        $escaped = [regex]::Replace($escaped, '(\\\\+)$', '$1$1')
        return '"' + $escaped + '"'
    }}
    return $arg
}}

function Start-HiddenProcess([string]$exe, [string[]]$argList) {{
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exe
    $psi.Arguments = ($argList | ForEach-Object {{ Quote-Arg $_ }}) -join ' '
    $psi.WorkingDirectory = $RootArg
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $p = New-Object System.Diagnostics.Process
    $p.StartInfo = $psi
    [void]$p.Start()
    return $p
}}

function Launch-DesktopApp() {{
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.WorkingDirectory = $RootArg
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    if (Test-Path -LiteralPath $script:VenvPy) {{
        $psi.FileName = $script:VenvPy
        $psi.Arguments = "-m stepcovnet.desktop.launch --app-root `"$AppRootDot`""
    }} elseif (($BundleNorm -ieq $RootNorm) -and (Test-Path -LiteralPath "$BundleNorm\\StepCOVNet.exe")) {{
        $psi.FileName = "$BundleNorm\\StepCOVNet.exe"
        $psi.Arguments = ""
    }} elseif (Test-Path -LiteralPath "$RootNorm\\StepCOVNet.exe") {{
        $psi.FileName = "$RootNorm\\StepCOVNet.exe"
        $psi.Arguments = ""
    }} else {{
        throw "Desktop Python runtime not found at $($script:VenvPy)"
    }}
    [void][System.Diagnostics.Process]::Start($psi)
}}

$script:Proc = $null
$script:OutTask = $null
$script:ErrTask = $null
$script:Steps = @()
$script:StepIdx = 0
$script:UvBin = ""

function Show-Failure([string]$msg) {{
    $timer.Stop()
    Update-Pills -activeIdx ([Math]::Min($script:StepIdx, 3)) -failed $true
    $stageBadge.Text = "Failed"
    $stageBadge.ForeColor = $ErrColor
    $progressFill.BackColor = $ErrColor
    Append-Log $msg
    Set-DetailsOpen $true
    $retryBtn.Visible = $true
    $retryCpuBtn.Visible = $true
    $closeBtn.Visible = $true
}}

function Start-CurrentStep() {{
    if ($script:StepIdx -ge $script:Steps.Count) {{
        $expectedStamp = "$($script:StampPrefix)_$($script:TorchBackend)"
        $stampParent = Split-Path -Parent $script:StampFile
        New-Item -ItemType Directory -Force -Path $stampParent | Out-Null
        Set-Content -LiteralPath $script:StampFile -Value $expectedStamp -Encoding ASCII
        try {{
            $cacheItem = Get-Item -LiteralPath "$RootNorm\\cache" -Force -ErrorAction SilentlyContinue
            $uvItem = Get-Item -LiteralPath "$RootNorm\\cache\\uv_cache" -Force -ErrorAction SilentlyContinue
            if (($null -ne $cacheItem) -and ($null -ne $uvItem) -and
                (($cacheItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -eq 0) -and
                (($uvItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -eq 0)) {{
                Remove-Item -LiteralPath $uvItem.FullName -Recurse -Force -ErrorAction SilentlyContinue
            }}
        }} catch {{}}
        Update-Pills -activeIdx 4 -failed $false
        $stageBadge.Text = "Launch"
        $stageBadge.ForeColor = $OkColor
        $progressFill.BackColor = $OkColor
        Set-Progress 100
        $statusLine.Text = "Ready"
        $timer.Stop()
        try {{
            Launch-DesktopApp
            $form.Close()
        }} catch {{
            Show-Failure "Launch failed: $($_.Exception.Message)"
        }}
        return
    }}

    $step = $script:Steps[$script:StepIdx]
    $pillIdx = [int]$step.Pill
    Update-Pills -activeIdx $pillIdx -failed $false
    $stageBadge.Text = $stageNames[$pillIdx]
    $stageBadge.ForeColor = $Accent
    Set-Progress ([int]$step.Pct)
    Append-Log "[$($pillIdx + 1)/4] $($stageNames[$pillIdx])"
    try {{
        $script:Proc = Start-HiddenProcess $script:UvBin $step.Args
        $script:OutTask = $script:Proc.StandardOutput.ReadLineAsync()
        $script:ErrTask = $script:Proc.StandardError.ReadLineAsync()
    }} catch {{
        Show-Failure "Failed to start step: $($_.Exception.Message)"
    }}
}}

function Begin-Setup([string]$backend) {{
    $script:TorchBackend = $backend
    $gpuCheck.Visible = $false
    $installBtn.Visible = $false
    $retryBtn.Visible = $false
    $retryCpuBtn.Visible = $false
    $closeBtn.Visible = $false
    $progressFill.BackColor = $Accent
    $logBox.Clear()
    Update-Pills -activeIdx 0 -failed $false
    Set-Progress 5

    if ($script:WaitParentPid -gt 0) {{
        $statusLine.Text = "Waiting for {app_name} to close..."
        $deadline = (Get-Date).AddSeconds(15)
        $parentExited = $false
        while (-not $script:IsClosing -and -not $form.IsDisposed -and (Get-Date) -lt $deadline) {{
            $parentProc = Get-Process -Id $script:WaitParentPid -ErrorAction SilentlyContinue
            if ($null -eq $parentProc) {{
                $parentExited = $true
                break
            }}
            [System.Windows.Forms.Application]::DoEvents()
            Start-Sleep -Milliseconds 150
        }}
        if ($script:IsClosing -or $form.IsDisposed) {{ return }}
        if (-not $parentExited) {{
            Show-Failure "{app_name} is still running. Close it and click Retry."
            return
        }}
        $script:WaitParentPid = 0
    }}

    try {{
        New-Item -ItemType Directory -Force -Path "$RootNorm\\cache" | Out-Null
        New-Item -ItemType Directory -Force -Path "$RootNorm\\models" | Out-Null
        Sync-BundleMetadata
        if (Test-Path -LiteralPath "$RootNorm\\app\\requirements-desktop.txt") {{
            $script:ReqPath = "$RootNorm\\app\\requirements-desktop.txt"
        }}
        if (Test-Path -LiteralPath "$RootNorm\\app\\requirements-desktop-online.txt") {{
            $script:OnlineReqPath = "$RootNorm\\app\\requirements-desktop-online.txt"
        }}
        if (Test-Path -LiteralPath "$RootNorm\\app\\{wheel}") {{
            $script:WheelPath = "$RootNorm\\app\\{wheel}"
        }}
        $script:UvBin = Resolve-UvBinary
    }} catch {{
        Show-Failure $_.Exception.Message
        return
    }}

    $useOnlineReqs = ($script:TorchBackend -ieq "online") -and (Test-Path -LiteralPath $script:OnlineReqPath)
    $installDepsArgs = if ($useOnlineReqs) {{
        @("pip", "install", "--python", $script:VenvPy, "-r", $script:OnlineReqPath)
    }} else {{
        @("pip", "install", "--python", $script:VenvPy, "--torch-backend", $script:TorchBackend, "-r", $script:ReqPath)
    }}

    if ($script:TorchOnlyMode -and (Test-Path -LiteralPath $script:VenvPy)) {{
        $script:CurrentUpdateMode = "torch_only"
        $script:Steps = @(
            @{{ Pill = 2; Pct = 45; Args = @("pip", "install", "--python", $script:VenvPy, "--reinstall-package", "torch", "--reinstall-package", "torchaudio", "--torch-backend", $script:TorchBackend, "-r", $script:ReqPath) }}
        )
    }} elseif (-not $script:ForceFullSetup -and (Test-Path -LiteralPath $script:VenvPy) -and ($script:OldPy -eq $script:PythonVersion) -and ($script:OldBackend -ieq "online") -and ($script:TorchBackend -ine "online")) {{
        $script:CurrentUpdateMode = "offline_upgrade"
        $form.Text = "Installing Offline Engine"
        $titleLabel.Text = "Installing Offline Engine"
        $statusLine.Text = "Installing local AI engine (PyTorch and audio libraries)..."
        $script:Steps = @(
            @{{ Pill = 2; Pct = 58; Args = @("pip", "install", "--python", $script:VenvPy, "--torch-backend", $script:TorchBackend, "-r", $script:ReqPath) }},
            @{{ Pill = 3; Pct = 88; Args = @("pip", "install", "--python", $script:VenvPy, "--no-deps", "--force-reinstall", $script:WheelPath) }}
        )
    }} elseif (-not $script:ForceFullSetup -and (Test-Path -LiteralPath $script:VenvPy) -and ($script:OldPy -eq $script:PythonVersion) -and ($script:OldBackend -ieq $script:TorchBackend) -and (-not [string]::IsNullOrEmpty($script:ExpectedReq)) -and ($script:OldReq -eq $script:ExpectedReq)) {{
        $script:CurrentUpdateMode = "wheel"
        $form.Text = "Updating {app_name}"
        $titleLabel.Text = "Updating {app_name}"
        $statusLine.Text = "Applying app update (keeping existing runtime and models)..."
        $script:Steps = @(
            @{{ Pill = 3; Pct = 82; Args = @("pip", "install", "--python", $script:VenvPy, "--no-deps", "--force-reinstall", $script:WheelPath) }}
        )
    }} elseif (-not $script:ForceFullSetup -and (Test-Path -LiteralPath $script:VenvPy) -and ($script:OldPy -eq $script:PythonVersion) -and ($script:OldBackend -ieq $script:TorchBackend)) {{
        $script:CurrentUpdateMode = "deps"
        $form.Text = "Updating {app_name}"
        $titleLabel.Text = "Updating {app_name}"
        $statusLine.Text = "Updating packages (keeping existing Python runtime)..."
        $script:Steps = @(
            @{{ Pill = 2; Pct = 58; Args = $installDepsArgs }},
            @{{ Pill = 3; Pct = 88; Args = @("pip", "install", "--python", $script:VenvPy, "--no-deps", "--force-reinstall", $script:WheelPath) }}
        )
    }} else {{
        $script:CurrentUpdateMode = "full"
        $form.Text = "{app_name} Setup"
        $titleLabel.Text = "{app_name} Setup"
        $script:Steps = @(
            @{{ Pill = 0; Pct = 12; Args = @("python", "install", $script:PythonVersion) }},
            @{{ Pill = 1; Pct = 32; Args = @("venv", $script:VenvDir, "--python", $script:PythonVersion, "--clear") }},
            @{{ Pill = 2; Pct = 58; Args = $installDepsArgs }},
            @{{ Pill = 3; Pct = 88; Args = @("pip", "install", "--python", $script:VenvPy, "--no-deps", "--force-reinstall", $script:WheelPath) }}
        )
    }}
    $script:StepIdx = 0
    Start-CurrentStep
    $timer.Start()
}}

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 100
$timer.Add_Tick({{
    if ($null -eq $script:Proc) {{ return }}

    $drained = 0
    while ($null -ne $script:OutTask -and $script:OutTask.IsCompleted -and $drained -lt 200) {{
        $drained++
        if ($script:OutTask.IsFaulted -or $script:OutTask.IsCanceled) {{
            $script:OutTask = $null
            break
        }}
        try {{
            $line = $script:OutTask.Result
        }} catch {{
            $script:OutTask = $null
            break
        }}
        if ($null -eq $line) {{
            $script:OutTask = $null
        }} else {{
            Append-Log $line
            $script:OutTask = $script:Proc.StandardOutput.ReadLineAsync()
        }}
    }}
    while ($null -ne $script:ErrTask -and $script:ErrTask.IsCompleted -and $drained -lt 400) {{
        $drained++
        if ($script:ErrTask.IsFaulted -or $script:ErrTask.IsCanceled) {{
            $script:ErrTask = $null
            break
        }}
        try {{
            $line = $script:ErrTask.Result
        }} catch {{
            $script:ErrTask = $null
            break
        }}
        if ($null -eq $line) {{
            $script:ErrTask = $null
        }} else {{
            Append-Log $line
            $script:ErrTask = $script:Proc.StandardError.ReadLineAsync()
        }}
    }}

    if ($script:Proc.HasExited -and $null -eq $script:OutTask -and $null -eq $script:ErrTask) {{
        $rc = $script:Proc.ExitCode
        $script:Proc.Dispose()
        $script:Proc = $null
        if ($rc -ne 0) {{
            if ($script:CurrentUpdateMode -eq "wheel" -and -not $script:ForceFullSetup) {{
                $timer.Stop()
                Append-Log "Fast update failed (exit $rc); rebuilding local environment..."
                $script:ForceFullSetup = $true
                Begin-Setup $script:TorchBackend
                return
            }}
            Show-Failure "Exit code $rc"
            return
        }}
        $script:StepIdx++
        Start-CurrentStep
    }}
}})

$detailsBtn.Add_Click({{ Set-DetailsOpen (-not $script:DetailsOpen) }})
$installBtn.Add_Click({{
    $chosen = if ($gpuCheck.Checked) {{ "auto" }} else {{ "cpu" }}
    Begin-Setup $chosen
}})
$retryBtn.Add_Click({{
    if ($script:CurrentUpdateMode -eq "deps" -or $script:CurrentUpdateMode -eq "offline_upgrade") {{
        $script:DepsRetryCount++
        if ($script:DepsRetryCount -ge 2) {{
            $script:ForceFullSetup = $true
        }}
    }}
    Begin-Setup $script:TorchBackend
}})
$retryCpuBtn.Add_Click({{
    $script:ForceFullSetup = $true
    Begin-Setup "cpu"
}})
$closeBtn.Add_Click({{ $form.Close() }})
$form.Add_Shown({{
    if (-not $script:TorchOnlyMode -and -not $script:ExplicitBackend -and ($script:TorchBackend -ine "online") -and $script:HasNvidiaGpu -and -not $script:HasExistingRuntime) {{
        $stageBadge.Text = "Ready"
        $statusLine.Text = "Lightweight CPU runtime (~180 MB) installs by default."
        $gpuCheck.Visible = $true
        $installBtn.Visible = $true
        Set-Progress 0
        Update-Pills -activeIdx 0 -failed $false
    }} else {{
        Begin-Setup $script:TorchBackend
    }}
}})
$form.Add_FormClosing({{
    $script:IsClosing = $true
    $timer.Stop()
    if ($null -ne $script:Proc -and -not $script:Proc.HasExited) {{
        try {{ $script:Proc.Kill() }} catch {{}}
    }}
}})

[void]$form.ShowDialog()
"""


def render_windows_launcher(
    *,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    uv_version: str,
    default_preset: str,
    uv_archive_sha256: str = "",
) -> str:
    """Render ``Launch StepCOVNet.bat`` for Windows portable ``uv`` bundles.

    Uses flat ``if ... goto`` control flow (never parse-time ``%VAR%`` expansion
    inside parenthesized blocks), preserves drive roots like ``E:\\``, and
    reads ``$env:APP_ROOT`` inside PowerShell so apostrophes in folder paths
    never break fallback ``uv`` downloads.

    Args:
        wheel_filename: Filename of the bundled StepCOVNet ``.whl`` under ``app/``.
        python_version: Python minor version installed via ``uv`` (e.g. ``"3.13"``).
        stamp_id: Deterministic bundle version + wheel digest stamp string.
        uv_version: Pinned ``uv`` release version used if ``bin\\uv.exe`` is fetched.
        default_preset: Default generation preset label shown in setup logs.
        uv_archive_sha256: Optional 64-char hex SHA-256 of the Windows ``uv`` zip.

    Returns:
        Windows batch script source text (LF; convert to CRLF when writing).
    """
    wheel = validate_template_token(wheel_filename, field_name="wheel_filename")
    py_ver = validate_template_token(python_version, field_name="python_version")
    stamp = validate_template_token(stamp_id, field_name="stamp_id")
    expected_req = extract_stamp_req_hash(stamp)
    uv_ver = validate_template_token(uv_version, field_name="uv_version")
    validate_template_token(default_preset, field_name="default_preset")
    uv_sha = _validate_optional_sha256(uv_archive_sha256)

    ps_hash_check = (
        f"$h=(Get-FileHash -Path $zip -Algorithm SHA256).Hash.ToLowerInvariant(); "
        f"if($h -ne '{uv_sha}'){{ throw ('uv zip SHA-256 mismatch: ' + $h) }}; "
        if uv_sha
        else ""
    )

    return f"""@echo off
setlocal EnableExtensions

rem Resolve portable bundle root (preserve drive root like E:\\ while stripping trailing \\ elsewhere)
set "BUNDLE_ROOT=%~dp0"
if not "%BUNDLE_ROOT:~3%"=="" if "%BUNDLE_ROOT:~-1%"=="\\" set "BUNDLE_ROOT=%BUNDLE_ROOT:~0,-1%"
set "BUNDLE_ROOT_NORM=%BUNDLE_ROOT%"
if "%BUNDLE_ROOT_NORM:~-1%"=="\\" set "BUNDLE_ROOT_NORM=%BUNDLE_ROOT_NORM:~0,-1%"
set "APP_ROOT=%STEPCOVNET_APP_ROOT%"
if "%APP_ROOT%"=="" set "APP_ROOT=%BUNDLE_ROOT%"
if not "%APP_ROOT:~3%"=="" if "%APP_ROOT:~-1%"=="\\" set "APP_ROOT=%APP_ROOT:~0,-1%"
set "APP_ROOT_NORM=%APP_ROOT%"
if "%APP_ROOT_NORM:~-1%"=="\\" set "APP_ROOT_NORM=%APP_ROOT_NORM:~0,-1%"
if not exist "%APP_ROOT_NORM%" mkdir "%APP_ROOT_NORM%"

rem Keep every Python, uv, Hugging Face, Torch, and StepCOVNet file inside this folder
set "STEPCOVNET_APP_ROOT=%APP_ROOT%"
set "STEPCOVNET_BUNDLE_ROOT=%BUNDLE_ROOT%"
set "STEPCOVNET_CACHE_DIR=%APP_ROOT_NORM%\\cache"
set "STEPCOVNET_MODELS_BASE_DIR=%APP_ROOT%"
set "STEPCOVNET_PRESETS_DIR=%BUNDLE_ROOT_NORM%\\app\\configs\\generation"
if exist "%APP_ROOT_NORM%\\app\\configs\\generation" set "STEPCOVNET_PRESETS_DIR=%APP_ROOT_NORM%\\app\\configs\\generation"
set "HF_HOME=%APP_ROOT_NORM%\\cache\\hf_cache"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "TORCH_HOME=%APP_ROOT_NORM%\\cache\\torch_cache"
set "STEPCOVNET_MERT_CACHE_DIR=%APP_ROOT_NORM%\\cache\\mert_cache"
set "UV_PYTHON_INSTALL_DIR=%APP_ROOT_NORM%\\python"
set "UV_CACHE_DIR=%APP_ROOT_NORM%\\cache\\uv_cache"

set "TORCH_BACKEND=%STEPCOVNET_TORCH_BACKEND%"
set "EXPLICIT_BACKEND=0"
set "OFFLINE_REQUESTED=0"
if not "%TORCH_BACKEND%"=="" set "EXPLICIT_BACKEND=1"
if "%TORCH_BACKEND%"=="" set "TORCH_BACKEND=online"
set "FORCE_REINSTALL=0"
set "CONSOLE_MODE=0"
set "EXTRA_ARGS="

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--online" (
    set "TORCH_BACKEND=online"
    set "EXPLICIT_BACKEND=1"
    set "OFFLINE_REQUESTED=0"
    shift
    goto parse_args
)
if /I "%~1"=="--offline" (
    set "TORCH_BACKEND=cpu"
    set "EXPLICIT_BACKEND=1"
    set "OFFLINE_REQUESTED=1"
    shift
    goto parse_args
)
if /I "%~1"=="--cpu" (
    set "TORCH_BACKEND=cpu"
    set "EXPLICIT_BACKEND=1"
    set "OFFLINE_REQUESTED=0"
    shift
    goto parse_args
)
if /I "%~1"=="--gpu" (
    set "TORCH_BACKEND=auto"
    set "EXPLICIT_BACKEND=1"
    set "OFFLINE_REQUESTED=0"
    shift
    goto parse_args
)
if /I "%~1"=="--reinstall" (
    set "FORCE_REINSTALL=1"
    shift
    goto parse_args
)
if /I "%~1"=="--console" (
    set "CONSOLE_MODE=1"
    shift
    goto parse_args
)
if /I "%~1"=="--check" (
    set "CONSOLE_MODE=1"
    set "EXTRA_ARGS=%EXTRA_ARGS% --check"
    shift
    goto parse_args
)
if /I "%~1"=="--no-gui" (
    set "CONSOLE_MODE=1"
    set "EXTRA_ARGS=%EXTRA_ARGS% --no-gui"
    shift
    goto parse_args
)
if /I "%~1"=="--download-preset" (
    set "CONSOLE_MODE=1"
    set "EXTRA_ARGS=%EXTRA_ARGS% --download-preset"
    shift
    goto parse_args
)
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto parse_args

:args_done
set "STAMP_FILE=%APP_ROOT_NORM%\\.venv\\.stepcovnet-stamp"
set "VENV_PY=%APP_ROOT_NORM%\\.venv\\Scripts\\python.exe"
set "VENV_PYW=%APP_ROOT_NORM%\\.venv\\Scripts\\pythonw.exe"
set "CURRENT_STAMP="
set "OLD_PY="
set "OLD_REQ="
set "OLD_BACKEND="
if exist "%STAMP_FILE%" set /p CURRENT_STAMP=<"%STAMP_FILE%"
if "%CURRENT_STAMP%"=="" goto backend_resolved
for /f "tokens=1-6 delims=_" %%A in ("%CURRENT_STAMP%") do (
    if "%%F"=="" if not "%%E"=="" (
        set "OLD_PY=%%B"
        set "OLD_REQ=%%D"
        set "OLD_BACKEND=%%E"
    )
)
if not "%OLD_PY%"=="" if /I not "%OLD_PY:~0,2%"=="py" (
    set "OLD_PY="
    set "OLD_REQ="
    set "OLD_BACKEND="
)
if "%OLD_BACKEND%"=="" if /I "%CURRENT_STAMP:~0,{len(stamp) + 1}%"=="{stamp}_" (
    set "OLD_BACKEND=%CURRENT_STAMP:~{len(stamp) + 1}%"
)
if "%OFFLINE_REQUESTED%"=="1" if "%FORCE_REINSTALL%"=="0" if not "%OLD_BACKEND%"=="" if /I not "%OLD_BACKEND%"=="online" set "TORCH_BACKEND=%OLD_BACKEND%"
if "%EXPLICIT_BACKEND%"=="0" if "%FORCE_REINSTALL%"=="0" if not "%OLD_BACKEND%"=="" set "TORCH_BACKEND=%OLD_BACKEND%"
:backend_resolved
set "EXPECTED_STAMP={stamp}_%TORCH_BACKEND%"
set "EXPECTED_REQ={expected_req}"
set "NEED_SETUP=0"
set "UPDATE_MODE=full"

if "%FORCE_REINSTALL%"=="1" set "NEED_SETUP=1"
if not exist "%VENV_PY%" set "NEED_SETUP=1"
if not exist "%STAMP_FILE%" set "NEED_SETUP=1"
if not "%NEED_SETUP%"=="0" goto after_stamp_check

if not "%CURRENT_STAMP%"=="%EXPECTED_STAMP%" set "NEED_SETUP=1"

:after_stamp_check
if not "%NEED_SETUP%"=="1" goto launch_app

if "%FORCE_REINSTALL%"=="1" goto announce_full_setup
if not exist "%VENV_PY%" goto announce_full_setup
if /I not "%OLD_PY%"=="py{py_ver}" goto announce_full_setup
if /I "%OLD_BACKEND%"=="online" if /I not "%TORCH_BACKEND%"=="online" (
    set "UPDATE_MODE=deps"
    echo [StepCOVNet] Installing Offline AI engine ^(%TORCH_BACKEND%^) into existing runtime...
    goto run_uv_setup
)
if /I not "%OLD_BACKEND%"=="%TORCH_BACKEND%" goto announce_full_setup
if not "%EXPECTED_REQ%"=="" if /I "%OLD_REQ%"=="%EXPECTED_REQ%" (
    set "UPDATE_MODE=wheel"
    echo [StepCOVNet] Applying app update ^(keeping existing Python {py_ver} and %TORCH_BACKEND% runtime^)...
    goto run_uv_setup
)
set "UPDATE_MODE=deps"
echo [StepCOVNet] Updating packages ^(keeping existing Python {py_ver} and %TORCH_BACKEND% runtime^)...
goto run_uv_setup

:announce_full_setup
echo.
echo ============================================================================
echo   StepCOVNet Portable Setup (one-time per machine)
echo   - Installs lightweight Online desktop shell (~50 MB) by default
echo   - Upgrade to Offline AI engine (CPU or NVIDIA CUDA) anytime inside Models
echo   - Pass --offline / --cpu / --gpu to install local PyTorch right away
echo   - Future app updates apply in seconds without re-downloading dependencies
echo ============================================================================
echo.

if /I not "%TORCH_BACKEND%"=="auto" goto announce_explicit_backend
where nvidia-smi >nul 2>&1
if errorlevel 1 goto announce_cpu_backend
echo [StepCOVNet] NVIDIA GPU detected -- uv will install CUDA-enabled PyTorch.
goto run_uv_setup

:announce_cpu_backend
echo [StepCOVNet] No NVIDIA GPU detected -- uv will install CPU PyTorch.
goto run_uv_setup

:announce_explicit_backend
echo [StepCOVNet] Using explicit PyTorch backend: %TORCH_BACKEND%

:run_uv_setup
if /I "%BUNDLE_ROOT_NORM%"=="%APP_ROOT_NORM%" goto resolve_uv
if exist "%BUNDLE_ROOT_NORM%\\app" xcopy "%BUNDLE_ROOT_NORM%\\app" "%APP_ROOT_NORM%\\app\\" /E /I /Y /Q >nul
if exist "%BUNDLE_ROOT_NORM%\\resources" xcopy "%BUNDLE_ROOT_NORM%\\resources" "%APP_ROOT_NORM%\\resources\\" /E /I /Y /Q >nul
if not exist "%BUNDLE_ROOT_NORM%\\bin\\uv.exe" goto resolve_uv
if not exist "%APP_ROOT_NORM%\\bin" mkdir "%APP_ROOT_NORM%\\bin"
copy /Y "%BUNDLE_ROOT_NORM%\\bin\\uv.exe" "%APP_ROOT_NORM%\\bin\\uv.exe" >nul

:resolve_uv
set "UV_BIN=%APP_ROOT_NORM%\\bin\\uv.exe"
if exist "%UV_BIN%" goto uv_ready
if /I not "%BUNDLE_ROOT_NORM%"=="%APP_ROOT_NORM%" goto uv_check_path
set "UV_BIN=%BUNDLE_ROOT_NORM%\\bin\\uv.exe"
if exist "%UV_BIN%" goto uv_ready
:uv_check_path
for /f "delims=" %%I in ('where uv.exe 2^>nul') do (
    if not exist "%UV_BIN%" set "UV_BIN=%%I"
)
if exist "%UV_BIN%" goto uv_ready

echo [StepCOVNet] Bundled uv.exe not found. Downloading uv {uv_ver}...
if not exist "%APP_ROOT_NORM%\\bin" mkdir "%APP_ROOT_NORM%\\bin"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; " ^
  "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; " ^
  "$binDir=Join-Path $env:APP_ROOT_NORM 'bin'; " ^
  "$zip=Join-Path ([System.IO.Path]::GetTempPath()) ('stepcovnet-uv-' + [guid]::NewGuid().ToString('N') + '.zip'); " ^
  "try {{ " ^
  "Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/download/{uv_ver}/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip; " ^
  "{ps_hash_check}" ^
  "Expand-Archive -Path $zip -DestinationPath $binDir -Force " ^
  "}} finally {{ Remove-Item -Path $zip -Force -ErrorAction SilentlyContinue }}"
if errorlevel 1 (
    echo [StepCOVNet] Failed to download uv. Check your internet connection and retry.
    pause
    exit /b 1
)
set "UV_BIN=%APP_ROOT_NORM%\\bin\\uv.exe"
if not exist "%UV_BIN%" (
    echo [StepCOVNet] uv.exe was not found after extraction.
    pause
    exit /b 1
)

:uv_ready
set "REQ_PATH=%APP_ROOT_NORM%\\app\\requirements-desktop.txt"
if not exist "%REQ_PATH%" set "REQ_PATH=%BUNDLE_ROOT_NORM%\\app\\requirements-desktop.txt"
set "ONLINE_REQ_PATH=%APP_ROOT_NORM%\\app\\requirements-desktop-online.txt"
if not exist "%ONLINE_REQ_PATH%" set "ONLINE_REQ_PATH=%BUNDLE_ROOT_NORM%\\app\\requirements-desktop-online.txt"
set "USE_ONLINE_REQ=0"
if /I "%TORCH_BACKEND%"=="online" if exist "%ONLINE_REQ_PATH%" set "USE_ONLINE_REQ=1"
set "WHEEL_PATH=%APP_ROOT_NORM%\\app\\{wheel}"
if not exist "%WHEEL_PATH%" set "WHEEL_PATH=%BUNDLE_ROOT_NORM%\\app\\{wheel}"

if /I "%UPDATE_MODE%"=="wheel" goto fast_wheel_update
if /I "%UPDATE_MODE%"=="deps" goto fast_deps_update
goto full_uv_setup

:fast_wheel_update
"%UV_BIN%" pip install --python "%VENV_PY%" --no-deps --force-reinstall "%WHEEL_PATH%"
if errorlevel 1 (
    echo [StepCOVNet] Fast update failed; rebuilding local environment...
    goto full_uv_setup
)
goto setup_finish

:fast_deps_update
if "%USE_ONLINE_REQ%"=="1" (
    "%UV_BIN%" pip install --python "%VENV_PY%" -r "%ONLINE_REQ_PATH%"
) else (
    "%UV_BIN%" pip install --python "%VENV_PY%" --torch-backend "%TORCH_BACKEND%" -r "%REQ_PATH%"
)
if errorlevel 1 (
    echo [StepCOVNet] Incremental package update failed; rebuilding local environment...
    goto full_uv_setup
)
"%UV_BIN%" pip install --python "%VENV_PY%" --no-deps --force-reinstall "%WHEEL_PATH%"
if errorlevel 1 (
    echo [StepCOVNet] Fast update failed; rebuilding local environment...
    goto full_uv_setup
)
goto setup_finish

:full_uv_setup
echo [1/4] Installing isolated Python {py_ver}...
"%UV_BIN%" python install {py_ver}
if errorlevel 1 goto setup_error

echo [2/4] Creating local virtual environment (.venv)...
"%UV_BIN%" venv "%APP_ROOT_NORM%\\.venv" --python {py_ver} --clear
if errorlevel 1 goto setup_error

if "%USE_ONLINE_REQ%"=="1" (
    echo [3/4] Installing lightweight Online desktop shell...
    "%UV_BIN%" pip install --python "%VENV_PY%" -r "%ONLINE_REQ_PATH%"
) else (
    echo [3/4] Installing PyTorch ^(%TORCH_BACKEND%^) and desktop inference packages...
    "%UV_BIN%" pip install --python "%VENV_PY%" --torch-backend "%TORCH_BACKEND%" -r "%REQ_PATH%"
)
if errorlevel 1 goto setup_error

echo [4/4] Installing StepCOVNet package...
"%UV_BIN%" pip install --python "%VENV_PY%" --no-deps --force-reinstall "%WHEEL_PATH%"
if errorlevel 1 goto setup_error

:setup_finish
> "%STAMP_FILE%" echo %EXPECTED_STAMP%
if exist "%APP_ROOT_NORM%\\cache\\uv_cache" rmdir /S /Q "%APP_ROOT_NORM%\\cache\\uv_cache" >nul 2>&1
echo.
echo [StepCOVNet] Ready! Launching StepCOVNet...

:launch_app
if not "%CONSOLE_MODE%"=="1" goto launch_gui
"%VENV_PY%" -m stepcovnet.desktop.launch --app-root "%APP_ROOT%" %EXTRA_ARGS%
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%

:launch_gui
if /I not "%BUNDLE_ROOT_NORM%"=="%APP_ROOT_NORM%" goto launch_gui_ps
if exist "%BUNDLE_ROOT_NORM%\\StepCOVNet.exe" (
    start "" "%BUNDLE_ROOT_NORM%\\StepCOVNet.exe" %EXTRA_ARGS%
    exit /b 0
)
if exist "%APP_ROOT_NORM%\\StepCOVNet.exe" (
    start "" "%APP_ROOT_NORM%\\StepCOVNet.exe" %EXTRA_ARGS%
    exit /b 0
)

:launch_gui_ps

powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -Command ^
  "$root=$env:APP_ROOT_NORM; $extra=$env:EXTRA_ARGS; " ^
  "$py=Join-Path $root '.venv\\Scripts\\python.exe'; " ^
  "$psi=New-Object System.Diagnostics.ProcessStartInfo; " ^
  "$psi.WorkingDirectory=$root; $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true; " ^
  "$psi.FileName=$py; $psi.Arguments=('-m stepcovnet.desktop.launch --app-root \"' + $root + '\\.\" ' + $extra).Trim(); " ^
  "[void][System.Diagnostics.Process]::Start($psi)"
exit /b 0

:setup_error
set "SETUP_RC=%ERRORLEVEL%"
echo.
echo [StepCOVNet] Setup failed (exit code %SETUP_RC%).
echo Tip: Retry with "Launch StepCOVNet.bat --cpu" to force CPU PyTorch.
pause
exit /b %SETUP_RC%
"""


def render_windows_cli_wrapper() -> str:
    """Render ``StepCOVNet CLI.bat`` for Windows portable bundles.

    Returns:
        Windows batch CLI wrapper script text (LF; convert to CRLF when writing).
    """
    return """@echo off
setlocal EnableExtensions

set "APP_ROOT=%~dp0"
if not "%APP_ROOT:~3%"=="" if "%APP_ROOT:~-1%"=="\\" set "APP_ROOT=%APP_ROOT:~0,-1%"
set "APP_ROOT_NORM=%APP_ROOT%"
if "%APP_ROOT_NORM:~-1%"=="\\" set "APP_ROOT_NORM=%APP_ROOT_NORM:~0,-1%"

set "STEPCOVNET_APP_ROOT=%APP_ROOT%"
set "STEPCOVNET_CACHE_DIR=%APP_ROOT_NORM%\\cache"
set "STEPCOVNET_MODELS_BASE_DIR=%APP_ROOT%"
set "STEPCOVNET_PRESETS_DIR=%APP_ROOT_NORM%\\app\\configs\\generation"
set "HF_HOME=%APP_ROOT_NORM%\\cache\\hf_cache"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "TORCH_HOME=%APP_ROOT_NORM%\\cache\\torch_cache"
set "STEPCOVNET_MERT_CACHE_DIR=%APP_ROOT_NORM%\\cache\\mert_cache"

set "CLI_EXE=%APP_ROOT_NORM%\\.venv\\Scripts\\stepcovnet-generate.exe"
if not exist "%CLI_EXE%" (
    echo [StepCOVNet] Environment not initialized yet. Run "Launch StepCOVNet.bat --no-gui" first.
    exit /b 1
)

"%CLI_EXE%" %*
exit /b %ERRORLEVEL%
"""


def render_posix_launcher(
    *,
    platform_id: str,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    uv_version: str,
    default_preset: str,
    uv_archive_sha256: str = "",
) -> str:
    """Render ``Launch StepCOVNet.command`` (macOS) or ``launch-stepcovnet.sh`` (Linux).

    Compatible with macOS Bash 3.2 under ``set -euo pipefail`` (safe empty array
    expansion ``${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}``), symlinked launchers,
    and exported ``CDPATH``.

    Args:
        platform_id: Target POSIX platform (``"macos-arm64"`` or ``"linux-x64"``).
        wheel_filename: Filename of the bundled StepCOVNet ``.whl`` under ``app/``.
        python_version: Python minor version installed via ``uv`` (e.g. ``"3.13"``).
        stamp_id: Deterministic bundle version + wheel digest stamp string.
        uv_version: Pinned ``uv`` release version used if ``bin/uv`` is fetched.
        default_preset: Default generation preset label shown in setup logs.
        uv_archive_sha256: Optional 64-char hex SHA-256 of the POSIX ``uv`` tarball.

    Returns:
        POSIX bash launcher script text.
    """
    wheel = validate_template_token(wheel_filename, field_name="wheel_filename")
    py_ver = validate_template_token(python_version, field_name="python_version")
    stamp = validate_template_token(stamp_id, field_name="stamp_id")
    expected_req = extract_stamp_req_hash(stamp)
    uv_ver = validate_template_token(uv_version, field_name="uv_version")
    preset = validate_template_token(default_preset, field_name="default_preset")
    uv_sha = _validate_optional_sha256(uv_archive_sha256)

    uv_asset = (
        "uv-aarch64-apple-darwin.tar.gz"
        if platform_id == "macos-arm64"
        else "uv-x86_64-unknown-linux-gnu.tar.gz"
    )
    offline_default_backend = "auto" if platform_id == "macos-arm64" else "cpu"
    default_torch_backend = "online"
    gpu_hint = (
        "Lightweight Online shell by default; opt in to Offline Apple Silicon (MPS) anytime inside Models"
        if platform_id == "macos-arm64"
        else "Lightweight Online shell by default; opt in to Offline CPU / NVIDIA CUDA anytime inside Models"
    )
    sha_verify_block = ""
    if uv_sha:
        sha_verify_block = (
            f'        expected_sha="{uv_sha}"\n'
            "        if command -v sha256sum >/dev/null 2>&1; then\n"
            '            actual_sha="$(sha256sum "$tmp_tar" | awk \'{print $1}\')"\n'
            "        else\n"
            '            actual_sha="$(shasum -a 256 "$tmp_tar" | awk \'{print $1}\')"\n'
            "        fi\n"
            '        if [[ "$actual_sha" != "$expected_sha" ]]; then\n'
            '            echo "[StepCOVNet] uv archive SHA-256 mismatch: expected $expected_sha, got $actual_sha" >&2\n'
            "            exit 1\n"
            "        fi\n"
        )

    return f"""#!/usr/bin/env bash
set -euo pipefail

_resolve_script_dir() {{
    local src="${{BASH_SOURCE[0]}}"
    while [[ -L "$src" ]]; do
        local dir
        dir="$(CDPATH= cd -P "$(dirname "$src")" && pwd)"
        src="$(readlink "$src")"
        [[ "$src" != /* ]] && src="$dir/$src"
    done
    CDPATH= cd -P "$(dirname "$src")" && pwd
}}

APP_ROOT="$(_resolve_script_dir)"

# Keep every Python, uv, Hugging Face, Torch, and StepCOVNet file inside this folder
export STEPCOVNET_APP_ROOT="$APP_ROOT"
export STEPCOVNET_CACHE_DIR="$APP_ROOT/cache"
export STEPCOVNET_MODELS_BASE_DIR="$APP_ROOT"
export STEPCOVNET_PRESETS_DIR="$APP_ROOT/app/configs/generation"
export HF_HOME="$APP_ROOT/cache/hf_cache"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export TORCH_HOME="$APP_ROOT/cache/torch_cache"
export STEPCOVNET_MERT_CACHE_DIR="$APP_ROOT/cache/mert_cache"
export UV_PYTHON_INSTALL_DIR="$APP_ROOT/python"
export UV_CACHE_DIR="$APP_ROOT/cache/uv_cache"

TORCH_BACKEND="${{STEPCOVNET_TORCH_BACKEND:-}}"
EXPLICIT_BACKEND=0
OFFLINE_REQUESTED=0
if [[ -n "$TORCH_BACKEND" ]]; then
    EXPLICIT_BACKEND=1
else
    TORCH_BACKEND="{default_torch_backend}"
fi
FORCE_REINSTALL=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --online)
            TORCH_BACKEND="online"
            EXPLICIT_BACKEND=1
            OFFLINE_REQUESTED=0
            shift
            ;;
        --offline)
            TORCH_BACKEND="{offline_default_backend}"
            EXPLICIT_BACKEND=1
            OFFLINE_REQUESTED=1
            shift
            ;;
        --cpu)
            TORCH_BACKEND="cpu"
            EXPLICIT_BACKEND=1
            OFFLINE_REQUESTED=0
            shift
            ;;
        --gpu)
            TORCH_BACKEND="auto"
            EXPLICIT_BACKEND=1
            OFFLINE_REQUESTED=0
            shift
            ;;
        --reinstall)
            FORCE_REINSTALL=1
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

UV_BIN="$APP_ROOT/bin/uv"
if [[ ! -x "$UV_BIN" ]]; then
    if command -v uv >/dev/null 2>&1; then
        UV_BIN="$(command -v uv)"
    else
        echo "[StepCOVNet] Bundled uv not found. Downloading uv {uv_ver}..."
        mkdir -p "$APP_ROOT/bin"
        tmp_tar="$(mktemp)"
        trap 'rm -f "$tmp_tar"' EXIT
        curl -fsSL "https://github.com/astral-sh/uv/releases/download/{uv_ver}/{uv_asset}" -o "$tmp_tar"
{sha_verify_block}        tar -xzf "$tmp_tar" -C "$APP_ROOT/bin" --strip-components=1
        chmod +x "$APP_ROOT/bin/uv"
        UV_BIN="$APP_ROOT/bin/uv"
    fi
fi

STAMP_FILE="$APP_ROOT/.venv/.stepcovnet-stamp"
VENV_PY="$APP_ROOT/.venv/bin/python"
CURRENT_STAMP=""
if [[ -f "$STAMP_FILE" ]]; then
    CURRENT_STAMP="$(cat "$STAMP_FILE" || true)"
fi
OLD_PY=""
OLD_REQ=""
OLD_BACKEND=""
STAMP_RE='^.+_py([0-9.]+)_[A-Za-z0-9]+_([A-Za-z0-9]+)_([A-Za-z0-9._+-]+)$'
if [[ "$CURRENT_STAMP" =~ $STAMP_RE ]]; then
    OLD_PY="${{BASH_REMATCH[1]}}"
    OLD_REQ="${{BASH_REMATCH[2]}}"
    OLD_BACKEND="${{BASH_REMATCH[3]}}"
elif [[ "$CURRENT_STAMP" == "{stamp}_"* ]]; then
    SAVED_BACKEND="${{CURRENT_STAMP#{stamp}_}}"
    if [[ "$SAVED_BACKEND" =~ ^[A-Za-z0-9._+-]+$ ]]; then
        OLD_BACKEND="$SAVED_BACKEND"
    fi
fi
if [[ "$OFFLINE_REQUESTED" == "1" && "$FORCE_REINSTALL" == "0" && -n "$OLD_BACKEND" && "$OLD_BACKEND" != "online" ]]; then
    TORCH_BACKEND="$OLD_BACKEND"
elif [[ "$EXPLICIT_BACKEND" == "0" && "$FORCE_REINSTALL" == "0" && -n "$OLD_BACKEND" ]]; then
    TORCH_BACKEND="$OLD_BACKEND"
fi
EXPECTED_STAMP="{stamp}_${{TORCH_BACKEND}}"
EXPECTED_REQ="{expected_req}"
NEED_SETUP=0

if [[ "$FORCE_REINSTALL" == "1" || ! -x "$VENV_PY" || ! -f "$STAMP_FILE" ]]; then
    NEED_SETUP=1
elif [[ "$CURRENT_STAMP" != "$EXPECTED_STAMP" ]]; then
    NEED_SETUP=1
fi

if [[ "$NEED_SETUP" == "1" ]]; then
    _install_reqs() {{
        if [[ "$TORCH_BACKEND" == "online" && -f "$APP_ROOT/app/requirements-desktop-online.txt" ]]; then
            "$UV_BIN" pip install --python "$VENV_PY" -r "$APP_ROOT/app/requirements-desktop-online.txt"
        else
            "$UV_BIN" pip install --python "$VENV_PY" --torch-backend "$TORCH_BACKEND" -r "$APP_ROOT/app/requirements-desktop.txt"
        fi
    }}
    UPDATED_IN_PLACE=0
    if [[ "$FORCE_REINSTALL" == "0" && -x "$VENV_PY" && "$OLD_PY" == "{py_ver}" && "$OLD_BACKEND" == "online" && "$TORCH_BACKEND" != "online" ]]; then
        echo "[StepCOVNet] Installing Offline AI engine ($TORCH_BACKEND) into existing Python {py_ver} runtime..."
        if _install_reqs && \
           "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$APP_ROOT/app/{wheel}"; then
            UPDATED_IN_PLACE=1
        else
            echo "[StepCOVNet] Incremental offline upgrade failed; rebuilding local environment..."
        fi
    elif [[ "$FORCE_REINSTALL" == "0" && -x "$VENV_PY" && "$OLD_PY" == "{py_ver}" && "$OLD_BACKEND" == "$TORCH_BACKEND" ]]; then
        if [[ -n "$EXPECTED_REQ" && "$OLD_REQ" == "$EXPECTED_REQ" ]]; then
            echo "[StepCOVNet] Applying app update (keeping existing Python {py_ver} and $TORCH_BACKEND runtime)..."
            if "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$APP_ROOT/app/{wheel}"; then
                UPDATED_IN_PLACE=1
            else
                echo "[StepCOVNet] Fast update failed; rebuilding local environment..."
            fi
        else
            echo "[StepCOVNet] Updating packages (keeping existing Python {py_ver} and $TORCH_BACKEND runtime)..."
            if _install_reqs && \
               "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$APP_ROOT/app/{wheel}"; then
                UPDATED_IN_PLACE=1
            else
                echo "[StepCOVNet] Incremental update failed; rebuilding local environment..."
            fi
        fi
    fi

    if [[ "$UPDATED_IN_PLACE" == "0" ]]; then
        echo ""
        echo "============================================================================"
        echo "  StepCOVNet Portable Setup (one-time per machine)"
        echo "  - Installs isolated Python {py_ver} inside this folder"
        echo "  - {gpu_hint}"
        echo "  - Default desktop preset: {preset}"
        echo "  - Future app updates apply in seconds without re-downloading dependencies"
        echo "============================================================================"
        echo ""

        echo "[1/4] Installing isolated Python {py_ver}..."
        "$UV_BIN" python install {py_ver}

        echo "[2/4] Creating local virtual environment (.venv)..."
        "$UV_BIN" venv "$APP_ROOT/.venv" --python {py_ver} --clear

        echo "[3/4] Installing desktop packages (${{TORCH_BACKEND}})..."
        _install_reqs

        echo "[4/4] Installing StepCOVNet package..."
        "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$APP_ROOT/app/{wheel}"
    fi

    printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
    rm -rf "$APP_ROOT/cache/uv_cache"
    echo ""
    echo "[StepCOVNet] Ready! Launching StepCOVNet..."
fi

exec "$VENV_PY" -m stepcovnet.desktop.launch --app-root "$APP_ROOT" ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}
"""


def render_posix_cli_wrapper() -> str:
    """Render ``stepcovnet-cli.sh`` for macOS/Linux portable bundles.

    Returns:
        POSIX bash CLI wrapper script text.
    """
    return """#!/usr/bin/env bash
set -euo pipefail

_resolve_script_dir() {
    local src="${BASH_SOURCE[0]}"
    while [[ -L "$src" ]]; do
        local dir
        dir="$(CDPATH= cd -P "$(dirname "$src")" && pwd)"
        src="$(readlink "$src")"
        [[ "$src" != /* ]] && src="$dir/$src"
    done
    CDPATH= cd -P "$(dirname "$src")" && pwd
}

APP_ROOT="$(_resolve_script_dir)"

export STEPCOVNET_APP_ROOT="$APP_ROOT"
export STEPCOVNET_CACHE_DIR="$APP_ROOT/cache"
export STEPCOVNET_MODELS_BASE_DIR="$APP_ROOT"
export STEPCOVNET_PRESETS_DIR="$APP_ROOT/app/configs/generation"
export HF_HOME="$APP_ROOT/cache/hf_cache"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export TORCH_HOME="$APP_ROOT/cache/torch_cache"
export STEPCOVNET_MERT_CACHE_DIR="$APP_ROOT/cache/mert_cache"

CLI_BIN="$APP_ROOT/.venv/bin/stepcovnet-generate"
if [[ ! -x "$CLI_BIN" ]]; then
    echo "[StepCOVNet] Environment not initialized yet. Run the launcher with --no-gui first." >&2
    exit 1
fi

exec "$CLI_BIN" "$@"
"""


def render_portable_readme(
    *,
    version: str,
    platform_id: str,
    python_version: str,
    default_preset: str,
) -> str:
    """Render concise end-user ``README-PORTABLE.txt`` for the portable folder.

    Args:
        version: StepCOVNet version string.
        platform_id: Target platform identifier.
        python_version: Python minor version bootstrapped by ``uv``.
        default_preset: Default generation preset name.

    Returns:
        Plain-text README content.
    """
    if platform_id == "windows-x64":
        launcher_cmd = "Launch StepCOVNet.bat"
        cli_cmd = "StepCOVNet CLI.bat"
        gpu_line = (
            "Installs lightweight CPU PyTorch (~180 MB) by default; opt in to "
            "NVIDIA CUDA GPU acceleration during setup, in Models, or via --gpu."
        )
        platform_note = ""
    elif platform_id == "macos-arm64":
        launcher_cmd = "Launch StepCOVNet.command"
        cli_cmd = "./stepcovnet-cli.sh"
        gpu_line = (
            "Automatically uses Apple Silicon Metal (MPS) acceleration when "
            "available, or CPU otherwise."
        )
        platform_note = (
            "\nmacOS Gatekeeper Note\n"
            "---------------------\n"
            "If macOS blocks an unsigned downloaded archive, remove the quarantine\n"
            "attribute once from Terminal inside this folder:\n"
            "    xattr -dr com.apple.quarantine .\n"
        )
    else:
        launcher_cmd = "./launch-stepcovnet.sh"
        cli_cmd = "./stepcovnet-cli.sh"
        gpu_line = (
            "Installs lightweight CPU PyTorch (~180 MB) by default; pass --gpu "
            "or opt in under Models for NVIDIA CUDA / ROCm GPU acceleration."
        )
        platform_note = ""

    return f"""StepCOVNet Portable {version} ({platform_id})
====================================================================

Quick Start
-----------
1. Extract this folder somewhere writable.
2. Run `{launcher_cmd}`.
   - First launch installs isolated Python {python_version} + CPU PyTorch inside this folder.
   - {gpu_line}
   - Subsequent launches start offline.

Options
-------
- Status:         `{launcher_cmd} --check`
- Enable GPU:     `{launcher_cmd} --gpu`
- Force CPU:      `{launcher_cmd} --cpu`
- Reinstall:      `{launcher_cmd} --reinstall`
- Sync `{default_preset}`:   `{launcher_cmd} --download-preset --weights-base-url <https://...>`
- CLI:            `{cli_cmd} --audio_path song.mp3 --output_dir out --all_difficulties`
{platform_note}
Exports
-------
Copy exported song folders into your StepMania `Songs/` directory.

Uninstall
---------
Move or delete this folder.
"""


def build_platform_launchers(
    *,
    platform_id: str,
    version: str,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    uv_version: str,
    default_preset: str,
    uv_archive_sha256: str = "",
    release_channel: str = "stable",
) -> list[LauncherFile]:
    """Generate all platform launcher scripts and README for ``platform_id``.

    Args:
        platform_id: Target platform (``"windows-x64"``, ``"macos-arm64"``, or
            ``"linux-x64"``).
        version: StepCOVNet version string.
        wheel_filename: Bundled ``.whl`` filename under ``app/``.
        python_version: Python minor version installed by ``uv``.
        stamp_id: Deterministic bundle stamp prefix.
        uv_version: Pinned ``uv`` version for fallback download.
        default_preset: Default generation preset name.
        uv_archive_sha256: Optional 64-char hex SHA-256 for fallback ``uv`` download.

    Returns:
        Ordered list of :class:`LauncherFile` descriptors to write into the bundle.

    Raises:
        ValueError: If ``platform_id`` is unsupported or any token is unsafe.
    """
    if platform_id not in SUPPORTED_PLATFORMS:
        raise ValueError(
            f"Unsupported platform {platform_id!r}; expected one of {SUPPORTED_PLATFORMS}."
        )
    safe_ver = validate_template_token(version, field_name="version")
    readme = LauncherFile(
        rel_path="README-PORTABLE.txt",
        content=render_portable_readme(
            version=safe_ver,
            platform_id=platform_id,
            python_version=validate_template_token(
                python_version, field_name="python_version"
            ),
            default_preset=validate_template_token(
                default_preset, field_name="default_preset"
            ),
        ),
        executable=False,
        crlf=platform_id == "windows-x64",
    )
    if platform_id == "windows-x64":
        return [
            LauncherFile(
                rel_path="Launch StepCOVNet.bat",
                content=render_windows_launcher(
                    wheel_filename=wheel_filename,
                    python_version=python_version,
                    stamp_id=stamp_id,
                    uv_version=uv_version,
                    default_preset=default_preset,
                    uv_archive_sha256=uv_archive_sha256,
                ),
                executable=False,
                crlf=True,
            ),
            LauncherFile(
                rel_path="StepCOVNet CLI.bat",
                content=render_windows_cli_wrapper(),
                executable=False,
                crlf=True,
            ),
            LauncherFile(
                rel_path="app/first_run_setup.ps1",
                content=render_windows_first_run_gui_ps1(
                    wheel_filename=wheel_filename,
                    python_version=python_version,
                    stamp_id=stamp_id,
                    uv_version=uv_version,
                    uv_archive_sha256=uv_archive_sha256,
                    release_channel=release_channel,
                ),
                executable=False,
                crlf=True,
            ),
            readme,
        ]

    launcher_name = (
        "Launch StepCOVNet.command"
        if platform_id == "macos-arm64"
        else "launch-stepcovnet.sh"
    )
    return [
        LauncherFile(
            rel_path=launcher_name,
            content=render_posix_launcher(
                platform_id=platform_id,
                wheel_filename=wheel_filename,
                python_version=python_version,
                stamp_id=stamp_id,
                uv_version=uv_version,
                default_preset=default_preset,
                uv_archive_sha256=uv_archive_sha256,
            ),
            executable=True,
            crlf=False,
        ),
        LauncherFile(
            rel_path="stepcovnet-cli.sh",
            content=render_posix_cli_wrapper(),
            executable=True,
            crlf=False,
        ),
        readme,
    ]


__all__ = [
    "LauncherFile",
    "SUPPORTED_PLATFORMS",
    "build_platform_launchers",
    "extract_stamp_req_hash",
    "normalize_release_channel",
    "render_portable_readme",
    "render_posix_cli_wrapper",
    "render_posix_launcher",
    "render_windows_cli_wrapper",
    "render_windows_first_run_gui_ps1",
    "render_windows_launcher",
    "resolve_app_display_name",
    "validate_template_token",
]
