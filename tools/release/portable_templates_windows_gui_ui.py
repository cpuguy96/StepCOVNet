"""Windows first-run WinForms setup UI template fragment."""

from __future__ import annotations

from tools.release import portable_templates_common


def render_windows_first_run_gui_ui(
    *,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    uv_version: str,
    uv_archive_sha256: str = "",
    release_channel: str = "stable",
) -> str:
    """Render the header, environment setup, and WinForms UI section of ``first_run_setup.ps1``.

    Args:
        wheel_filename: Filename of the bundled StepCOVNet ``.whl`` under ``app/``.
        python_version: Python minor version installed via ``uv`` (e.g. ``"3.13"``).
        stamp_id: Deterministic bundle version + wheel digest stamp string.
        uv_version: Pinned ``uv`` release version used if ``bin\\uv.exe`` is fetched.
        uv_archive_sha256: Optional 64-char hex SHA-256 of the Windows ``uv`` zip.
        release_channel: Release channel token (``"stable"`` or ``"nightly"``).

    Returns:
        PowerShell script prefix defining setup parameters, state, and UI controls.

    Raises:
        ValueError: If any token contains unsafe characters or ``uv_archive_sha256``
            is not empty or a 64-character hex digest.
    """
    wheel = portable_templates_common.validate_template_token(
        wheel_filename, field_name="wheel_filename"
    )
    py_ver = portable_templates_common.validate_template_token(
        python_version, field_name="python_version"
    )
    stamp = portable_templates_common.validate_template_token(
        stamp_id, field_name="stamp_id"
    )
    expected_req = portable_templates_common.extract_stamp_req_hash(stamp)
    uv_ver = portable_templates_common.validate_template_token(
        uv_version, field_name="uv_version"
    )
    uv_sha = portable_templates_common.validate_optional_sha256(uv_archive_sha256)
    app_name = portable_templates_common.resolve_app_display_name(release_channel)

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
"""


__all__ = ["render_windows_first_run_gui_ui"]
