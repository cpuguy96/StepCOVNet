"""Windows first-run WinForms setup worker, async polling, and full PS1 renderer."""

from __future__ import annotations

from tools.release import (
    portable_templates_common,
    portable_templates_windows_gui_ui,
)


def render_windows_first_run_gui_worker(
    *,
    wheel_filename: str,
    release_channel: str = "stable",
) -> str:
    """Render the bundle-sync, ``uv`` runner, and WinForms event loop of ``first_run_setup.ps1``.

    Args:
        wheel_filename: Filename of the bundled StepCOVNet ``.whl`` under ``app/``.
        release_channel: Release channel token (``"stable"`` or ``"nightly"``).

    Returns:
        PowerShell script suffix implementing setup execution and UI event handlers.

    Raises:
        ValueError: If ``wheel_filename`` contains unsafe characters.
    """
    wheel = portable_templates_common.validate_template_token(
        wheel_filename, field_name="wheel_filename"
    )
    app_name = portable_templates_common.resolve_app_display_name(release_channel)

    return f"""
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
        release_channel: Release channel token (``"stable"`` or ``"nightly"``).

    Returns:
        PowerShell 5.1+ script source text (LF; convert to CRLF when writing).

    Raises:
        ValueError: If any token contains unsafe characters or ``uv_archive_sha256``
            is not empty or a 64-character hex digest.
    """
    return portable_templates_windows_gui_ui.render_windows_first_run_gui_ui(
        wheel_filename=wheel_filename,
        python_version=python_version,
        stamp_id=stamp_id,
        uv_version=uv_version,
        uv_archive_sha256=uv_archive_sha256,
        release_channel=release_channel,
    ) + render_windows_first_run_gui_worker(
        wheel_filename=wheel_filename,
        release_channel=release_channel,
    )


__all__ = [
    "render_windows_first_run_gui_ps1",
    "render_windows_first_run_gui_worker",
]
