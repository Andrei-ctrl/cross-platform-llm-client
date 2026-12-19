#Requires -Version 5.1
<#
.SYNOPSIS
  Probe Tailscale mobile RPC workers: TCP + llama-cli --list-devices.
.DESCRIPTION
  Repeated probes for Galaxy S23, iPhone 15, Galaxy S10, and optional PC server.
  Optional adb diagnostics when a device serial is connected (USB debugging).
.EXAMPLE
  .\tools\check_mobile_rpc.ps1
.EXAMPLE
  .\tools\check_mobile_rpc.ps1 -Rounds 5 -AdbSerial RF8M64FQX9T
#>
param(
    [string] $LlamaCli = "C:\Users\andru\llama-b13501-win-cuda\llama-cli.exe",
    [string] $Adb = "",
    [string] $AdbSerial = "",
    [int] $Rounds = 3,
    [int] $ListDevicesTimeoutSec = 45,
    [switch] $JointListDevices,
    [string] $ReportPath = "D:\models\diagnostics\mobile_rpc_probe_{0}.txt" -f (Get-Date -Format "yyyyMMdd-HHmmss")
)

$ErrorActionPreference = "Continue"

$Workers = @(
    @{ Label = "Galaxy S23";    Host = "100.87.95.74";    Port = 50052 }
    @{ Label = "iPhone 15";     Host = "100.94.144.119"; Port = 50052 }
    @{ Label = "Galaxy S10";    Host = "100.64.110.84";  Port = 50052 }
    @{ Label = "andruserver";   Host = "100.119.147.60"; Port = 50053 }
)

function Resolve-AdbPath {
    if ($Adb -and (Test-Path -LiteralPath $Adb)) { return $Adb }
    $candidates = @(
        "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe",
        "C:\Android\platform-tools\adb.exe",
        "D:\Android\Sdk\platform-tools\adb.exe"
    )
    foreach ($p in $candidates) {
        if (Test-Path -LiteralPath $p) { return $p }
    }
    return $null
}

function Write-Log([string] $Line) {
    Write-Host $Line
    Add-Content -LiteralPath $ReportPath -Value $Line -Encoding utf8
}

function Invoke-ListDevicesTimed([string] $Endpoint, [int] $TimeoutSec) {
    $job = Start-Job -ScriptBlock {
        param($Cli, $Ep)
        & $Cli --rpc $Ep --list-devices 2>&1 | ForEach-Object { $_.ToString() }
    } -ArgumentList $LlamaCli, $Endpoint
    $finished = Wait-Job -Job $job -Timeout $TimeoutSec
    if (-not $finished) {
        Stop-Job -Job $job -Force -ErrorAction SilentlyContinue
        Remove-Job -Job $job -Force -ErrorAction SilentlyContinue
        return @("TIMEOUT: --list-devices exceeded ${TimeoutSec}s (RPC wedged or unreachable)")
    }
    $out = @(Receive-Job -Job $job)
    Remove-Job -Job $job -Force -ErrorAction SilentlyContinue
    if (-not $out) { return @() }
    return $out
}

$reportDir = Split-Path -Parent $ReportPath
if ($reportDir -and -not (Test-Path -LiteralPath $reportDir)) {
    New-Item -ItemType Directory -Path $reportDir -Force | Out-Null
}

Write-Log ("# mobile RPC probe {0} (local)" -f (Get-Date -Format "o"))

if (-not (Test-Path -LiteralPath $LlamaCli)) {
    Write-Log "ERROR: llama-cli not found: $LlamaCli"
    exit 2
}

try {
    $ver = & $LlamaCli --version 2>&1 | ForEach-Object { $_.ToString() }
    Write-Log ("llama-cli: {0}" -f ($ver -join " "))
} catch {
    Write-Log "WARN: could not read llama-cli --version: $_"
}

Write-Log ""
Write-Log "## TCP probes"
for ($r = 1; $r -le $Rounds; $r++) {
    Write-Log ("### round {0}" -f $r)
    foreach ($w in $Workers) {
        $tcp = Test-NetConnection -ComputerName $w.Host -Port $w.Port -WarningAction SilentlyContinue
        Write-Log ("{0} {1}:{2} Tcp={3}" -f $w.Label, $w.Host, $w.Port, $tcp.TcpTestSucceeded)
        Start-Sleep -Milliseconds 400
    }
}

Write-Log ""
Write-Log "## --list-devices (per endpoint)"
$live = @()
foreach ($w in $Workers) {
    $ep = "{0}:{1}" -f $w.Host, $w.Port
    Write-Log ("### {0} ({1})" -f $w.Label, $ep)
  foreach ($attempt in 1..$Rounds) {
        $lines = @()
        try {
            $tcpOk = (Test-NetConnection -ComputerName $w.Host -Port $w.Port -WarningAction SilentlyContinue).TcpTestSucceeded
            if (-not $tcpOk) {
                $lines = @("SKIP: TCP closed to $ep (no llama-cli probe)")
            } else {
                $lines = Invoke-ListDevicesTimed -Endpoint $ep -TimeoutSec $ListDevicesTimeoutSec
            }
        } catch {
            $lines = @("EXCEPTION: $_")
        }
        $text = $lines -join "`n"
        $ok = $text -match "Available devices"
        if ($ok) { $live += $ep }
        Write-Log ("attempt {0}: ok={1}" -f $attempt, $ok)
        foreach ($line in $lines) { Write-Log $line }
        Start-Sleep -Milliseconds 600
    }
}

if ($JointListDevices) {
    $joint = ($Workers | ForEach-Object { "{0}:{1}" -f $_.Host, $_.Port }) -join ","
    Write-Log ""
    Write-Log "## --list-devices (joint)"
    Write-Log ("rpc={0}" -f $joint)
    try {
        $lines = Invoke-ListDevicesTimed -Endpoint $joint -TimeoutSec ([math]::Max($ListDevicesTimeoutSec, 90))
        foreach ($line in $lines) { Write-Log $line }
    } catch {
        Write-Log ("JOINT EXCEPTION: {0}" -f $_)
    }
}

$adbPath = Resolve-AdbPath
if ($adbPath) {
    Write-Log ""
    Write-Log "## adb"
    Write-Log ("adb={0}" -f $adbPath)
    $adbArgs = @("devices", "-l")
    if ($AdbSerial) { $adbArgs = @("-s", $AdbSerial) + $adbArgs }
    & $adbPath @adbArgs 2>&1 | ForEach-Object { Write-Log $_.ToString() }

    $serials = @()
    if ($AdbSerial) {
        $serials = @($AdbSerial)
    } else {
        $serials = (& $adbPath devices) |
            Where-Object { $_ -match "`tdevice$" } |
            ForEach-Object { ($_ -split "`t")[0] }
    }

    foreach ($s in $serials) {
        Write-Log ("### serial {0}" -f $s)
        $shell = {
            param($cmd)
            & $adbPath -s $s shell $cmd 2>&1 | ForEach-Object { $_.ToString() }
        }
        Write-Log ("model: {0}" -f (& $shell "getprop ro.product.model"))
        Write-Log "meminfo:"
        & $shell "grep -E 'MemTotal|MemAvailable' /proc/meminfo" | ForEach-Object { Write-Log $_ }
        Write-Log "privatelm pids:"
        & $shell "pidof com.orailnoor.privatelm; pidof com.orailnoor.privatelm:cluster" | ForEach-Object { Write-Log $_ }
        Write-Log "whitelist:"
        & $shell "dumpsys deviceidle whitelist" | Select-String "privatelm|tailscale" | ForEach-Object { Write-Log $_.Line }
        Write-Log "RUN_ANY_IN_BACKGROUND privatelm:"
        & $shell "cmd appops get com.orailnoor.privatelm RUN_ANY_IN_BACKGROUND" | ForEach-Object { Write-Log $_ }
        Write-Log "port 50052:"
        & $shell "ss -ltn 2>/dev/null | grep 50052 || echo not_listening" | ForEach-Object { Write-Log $_ }
        Write-Log "ClusterWorkerService:"
        & $adbPath -s $s shell dumpsys activity services com.orailnoor.privatelm 2>&1 |
            Select-String "ClusterWorkerService" |
            Select-Object -First 3 |
            ForEach-Object { Write-Log $_.Line }
    }
} else {
    Write-Log ""
    Write-Log "adb: not found (skipped)"
}

Write-Log ""
Write-Log ("## summary live endpoints: {0}" -f (($live | Select-Object -Unique) -join ", "))
Write-Log ("report: {0}" -f $ReportPath)
Write-Host ""
Write-Host "Wrote $ReportPath" -ForegroundColor Green
