#Requires -Version 5.1
<#
.SYNOPSIS
  Smoke-test llama-server RPC load: list devices, start server, health + one chat completion.
.PARAMETER ModelPath
  Full path to a local .gguf file.
#>
param(
    [Parameter(Mandatory = $true)]
    [string] $ModelPath,

    [string] $Rpc = "127.0.0.1:50052,100.119.147.60:50053,100.87.95.74:50052,100.94.144.119:50052",
    [string] $LlamaCli = "C:\Users\andru\llama-b13501-win-cuda\llama-cli.exe",
    [string] $LlamaServer = "C:\Users\andru\llama-b13501-win-cuda\llama-server.exe",
    [string] $HostListen = "127.0.0.1",
    [int] $Port = 8080,
    [int] $Context = 2048,
    [int] $HealthTimeoutSec = 2400,
    [string] $LogDir = "D:\models"
)

$ErrorActionPreference = "Stop"

function Write-Section([string] $Title) {
    Write-Host ""
    Write-Host "=== $Title ===" -ForegroundColor Cyan
}

if (-not (Test-Path -LiteralPath $ModelPath)) {
    throw "Model not found: $ModelPath"
}
if (-not (Test-Path -LiteralPath $LlamaCli)) {
    throw "llama-cli not found: $LlamaCli"
}
if (-not (Test-Path -LiteralPath $LlamaServer)) {
    throw "llama-server not found: $LlamaServer"
}

$modelBytes = (Get-Item -LiteralPath $ModelPath).Length
$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
$logFile = Join-Path $LogDir ("llama-server-rpc-test-{0}.log" -f (Get-Date -Format "yyyyMMdd-HHmmss"))

Write-Section "RPC device list"
$deviceLines = @()
$maxFreeMiB = 0
$listOk = $false
try {
    $listOut = & $LlamaCli --rpc $Rpc --list-devices 2>&1 | ForEach-Object { $_.ToString() }
    $deviceLines = $listOut
    foreach ($line in $listOut) {
        Write-Host $line
        if ($line -match "RPC\d+:\s+\S+\s+\(\d+\s+MiB,\s+(\d+)\s+MiB free\)") {
            $free = [int] $Matches[1]
            if ($free -gt $maxFreeMiB) { $maxFreeMiB = $free }
        }
    }
    if ($maxFreeMiB -gt 0) { $listOk = $true }
} catch {
    Write-Host "WARN: --list-devices failed: $_" -ForegroundColor Yellow
    $deviceLines += "ERROR: $_"
}

$exceedsSingleWorker = $null
if ($listOk) {
    $modelMiB = [math]::Round($modelBytes / 1MB, 1)
    $exceedsSingleWorker = $modelMiB -gt $maxFreeMiB
    Write-Host ("Model file: {0:N0} bytes ({1} MiB); largest worker free RAM: {2} MiB" -f $modelBytes, $modelMiB, $maxFreeMiB)
    Write-Host ("Exceeds single-device free RAM: {0}" -f $exceedsSingleWorker)
} else {
    Write-Host "Could not parse worker free RAM; skipping single-device comparison." -ForegroundColor Yellow
}

Write-Section "Stop existing llama-server on port $Port"
$killed = @()
Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    ForEach-Object {
        $procId = $_.OwningProcess
        if ($procId -and $procId -ne 0) {
            $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
            if ($proc -and ($proc.Path -like "*llama-server*" -or $proc.ProcessName -like "*llama-server*")) {
                Write-Host "Stopping PID $procId ($($proc.ProcessName))"
                Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
                $killed += $procId
            }
        }
    }
if ($killed.Count -eq 0) {
    Write-Host "No llama-server listener on $Port"
}

Write-Section "Start llama-server (RPC layer split)"
$serverArgs = @(
    "-m", $ModelPath,
    "--rpc", $Rpc,
    "-ngl", "999",
    "--split-mode", "layer",
    "-c", "$Context",
    "--host", $HostListen,
    "--port", "$Port"
)
Write-Host ("{0} {1}" -f $LlamaServer, ($serverArgs -join " "))

# Single log stream (PS cannot duplicate stdout/stderr to one file via Start-Process).
$escapedArgs = ($serverArgs | ForEach-Object {
    if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '""') + '"' } else { $_ }
}) -join ' '
$serverCmd = "& '$($LlamaServer.Replace("'", "''"))' $escapedArgs *>> '$($logFile.Replace("'", "''"))' 2>&1"
$serverProc = Start-Process -FilePath "powershell.exe" `
    -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $serverCmd `
    -PassThru -WindowStyle Hidden

Write-Section "Wait for /health (timeout ${HealthTimeoutSec}s)"
$healthUrl = "http://${HostListen}:$Port/health"
$deadline = (Get-Date).AddSeconds($HealthTimeoutSec)
$healthy = $false
while ((Get-Date) -lt $deadline) {
    if ($serverProc.HasExited) {
        throw "llama-server exited early (code $($serverProc.ExitCode)). Log: $logFile"
    }
    try {
        $resp = Invoke-WebRequest -Uri $healthUrl -UseBasicParsing -TimeoutSec 5
        if ($resp.StatusCode -eq 200) {
            $healthy = $true
            Write-Host "Health OK: $($resp.Content)"
            break
        }
        if ($resp.StatusCode -eq 503 -and $resp.Content -match "Loading model") {
            $elapsed = [int]((Get-Date) - $deadline.AddSeconds(-$HealthTimeoutSec)).TotalSeconds
            if ($elapsed % 60 -lt 3) {
                Write-Host "Still loading model (HTTP 503, ${elapsed}s elapsed)..."
            }
        }
    } catch {
        # Connection refused before listen, or mid-restart.
    }
    Start-Sleep -Seconds 2
}
if (-not $healthy) {
    throw "Timed out waiting for $healthUrl. Log: $logFile"
}

Write-Section "POST /v1/chat/completions"
$chatUrl = "http://${HostListen}:$Port/v1/chat/completions"
$body = @{
    model = (Split-Path -Leaf $ModelPath)
    messages = @(
        @{ role = "user"; content = "Say one short sentence confirming RPC inference works." }
    )
    max_tokens = 32
    temperature = 0
} | ConvertTo-Json -Depth 5 -Compress

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$chatResp = Invoke-RestMethod -Uri $chatUrl -Method Post -ContentType "application/json" -Body $body -TimeoutSec 300
$sw.Stop()
Write-Host ("HTTP chat round-trip: {0} ms" -f $sw.ElapsedMilliseconds)
if ($chatResp.choices -and $chatResp.choices[0].message.content) {
    Write-Host ("Assistant: {0}" -f $chatResp.choices[0].message.content.Trim())
}

Write-Section "Server log timings (tail)"
Start-Sleep -Seconds 1
if (Test-Path -LiteralPath $logFile) {
    $tail = Get-Content -LiteralPath $logFile -Tail 40 -ErrorAction SilentlyContinue
    $timing = $tail | Where-Object { $_ -match "print_timing|tokens per second|load_model|listening on" }
    if ($timing) {
        $timing | ForEach-Object { Write-Host $_ }
    } else {
        $tail | ForEach-Object { Write-Host $_ }
    }
} else {
    Write-Host "Log file missing: $logFile"
}

Write-Section "Summary"
@{
    timestamp = $stamp
    model_path = $ModelPath
    model_bytes = $modelBytes
    rpc = $Rpc
    server_pid = $serverProc.Id
    log_file = $logFile
    health_url = $healthUrl
    chat_ms = $sw.ElapsedMilliseconds
    max_worker_free_mib = $maxFreeMiB
    exceeds_single_worker_free_ram = $exceedsSingleWorker
    assistant = $chatResp.choices[0].message.content
} | ConvertTo-Json -Depth 4

# Leave server running for follow-up; comment next line to auto-stop.
Write-Host "llama-server still running PID $($serverProc.Id) on $healthUrl"
