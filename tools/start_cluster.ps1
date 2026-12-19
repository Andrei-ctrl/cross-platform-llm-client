#Requires -Version 5.1
<#
.SYNOPSIS
  Start Compute Kombinat: local RPC worker, andruserver RPC (if reachable), dashboard, browser.
  llama-server is started by the dashboard when you deploy/load a model (not auto-started here).
#>
$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
$DashDir = Join-Path $Root 'cluster-dashboard'
$ModelsDir = 'D:\models'
$Py = @(
  "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
  "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
  'python'
) | Where-Object { $_ -eq 'python' -or (Test-Path $_) } | Select-Object -First 1

$LlamaCudaDir = 'C:\Users\andru\llama-b13501-win-cuda'
$LlamaCudaFallbackDir = 'C:\Users\andru\llama-b11200-win-cuda'
$LlamaVulkanDir = 'C:\Users\andru\llama-b11200-win-vulkan'
$LlamaCpuDir = 'C:\Users\andru\llama-b11200-win'
if (Test-Path (Join-Path $LlamaCudaDir 'ggml-rpc-server.exe')) {
  $RpcBinDir = $LlamaCudaDir
} elseif (Test-Path (Join-Path $LlamaCudaFallbackDir 'ggml-rpc-server.exe')) {
  $RpcBinDir = $LlamaCudaFallbackDir
} elseif (Test-Path (Join-Path $LlamaVulkanDir 'ggml-rpc-server.exe')) {
  $RpcBinDir = $LlamaVulkanDir
} else {
  $RpcBinDir = $LlamaCpuDir
}
$RpcExe = Join-Path $RpcBinDir 'ggml-rpc-server.exe'
$LlamaCli = Join-Path $RpcBinDir 'llama-cli.exe'

$SshHost = 'cursor@100.119.147.60'
$RpcPort = 50052

function Test-Port([string]$HostName, [int]$Port) {
  $c = New-Object System.Net.Sockets.TcpClient
  try {
    $iar = $c.BeginConnect($HostName, $Port, $null, $null)
    return ($iar.AsyncWaitHandle.WaitOne(800, $false) -and $c.Connected)
  } catch { return $false } finally { $c.Close() }
}

function Get-LocalRpcDeviceCsv {
  # CUDA/Vulkan builds often omit CPU from --list-devices even though the
  # CPU backend is loaded. Always expose GPU+CPU so layers can spill to RAM.
  if (-not (Test-Path -LiteralPath $LlamaCli)) { return 'CPU' }
  $out = & $LlamaCli --list-devices 2>&1 | Out-String
  $names = [regex]::Matches($out, '^\s*(\S+):', 'Multiline') |
    ForEach-Object { $_.Groups[1].Value } |
    Where-Object { $_ -ne 'Available' -and $_ -notmatch '^devices' }
  $cuda = @($names | Where-Object { $_ -match '^CUDA\d+' })
  $vulkan = @($names | Where-Object { $_ -match '^Vulkan\d+' })
  $parts = @()
  if ($cuda.Count -gt 0) { $parts += $cuda[0] }
  elseif ($vulkan.Count -gt 0) { $parts += $vulkan[0] }
  $parts += 'CPU'
  return ($parts -join ',')
}

function Test-LocalRpcUsesCache {
  $proc = Get-CimInstance Win32_Process -Filter "Name='ggml-rpc-server.exe'" -ErrorAction SilentlyContinue |
    Select-Object -First 1
  if (-not $proc -or -not $proc.CommandLine) { return $false }
  return ($proc.CommandLine -match '(^|\s)-c(\s|$)')
}

function Test-LocalRpcDeviceArgs([string]$ExpectedDevices) {
  $proc = Get-CimInstance Win32_Process -Filter "Name='ggml-rpc-server.exe'" -ErrorAction SilentlyContinue |
    Select-Object -First 1
  if (-not $proc -or -not $proc.CommandLine) { return $false }
  $norm = ($ExpectedDevices -replace '\s', '').ToLowerInvariant()
  $cmd = ($proc.CommandLine -replace '\s', '').ToLowerInvariant()
  return $cmd.Contains("-d$norm")
}

function Start-LocalRpc {
  if (-not (Test-Path -LiteralPath $RpcExe)) {
    Write-Host "  PC RPC binary missing: $RpcExe"
    return
  }
  $devCsv = Get-LocalRpcDeviceCsv
  $RpcArgs = @('-H', '0.0.0.0', '-p', "$RpcPort", '-t', '4', '-c', '-d', $devCsv)
  Get-Process -Name 'ggml-rpc-server' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
  Start-Process -FilePath $RpcExe -ArgumentList $RpcArgs -WindowStyle Hidden
  Start-Sleep -Milliseconds 600
  if (Test-Port '127.0.0.1' $RpcPort) {
    Write-Host "  PC RPC :$RpcPort started (-c -d $devCsv) [$RpcBinDir]"
  } else {
    Write-Host "  PC RPC start attempted; :$RpcPort not accepting connections yet"
  }
}

Write-Host 'Compute Kombinat — starting…'

& (Join-Path $PSScriptRoot 'ensure_models_dir.ps1') | Out-Null
if (-not (Test-Path -LiteralPath $ModelsDir)) {
  New-Item -ItemType Directory -Path $ModelsDir -Force | Out-Null
}

$wantDev = Get-LocalRpcDeviceCsv
if ((Test-Port '127.0.0.1' $RpcPort) -and (Test-LocalRpcUsesCache) -and (Test-LocalRpcDeviceArgs $wantDev)) {
  Write-Host "  PC RPC :$RpcPort already up (-c -d $wantDev)"
} else {
  if (Test-Port '127.0.0.1' $RpcPort) { Write-Host '  PC RPC :50052 up with stale flags — restarting' }
  Start-LocalRpc
}

# andruserver RPC — prefer Vulkan build so GTX 960M + host RAM are both usable
$ServerVulkanRpc = '/home/cursor/src/llama-b11200-vulkan/llama-b11200/ggml-rpc-server-b13501'
$ServerCpuRpc = '/home/cursor/llama.cpp/build/bin/ggml-rpc-server'
$needRemote = $true
if (Test-Port '100.119.147.60' 50053) {
  $remoteLine = ssh -o BatchMode=yes -o ConnectTimeout=8 $SshHost "pgrep -af 'ggml-rpc-server.*50053' 2>/dev/null || true" 2>$null
  $hasCache = $remoteLine -match '(^|\s)-c(\s|$)'
  $hasVulkanDev = $remoteLine -match 'Vulkan0'
  $hasCpuDev = $remoteLine -match 'Vulkan0,CPU|CUDA0,CPU|,\s*CPU'
$isVulkanBin = $remoteLine -match 'ggml-rpc-server-b13501'
  if ($hasCache -and $hasVulkanDev -and $hasCpuDev -and $isVulkanBin) {
    Write-Host '  andruserver RPC :50053 already up (-c -d Vulkan0,CPU) [vulkan]'
    $needRemote = $false
  } else {
    Write-Host '  andruserver RPC :50053 stale flags/binary — restarting'
  }
}
if ($needRemote) {
  # Kill by exact binary name (avoid pkill -f matching this ssh/script line).
  $remote = @"
PID=`$(pgrep -x ggml-rpc-server || true)
if [ -n "`$PID" ]; then kill `$PID; sleep 1; kill -9 `$PID 2>/dev/null || true; fi
sleep 1
RPC_BIN='$ServerVulkanRpc'
if [ ! -x "`$RPC_BIN" ]; then RPC_BIN='$ServerCpuRpc'; fi
case "`$RPC_BIN" in
  *vulkan*) DEV='Vulkan0,CPU' ;;
  *) DEV='CPU' ;;
esac
cd "`$(dirname "`$RPC_BIN")"
nohup ./ggml-rpc-server-b13501 -H 0.0.0.0 -p 50053 -t 4 -c -d "`$DEV" >/tmp/rpc-server.log 2>&1 &
"@
  $tmp = Join-Path $env:TEMP 'kombinat_start_rpc.sh'
  [IO.File]::WriteAllText($tmp, ($remote -replace "`r`n", "`n"), (New-Object System.Text.UTF8Encoding $false))
  scp -o BatchMode=yes -o ConnectTimeout=8 $tmp "${SshHost}:/tmp/kombinat_start_rpc.sh" 2>$null | Out-Null
  ssh -o BatchMode=yes -o ConnectTimeout=8 $SshHost 'bash /tmp/kombinat_start_rpc.sh' 2>$null | Out-Null
  Start-Sleep -Seconds 1
  if (Test-Port '100.119.147.60' 50053) { Write-Host '  andruserver RPC :50053 started (-c -d Vulkan0,CPU) [vulkan preferred]' }
  else { Write-Host '  andruserver RPC not reachable (SSH/offline) — skip' }
}

# Dashboard
if (-not (Test-Port '127.0.0.1' 8787)) {
  Start-Process -FilePath $Py -ArgumentList 'server.py' -WorkingDirectory $DashDir -WindowStyle Hidden
  Start-Sleep -Seconds 2
  Write-Host '  Dashboard :8787 started'
} else {
  Write-Host '  Dashboard :8787 already up'
}

Start-Process 'http://127.0.0.1:8787'
Write-Host 'Opened http://127.0.0.1:8787'
