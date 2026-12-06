<#
.SYNOPSIS
  Start (or stop) the CARLA 1.0 server on the NVIDIA GPU, tuned for an 8 GB laptop RTX 4060.

.DESCRIPTION
  On a hybrid-graphics laptop (AMD/Intel iGPU + NVIDIA dGPU) Windows may hand a
  new process to the integrated GPU. This script makes sure CARLA renders on the
  NVIDIA card, in three layers:

    1. Windows per-app GPU preference = "High performance" for both CARLA
       executables (the same setting as Settings > System > Display > Graphics,
       stored per user under HKCU\Software\Microsoft\DirectX\UserGpuPreferences).
       CarlaUnreal.exe is only a launcher; the renderer is its child
       CarlaUnreal\Binaries\Win64\CarlaUnreal-Win64-Shipping.exe, so both are set.
    2. Engine flags: -dx12 and -graphicsadapter=<N>. The default -1 means
       "prefer the discrete GPU"; pass -GraphicsAdapter N to pin an index.
    3. A check after start-up: the server process must appear in nvidia-smi and
       hold its video memory on the NVIDIA adapter, not on the iGPU. If it does
       not, the script stops the server and exits with an error.

  Defaults for 8 GB VRAM: -quality-level=Medium (no Lumen GI: the large cost on
  UE5, and the camera sees the same objects at every tier) and -RenderOffScreen
  (the spectator view is not drawn; LaneBot's OpenCV window already shows the
  camera). Use -Window to watch the spectator at a modest resolution.

.EXAMPLE
  .\scripts\start_carla.ps1                      # headless, Medium, port 2000, NVIDIA
  .\scripts\start_carla.ps1 -Window              # 1280x720 spectator window
  .\scripts\start_carla.ps1 -Quality Low         # more headroom (VRAM / fps)
  .\scripts\start_carla.ps1 -Stop                # stop the server
#>
[CmdletBinding()]
param(
    [string]$CarlaRoot = $(if ($env:CARLA_ROOT) { $env:CARLA_ROOT } else { "$env:USERPROFILE\carla-downloads\CARLA_1.0\Carla-1.0-Win64-Shipping" }),
    [ValidateSet('Low', 'Medium', 'High', 'Epic')]
    [string]$Quality = 'Medium',
    [int]$Port = 2000,
    [switch]$Window,
    [int]$ResX = 1280,
    [int]$ResY = 720,
    [int]$GraphicsAdapter = -1,
    [int]$TimeoutS = 300,
    [switch]$Stop,
    [switch]$NoGpuCheck
)
$ErrorActionPreference = 'Stop'

$launcher = Join-Path $CarlaRoot 'CarlaUnreal.exe'
$server = Join-Path $CarlaRoot 'CarlaUnreal\Binaries\Win64\CarlaUnreal-Win64-Shipping.exe'
$serverName = 'CarlaUnreal-Win64-Shipping'

function Test-Port([int]$p) {
    $c = New-Object Net.Sockets.TcpClient
    try { $c.ConnectAsync('127.0.0.1', $p).Wait(500) -and $c.Connected } catch { $false } finally { $c.Dispose() }
}

function Stop-Carla {
    $procs = Get-Process -Name $serverName, 'CarlaUnreal' -ErrorAction SilentlyContinue
    if (-not $procs) { Write-Host '[carla] no server running'; return }
    $procs | ForEach-Object { Write-Host "[carla] stopping $($_.ProcessName) (pid $($_.Id))"; Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
    $deadline = (Get-Date).AddSeconds(30)
    while ((Test-Port $Port) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 500 }
    Write-Host "[carla] stopped; port $Port free: $(-not (Test-Port $Port))"
}

if ($Stop) { Stop-Carla; exit 0 }

# ---------------------------------------------------------------- preflight
if (-not (Test-Path $launcher)) { throw "CarlaUnreal.exe not found under $CarlaRoot (set -CarlaRoot or `$env:CARLA_ROOT)" }
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) { throw 'nvidia-smi not found: install/update the NVIDIA driver first' }
$gpu = (& nvidia-smi --query-gpu=name,memory.used,memory.total,power.limit --format=csv,noheader,nounits).Split(',') | ForEach-Object { $_.Trim() }
Write-Host "[carla] NVIDIA GPU: $($gpu[0])  VRAM used $($gpu[1]) / $($gpu[2]) MiB  power limit $($gpu[3]) W"
if ([int]$gpu[1] -gt 2000) {
    Write-Warning "other programs already hold $($gpu[1]) MiB of VRAM. CARLA needs ~5.5-6.5 GB (peaks higher while a map loads): close GPU-heavy apps (LM Studio models, games, browsers with many tabs)."
}
$bat = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
if ($bat -and $bat.BatteryStatus -eq 1) {
    Write-Warning 'running on battery: the laptop GPU is power-throttled. Plug in the charger for full performance.'
}
if (Test-Port $Port) { throw "port $Port is already in use (a server already running? use -Stop)" }

# ------------------------------------------- 1. Windows GPU preference (HKCU)
$key = 'HKCU:\Software\Microsoft\DirectX\UserGpuPreferences'
if (-not (Test-Path $key)) { New-Item -Path $key -Force | Out-Null }
foreach ($exe in @($launcher, $server)) {
    $cur = (Get-ItemProperty -Path $key -Name $exe -ErrorAction SilentlyContinue).$exe
    if ($cur -ne 'GpuPreference=2;') {
        New-ItemProperty -Path $key -Name $exe -Value 'GpuPreference=2;' -PropertyType String -Force | Out-Null
        Write-Host "[carla] set Windows GPU preference 'High performance' for $exe"
    }
}

# ------------------------------------------------------- 2. launch arguments
$carlaArgs = @(
    '-dx12', "-graphicsadapter=$GraphicsAdapter", "-quality-level=$Quality",
    "-carla-rpc-port=$Port", "-carla-streaming-port=$($Port + 1)", '-nosound'
)
if ($Window) { $carlaArgs += @('-windowed', "-ResX=$ResX", "-ResY=$ResY") } else { $carlaArgs += '-RenderOffScreen' }
Write-Host "[carla] starting: $launcher $($carlaArgs -join ' ')"
$proc = Start-Process -FilePath $launcher -ArgumentList $carlaArgs -WorkingDirectory $CarlaRoot -PassThru

$deadline = (Get-Date).AddSeconds($TimeoutS)
while (-not (Test-Port $Port)) {
    if ((Get-Date) -gt $deadline) { Stop-Carla; throw "server did not open port $Port within $TimeoutS s" }
    if ($proc.HasExited -and -not (Get-Process -Name $serverName -ErrorAction SilentlyContinue)) { throw 'server exited during start-up' }
    Start-Sleep -Seconds 2
}
Write-Host "[carla] RPC port $Port is up"

# ----------------------------------------------- 3. verify it is on the NVIDIA
if (-not $NoGpuCheck) {
    Start-Sleep -Seconds 3
    $sp = Get-Process -Name $serverName -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $sp) { throw "$serverName is not running" }
    $onNvidia = (& nvidia-smi --query-compute-apps=pid --format=csv,noheader) -match "^\s*$($sp.Id)\s*$"
    $byAdapter = @{}
    try {
        (Get-Counter "\GPU Process Memory(pid_$($sp.Id)_*)\Dedicated Usage" -ErrorAction Stop).CounterSamples | ForEach-Object {
            $luid = ($_.InstanceName -replace '^pid_\d+_', '' -replace '_phys_\d+$', '')
            $byAdapter[$luid] = [math]::Round($_.CookedValue / 1MB)
        }
    } catch { Write-Warning "could not read GPU performance counters: $_" }
    $top = $byAdapter.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 1
    $other = ($byAdapter.GetEnumerator() | Where-Object { $_.Key -ne $top.Key } | Measure-Object Value -Sum).Sum
    Write-Host ("[carla] server pid {0}: listed by nvidia-smi = {1}; VRAM by adapter: {2}" -f $sp.Id, [bool]$onNvidia,
        (($byAdapter.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value) MB" }) -join ', '))
    if (-not $onNvidia -or ($other -gt 128)) {
        Stop-Carla
        throw 'CARLA is NOT rendering on the NVIDIA GPU. Try -GraphicsAdapter 0 or 1, and check Settings > Display > Graphics.'
    }
    Write-Host "[carla] OK: rendering on $($gpu[0]) ($($top.Value) MB on it, $([int]$other) MB elsewhere)"
}
Write-Host "[carla] ready on 127.0.0.1:$Port  (quality $Quality, $(if ($Window) { "window ${ResX}x$ResY" } else { 'off-screen' }))  stop with: .\scripts\start_carla.ps1 -Stop"
