# Retry run_pilot.ps1 until Colab allocates a GPU (free tier answers HTTP 503 while the daily quota is used up).
#   & .\tools\colab\retry_pilot.ps1 -From results_local/colab/<run>/results_partial.zip -Only 'a,b'
# Each failed try leaves nothing behind (its empty results folder is removed); a try that gets a VM runs the whole
# pilot (polling, partial and final downloads) and this script then stops.
param([string]$From = '', [string]$Only = '', [int]$EverySec = 1800, [int]$MaxTries = 24, [string]$Gpu = 'T4')
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$runner = Join-Path $PSScriptRoot 'run_pilot.ps1'
$dockerApp = 'C:\Program Files\Docker\Docker\Docker Desktop.exe'
function Start-DockerIfDown {
    # Docker Desktop sometimes quits while the laptop is busy; the colab CLI runs in a container, so start it again.
    docker info --format '{{.ServerVersion}}' 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { return }
    Write-Host "$(Get-Date -Format T)  Docker engine down: starting Docker Desktop"
    if (Test-Path $dockerApp) { Start-Process $dockerApp }
    for ($t = 0; $t -lt 300; $t += 10) {
        Start-Sleep 10
        docker info --format '{{.ServerVersion}}' 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { Write-Host "$(Get-Date -Format T)  Docker up"; return }
    }
    Write-Host "$(Get-Date -Format T)  Docker still down after 5 min"
}
for ($i = 1; $i -le $MaxTries; $i++) {
    $before = @(Get-ChildItem results_local/colab -Directory | ForEach-Object Name)
    Start-DockerIfDown
    Write-Host "$(Get-Date -Format T)  try $i of $MaxTries"
    $ok = $true
    try { & $runner -From $From -Only $Only -Gpu $Gpu } catch { $ok = $false; Write-Host "$(Get-Date -Format T)  $_" }
    if ($ok) { break }
    Get-ChildItem results_local/colab -Directory | Where-Object { $before -notcontains $_.Name } |
        Where-Object { -not (Get-ChildItem $_.FullName -Force) } | Remove-Item
    if ($i -lt $MaxTries) { Start-Sleep $EverySec }
}
