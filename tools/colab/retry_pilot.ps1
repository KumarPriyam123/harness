# Retry run_pilot.ps1 until Colab allocates a GPU (free tier answers HTTP 503 while the daily quota is used up).
#   & .\tools\colab\retry_pilot.ps1 -From results_local/colab/<run>/results_partial.zip -Only 'a,b'
# Each failed try leaves nothing behind (its empty results folder is removed); a try that gets a VM runs the whole
# pilot (polling, partial and final downloads) and this script then stops.
param([string]$From = '', [string]$Only = '', [int]$EverySec = 1800, [int]$MaxTries = 24, [string]$Gpu = 'T4')
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$runner = Join-Path $PSScriptRoot 'run_pilot.ps1'
for ($i = 1; $i -le $MaxTries; $i++) {
    $before = @(Get-ChildItem results_local/colab -Directory | ForEach-Object Name)
    Write-Host "$(Get-Date -Format T)  try $i of $MaxTries"
    $ok = $true
    try { & $runner -From $From -Only $Only -Gpu $Gpu } catch { $ok = $false; Write-Host "$(Get-Date -Format T)  $_" }
    if ($ok) { break }
    Get-ChildItem results_local/colab -Directory | Where-Object { $before -notcontains $_.Name } |
        Where-Object { -not (Get-ChildItem $_.FullName -Force) } | Remove-Item
    if ($i -lt $MaxTries) { Start-Sleep $EverySec }
}
