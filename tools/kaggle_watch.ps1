# Wait while a Kaggle notebook run is queued, then stream its live logs.
#   & .\tools\kaggle_watch.ps1 [owner/kernel]
# API errors (for example a transient "Permission 'kernels.get' was denied") are printed and retried.
param([string]$Kernel = 'kumarpriyam123/modelreduction2')
while ($true) {
    $st = (python -m kaggle kernels status $Kernel 2>&1 | Out-String).Trim()
    if ($st -notmatch 'has status') {
        Write-Host "$(Get-Date -Format T)  API error, retrying: $(($st -split "`n")[0])"
        Start-Sleep 60
        continue
    }
    Write-Host "$(Get-Date -Format T)  $st"
    if ($st -notmatch 'QUEUED') { break }
    Start-Sleep 120
}
while ($true) {
    python -m kaggle kernels logs $Kernel -f
    $st = (python -m kaggle kernels status $Kernel 2>&1 | Out-String).Trim()
    Write-Host "$(Get-Date -Format T)  $st"
    if ($st -match 'COMPLETE|ERROR|CANCEL') { break }
    Start-Sleep 60  # log stream dropped while the run is still going: reconnect
}
