# Run the pilot job queue (pilot/run_queue.py) on a Colab GPU runtime instead of Kaggle.
#   & .\tools\colab\run_pilot.ps1                                              # first run, from session 2 results
#   & .\tools\colab\run_pilot.ps1 -From results_local/colab/<run>/results_partial.zip   # resume an earlier run
#   & .\tools\colab\run_pilot.ps1 -Session run-06ab38                          # reuse a live session
#   & .\tools\colab\run_pilot.ps1 -Session run-06ab38 -Attach results_local/colab/<run>   # monitor a started run
# The notebook cells run as one detached script on the VM (a long `colab exec` connection drops). This script polls
# every 5 minutes (which also keeps the VM's kernel active), downloads partial results every 20 minutes, and the
# final results at the end, into results_local/colab/<yyyyMMdd-HHmm>/. The laptop must stay awake meanwhile.
# Stopping this script early leaves the VM running; stop it with: & .\tools\colab\colab.ps1 stop -s <session>
#   & .\tools\colab\run_pilot.ps1 -From <zip> -Only 'w_key,dense:g24'                    # run only these queue jobs
param([string]$Session = 'pilot', [string]$Gpu = 'T4', [string]$From = '', [double]$DeadlineH = 11.2,
      [int]$PollSec = 300, [string]$Attach = '', [string]$Only = '')
# Not 'Stop': in Windows PowerShell 5.1 that turns any redirected stderr line of a native program into an error.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$c = Join-Path $PSScriptRoot 'colab.ps1'
function Invoke-Colab { & $c @args; if ($LASTEXITCODE) { throw "colab $($args -join ' ') failed ($LASTEXITCODE)" } }
function Get-Remote([string]$code) {
    ($code | & $c exec -s $Session --timeout 120 2>&1 | ForEach-Object { "$_" -replace "\x1b\[[0-9;]*m", '' }) -join "`n"
}
function Log([string]$m) { Write-Host "$(Get-Date -Format T)  $m" }
function Send-File([string]$from, [string]$to) {  # uploads time out on a busy line: try up to 5 times
    for ($k = 1; $k -le 5; $k++) {
        & $c upload -s $Session $from $to
        if (-not $LASTEXITCODE) { return }
        Log "upload of $from failed (try $k of 5)"
        Start-Sleep 10
    }
    throw "upload of $from failed 5 times"
}

if ($Attach) {
    $out = $Attach
} else {
    python tools/colab/make_colab_nb.py; if ($LASTEXITCODE) { throw 'make_colab_nb.py failed' }
    if ($From) { python tools/colab/pack_inputs.py --from $From } else { python tools/colab/pack_inputs.py }
    if ($LASTEXITCODE) { throw 'pack_inputs.py failed' }
    $out = "results_local/colab/$(Get-Date -Format 'yyyyMMdd-HHmm')"
    New-Item -ItemType Directory -Force $out | Out-Null
    Log "results go to $out"

    $live = (& $c sessions 2>&1 | Out-String)
    if ($live -notmatch "\[$([regex]::Escape($Session))\]") { Invoke-Colab new -s $Session --gpu $Gpu }
    Send-File tools/colab/.tmp/scripts.zip /content/scripts.zip
    Send-File tools/colab/.tmp/results.zip /content/results.zip
    Send-File tools/colab/.tmp/pilot_run.py /content/pilot_run.py
    if ($Only -notmatch '^[\w:,]*$') { throw "-Only takes comma-separated job ids: $Only" }
    $started = Get-Remote ("import subprocess; subprocess.run('rm -f /content/results_final.zip; PILOT_DEADLINE_H=$DeadlineH " +
        "PILOT_ONLY=$Only " +
        "nohup python -u /content/pilot_run.py > /content/pilot_run.log 2>&1 & echo `$! > /content/pilot_run.pid', " +
        "shell=True); print('started, pid', open('/content/pilot_run.pid').read().strip())")
    Log $started
    if ($started -notmatch 'started, pid \d+') { throw 'the run did not start' }
}

$status = "import os`n" +
    "log = open('/content/pilot_run.log').read() if os.path.exists('/content/pilot_run.log') else ''`n" +
    "pid = open('/content/pilot_run.pid').read().strip()`n" +
    "alive = os.path.exists(f'/proc/{pid}') and open(f'/proc/{pid}/stat').read().split(')')[-1].split()[0] != 'Z'`n" +
    "print('ALIVE' if alive else 'ENDED', 'FINAL' if os.path.exists('/content/results_final.zip') else '')`n" +
    "print('\n'.join(log.strip().splitlines()[-4:])[-900:])"
$lastDl = Get-Date
$fails = 0
while ($true) {
    Start-Sleep $PollSec
    $s = Get-Remote $status
    if ($s -notmatch '(?m)^(ALIVE|ENDED)') {
        $fails++
        Log "poll failed ($fails/3): $(($s -split "`n" | Where-Object { $_ })[-1])"
        if ($fails -ge 3) {
            Log "session unreachable; resume with: & .\tools\colab\run_pilot.ps1 -From $out/results_partial.zip"
            break
        }
        continue
    }
    $fails = 0
    Log ($s -replace "`n", "`n          ")
    if (((Get-Date) - $lastDl).TotalMinutes -ge 20 -or $s -match 'ENDED') {
        & $c download -s $Session /content/results_partial.zip "$out/results_partial.zip" *> $null
        $lastDl = Get-Date
    }
    if ($s -match 'ENDED') {
        if ($s -match 'FINAL') {
            Invoke-Colab download -s $Session /content/results_final.zip "$out/results.zip"
            Log "final results: $out/results.zip"
        } else {
            Log "the run ended without final results; see the log above"
        }
        & $c download -s $Session /content/pilot_run.log "$out/pilot_run.log"
        & $c stop -s $Session
        break
    }
}
