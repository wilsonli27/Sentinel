<#
run_queue3.ps1 -- sequential training queue: dual-head seeds 1 and 2 at 500 m (same settings as dual_500_seed42).

Modeled on run_queue.ps1, with the same skip / failed / logging logic, but it does
NOT wait for any PID and does not check run 1 (nothing else is running).

Runs, one after another (each with its own log in results_v2\logs\):
     dual_500_seed1    --head dual --res 500 --seed 1
     dual_500_seed2    --head dual --res 500 --seed 2
   - skips a run whose results_v2\<run>\metrics.json already exists (counted as done)
   - a crash (non-zero exit, or no metrics.json at the end) is logged as failed
     and the queue continues with the next run
Keeps results_v2\status3.txt updated (done / failed / running / pending per run);
queue log in results_v2\logs\run_queue3.log.

Usage (detached):
  Start-Process -FilePath powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','"d:\Users\Wilson\Downloads\Sentinel\run_queue3.ps1"' -WorkingDirectory 'd:\Users\Wilson\Downloads\Sentinel' -WindowStyle Hidden -PassThru
Check only (prints the plan; runs nothing, writes nothing):
  powershell -NoProfile -ExecutionPolicy Bypass -File .\run_queue3.ps1 -PlanOnly
#>
param(
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Continue'
$Repo     = $PSScriptRoot
$Results  = Join-Path $Repo 'results_v2'
$Logs     = Join-Path $Results 'logs'
$Status   = Join-Path $Results 'status3.txt'
$QueueLog = Join-Path $Logs 'run_queue3.log'

$Runs = @(
    [pscustomobject]@{ Name = 'dual_500_seed1'; Args = '--head dual --res 500 --seed 1' },
    [pscustomobject]@{ Name = 'dual_500_seed2'; Args = '--head dual --res 500 --seed 2' }
)
$State = [ordered]@{}
foreach ($r in $Runs) { $State[$r.Name] = 'pending' }

function Write-QLog([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Output $line
    if (-not $PlanOnly) { Add-Content -Path $QueueLog -Value $line -Encoding UTF8 }
}

function Write-Status([string]$header) {
    if ($PlanOnly) { return }
    $lines = @("updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')", "queue: $header", "")
    foreach ($k in $State.Keys) { $lines += ('{0,-20} {1}' -f $k, $State[$k]) }
    Set-Content -Path $Status -Value $lines -Encoding UTF8
}

function Get-NewLogPath([string]$name) {
    # never overwrite an earlier log: add a timestamp if the plain name is taken
    $p = Join-Path $Logs "$name.log"
    if (Test-Path $p) { $p = Join-Path $Logs ("{0}_{1}.log" -f $name, (Get-Date -Format 'yyyyMMdd_HHmmss')) }
    return $p
}

if (-not $PlanOnly) { New-Item -ItemType Directory -Force -Path $Logs | Out-Null }
$Python = (Get-Command python -ErrorAction SilentlyContinue).Source
Write-QLog "queue3 start | repo=$Repo | python=$Python$(if ($PlanOnly) { ' | PLAN ONLY' })"
if (-not $Python) { Write-QLog 'ABORT: python not found on PATH'; Write-Status 'aborted: python not found'; exit 1 }

if ($PlanOnly) {
    foreach ($r in $Runs) {
        $m = Join-Path $Results "$($r.Name)\metrics.json"
        $what = if (Test-Path $m) { 'skip (metrics.json exists)' } else { 'would run' }
        Write-QLog ("{0,-20} {1,-28} python -u gvrsf_model.py {2} --out_dir results_v2\{0}" -f $r.Name, $what, $r.Args)
    }
    exit 0
}

# ---- the runs ------------------------------------------------------------------
Write-Status 'starting'
$env:PYTHONUNBUFFERED = '1'
foreach ($r in $Runs) {
    $outRel  = "results_v2\$($r.Name)"
    $metrics = Join-Path $Repo "$outRel\metrics.json"
    if (Test-Path $metrics) {
        $State[$r.Name] = 'done (metrics.json already existed, skipped)'
        Write-QLog "$($r.Name): metrics.json exists -> skipped"
        Write-Status "skipped $($r.Name)"
        continue
    }
    $log = Get-NewLogPath "run_$($r.Name)"
    $start = Get-Date
    $State[$r.Name] = "running (since $($start.ToString('yyyy-MM-dd HH:mm:ss')), log $(Split-Path $log -Leaf))"
    Write-Status "running $($r.Name)"
    Write-QLog "$($r.Name): START  python -u gvrsf_model.py $($r.Args) --out_dir $outRel  > $log"
    $code = $null
    try {
        Push-Location $Repo
        & cmd.exe /c "`"$Python`" -u gvrsf_model.py $($r.Args) --out_dir $outRel > `"$log`" 2>&1"
        $code = $LASTEXITCODE
    } catch {
        Write-QLog "$($r.Name): launcher exception: $($_.Exception.Message)"
    } finally {
        Pop-Location
    }
    $mins = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
    if ($code -eq 0 -and (Test-Path $metrics)) {
        $State[$r.Name] = "done ($mins min)"
        Write-QLog "$($r.Name): DONE in $mins min"
    } else {
        $why = if ($code -ne 0) { "exit code $code" } else { 'exit code 0 but no metrics.json' }
        $State[$r.Name] = "failed ($why after $mins min; see $(Split-Path $log -Leaf))"
        Write-QLog "$($r.Name): FAILED ($why) -- continuing with the next run"
        if (Test-Path (Join-Path $Repo $outRel)) {
            Write-QLog "$($r.Name): note: partial output kept in $outRel (a re-run needs a new or empty --out_dir)"
        }
    }
    Write-Status "after $($r.Name)"
}
$nFail = @($State.Values | Where-Object { $_ -like 'failed*' }).Count
Write-Status ("finished: {0} failed" -f $nFail)
Write-QLog ("queue3 finished: {0} failed" -f $nFail)
exit $(if ($nFail) { 2 } else { 0 })
