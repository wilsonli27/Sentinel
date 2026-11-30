<#
run_queue.ps1 -- sequential training queue (runs after run 1 finishes).

1. Waits for PID 21724 (run 1, dual_250_seed42) to exit.
2. Aborts if results_v2\dual_250_seed42\metrics.json does not exist.
3. Runs, one after another (each with its own log in results_v2\logs\):
     dual_250_seed1    --seed 1
     dual_250_seed2    --seed 2
     single_250_seed42 --head single --seed 42
     dual_500_seed42   --res 500 --seed 42
   - skips a run whose results_v2\<run>\metrics.json already exists (counted as done)
   - a crash (non-zero exit, or no metrics.json at the end) is logged as failed
     and the queue continues with the next run
4. Keeps results_v2\status.txt updated: done / failed / running / pending per run.

Usage (detached):
  Start-Process -FilePath powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','"d:\Users\Wilson\Downloads\Sentinel\run_queue.ps1"' -WorkingDirectory 'd:\Users\Wilson\Downloads\Sentinel' -WindowStyle Hidden -PassThru
Check only (prints the plan; waits for nothing, runs nothing, writes nothing):
  powershell -NoProfile -ExecutionPolicy Bypass -File .\run_queue.ps1 -PlanOnly
#>
param(
    [int]$WaitPid = 21724,
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Continue'
$Repo     = $PSScriptRoot
$Results  = Join-Path $Repo 'results_v2'
$Logs     = Join-Path $Results 'logs'
$Status   = Join-Path $Results 'status.txt'
$QueueLog = Join-Path $Logs 'run_queue.log'
$Run1Metrics = Join-Path $Results 'dual_250_seed42\metrics.json'

$Runs = @(
    [pscustomobject]@{ Name = 'dual_250_seed1';    Args = '--seed 1' },
    [pscustomobject]@{ Name = 'dual_250_seed2';    Args = '--seed 2' },
    [pscustomobject]@{ Name = 'single_250_seed42'; Args = '--head single --seed 42' },
    [pscustomobject]@{ Name = 'dual_500_seed42';   Args = '--res 500 --seed 42' }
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
Write-QLog "queue start | repo=$Repo | python=$Python | wait for PID $WaitPid$(if ($PlanOnly) { ' | PLAN ONLY' })"
if (-not $Python) { Write-QLog 'ABORT: python not found on PATH'; Write-Status 'aborted: python not found'; exit 1 }

if ($PlanOnly) {
    $p = Get-Process -Id $WaitPid -ErrorAction SilentlyContinue
    Write-QLog ("PID {0} currently: {1}" -f $WaitPid, $(if ($p) { "running ($($p.ProcessName))" } else { 'not running' }))
    Write-QLog ("run 1 metrics.json exists now: {0}" -f (Test-Path $Run1Metrics))
    foreach ($r in $Runs) {
        $m = Join-Path $Results "$($r.Name)\metrics.json"
        $what = if (Test-Path $m) { 'skip (metrics.json exists)' } else { 'would run' }
        Write-QLog ("{0,-20} {1,-28} python -u gvrsf_model.py {2} --out_dir results_v2\{0}" -f $r.Name, $what, $r.Args)
    }
    exit 0
}

# ---- 1. wait for run 1 -------------------------------------------------------
Write-Status "waiting for PID $WaitPid (run 1) to exit"
while ($true) {
    $p = Get-Process -Id $WaitPid -ErrorAction SilentlyContinue
    if (-not $p -or $p.ProcessName -notlike 'python*') { break }   # exited (or PID reused by something else)
    Start-Sleep -Seconds 60
}
Write-QLog "PID $WaitPid has exited"

# ---- 2. run 1 must have finished cleanly ---------------------------------------
if (-not (Test-Path $Run1Metrics)) {
    Write-QLog "ABORT: $Run1Metrics not found -- run 1 did not finish; nothing else started"
    foreach ($k in @($State.Keys)) { $State[$k] = 'not started (queue aborted: run 1 metrics.json missing)' }
    Write-Status 'aborted: run 1 metrics.json missing'
    exit 1
}
Write-QLog 'run 1 metrics.json found; starting queue'

# ---- 3. the runs ------------------------------------------------------------------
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
Write-QLog ("queue finished: {0} failed" -f $nFail)
exit $(if ($nFail) { 2 } else { 0 })
