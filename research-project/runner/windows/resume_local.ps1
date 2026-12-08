$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$root = Join-Path $project 'research/execution/runtime/local-rtx2060'

function Start-LocalJob($file, $log, $program, $arguments, $scriptArguments = @()) {
    $script = Join-Path $PSScriptRoot $file
    $legacyScript = Join-Path $root $file
    if ($processes | Where-Object { $_.CommandLine -like "*$script*" -or $_.CommandLine -like "*$legacyScript*" }) {
        Write-Output "$file is already running."
        return
    }
    foreach ($suffix in @('.log', '.error.log')) {
        $path = Join-Path $root "$log$suffix"
        if (Test-Path -LiteralPath $path) {
            $stamp = Get-Date -Format 'yyyyMMdd-HHmmssfff'
            Move-Item -LiteralPath $path -Destination (Join-Path $root "$log-$stamp$suffix")
        }
    }
    $job = Start-Process -FilePath $program -ArgumentList ($arguments + @('"' + $script + '"') + $scriptArguments) `
        -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $root "$log.log") `
        -RedirectStandardError (Join-Path $root "$log.error.log")
    Write-Output "Started $file as PID $($job.Id)."
}

$mutex = New-Object System.Threading.Mutex($false, 'Local\CFPBResearchResume')
$locked = $false
try {
    try { $locked = $mutex.WaitOne(10000) }
    catch [System.Threading.AbandonedMutexException] { $locked = $true }
    if (-not $locked) { throw 'Another launch is in progress.' }
    $processes = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='powershell.exe'"
    $python = Join-Path $root 'cpu-venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $python)) { throw "Local Python is missing at $python" }
    if (Test-Path -LiteralPath (Join-Path $root 'paper-results/COMPLETE.json')) {
        Write-Output 'The paper results are already available.'
        return
    }
    Start-LocalJob 'fetch_weights.py' 'download' $python @('-u')
    Start-LocalJob 'run_local.ps1' 'worker' 'powershell.exe' @('-NoProfile', '-File')
    Start-LocalJob 'paper_bundle.py' 'bundle' $python @('-u') @('--wait')
} finally {
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
