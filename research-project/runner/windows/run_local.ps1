$ErrorActionPreference = 'Stop'
$env:PYTHONUNBUFFERED = '1'
$env:MPLBACKEND = 'Agg'
$project = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$runtime = Join-Path $project 'research/execution/runtime/local-rtx2060'
$python = Join-Path $runtime 'venv/Scripts/python.exe'
$evaluate = Join-Path $PSScriptRoot 'evaluate_local.py'
$reference = 'debt_collection__laya_ce__17'
$probe = Join-Path $runtime "probe-$reference.json"

Set-Location -LiteralPath $project
$readyPath = 'venv/Lib/site-packages/laya-*.dist-info/direct_url.json'
$ready = Join-Path $runtime $readyPath
$deadline = (Get-Date).AddHours(1)
Write-Output 'Waiting for the pinned Windows CUDA environment.'
while (-not (Test-Path $ready)) {
    if ((Get-Date) -ge $deadline) {
        throw 'The CUDA environment did not finish installing. Check setup before restarting.'
    }
    Start-Sleep -Seconds 15
}

& $python $evaluate --check-cuda
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$passed = (Test-Path -LiteralPath $probe) -and (Get-Content -LiteralPath $probe -Raw | ConvertFrom-Json).parity_passed
if (-not $passed) {
    & $python $evaluate --probe $reference --wait-for-weights
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $python $evaluate --wait-for-weights
exit $LASTEXITCODE
