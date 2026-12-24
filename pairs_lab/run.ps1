# Windows convenience entry point. Run from any directory.
param(
    [string]$Config = "$PSScriptRoot/study.json",
    [string]$Out = "$PSScriptRoot/runs/$(Get-Date -Format yyyyMMdd-HHmmss)",
    [switch]$Test,
    [switch]$Verify,
    [switch]$Evaluate,
    [switch]$Stress,
    [switch]$CheckFuture
)
$ErrorActionPreference = "Stop"
if (([int]$Test.IsPresent + [int]$Verify.IsPresent + [int]$Evaluate.IsPresent) -gt 1 -or
    (($Verify -or $Test -or $Evaluate) -and ($Stress -or $CheckFuture))) {
    throw "Choose one command. Stress and CheckFuture apply only when creating a run."
}
$pythonCommand = Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
$exe = $pythonCommand.Source
if (!$exe -or $exe -match 'Microsoft\\WindowsApps\\python.exe$') {
    $node = Get-Command node -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($node -and $node.Source -match 'OpenAI\.CodexPrimaryRuntime') {
        $exe = Join-Path (Split-Path (Split-Path (Split-Path $node.Source))) 'python/python.exe'
    }
}
if (!$exe -or !(Test-Path -LiteralPath $exe)) { throw "Use a Python environment with pandas and numpy. See README.md." }
$target = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$plan = (Resolve-Path -LiteralPath $Config).Path
Push-Location (Split-Path $PSScriptRoot)
try {
    if ($Test) {
        & $exe -B -m unittest pairs_lab.test_lab -v
    } elseif ($Evaluate) {
        & $exe -B -m pairs_lab.evaluate $target --config $plan
    } elseif ($Verify) {
        & $exe -B -m pairs_lab.verify $target --config $plan
    } else {
        $params = @("-B", "-m", "pairs_lab", "--config", $plan, "--out", $target)
        if ($Stress) { $params += "--stress" }
        if ($CheckFuture) { $params += "--check-future" }
        & $exe @params
    }
    if ($LASTEXITCODE -ne 0) { throw "Pairs Lab failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
