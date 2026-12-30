<#
.SYNOPSIS
  Operator wrapper of the release gate (MVP-039, WS-05.19; D-25).

.DESCRIPTION
  Without -Rehearsal: the read-only preflight of scripts/test/release_gate.py, then the gate on the AWS staging host
  from the commit -Rev. The exit code is passed through: 0 passed, 1 failed, 3 the preflight stopped (D-25). A stop
  waits for the owner; the gate never falls back to local Docker.

  With -Rehearsal: the same archive of the commit, unpacked here and run twice on the local Docker. No AWS call. Its
  summary is labelled REHEARSAL and is never recorded as the gate result.

  Get the commit id with: git rev-parse HEAD

.EXAMPLE
  .\scripts\test\release_gate.ps1 -Rev <commit id> -Environment production
  .\scripts\test\release_gate.ps1 -Rev <commit id> -Environment production -TimeoutHours 48
  .\scripts\test\release_gate.ps1 -Rev <commit id> -Rehearsal
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern("^[0-9a-f]{40}$")]
    [string]$Rev,

    [ValidateSet("staging", "production")]
    [string]$Environment = "production",

    [switch]$Rehearsal,

    [string]$AwsProfile = "medcodex-local",

    # AWS ends the command after so many hours, and the gate has failed. This workstation must stay awake until the end.
    [ValidateRange(1, 48)]
    [int]$TimeoutHours = 24,

    # The interpreter with the dependencies of requirements-dev.lock (default: the repository's .venv).
    [string]$Python = "",

    # Where the archive and the results go.
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Python) { $Python = Join-Path $repo ".venv\Scripts\python.exe" }
# a rehearsal changes the folder, so a relative interpreter path is made absolute first
if (Test-Path -LiteralPath $Python) { $Python = (Resolve-Path -LiteralPath $Python).Path }
if (-not $Out) { $Out = Join-Path $HOME "solace-release" }

Push-Location $repo
try {
    if ($Rehearsal) {
        Write-Host "REHEARSAL on local Docker: this is never the gate result."
        & $Python scripts\test\release_gate.py archive --rev $Rev --out $Out
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        # a new folder each time, so that nothing of an earlier rehearsal is run or read
        $work = Join-Path $Out (Join-Path $Rev ("rehearsal-" + (Get-Date -Format "yyyyMMdd-HHmmss")))
        Expand-Archive -LiteralPath (Join-Path $Out "$Rev.zip") -DestinationPath $work
        Set-Location $work
        & $Python scripts\test\release_gate.py run --environment $Environment --runs 2 --out results --rev $Rev --rehearsal
        exit $LASTEXITCODE
    }
    & $Python scripts\test\release_gate.py preflight --profile $AwsProfile
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Python scripts\test\release_gate.py remote --rev $Rev --environment $Environment --profile $AwsProfile --out $Out --timeout-hours $TimeoutHours
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
