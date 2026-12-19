# One-time set-up on Windows: creates .venv, installs everything, runs the tests, adds samples.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Step([string]$Name, [scriptblock]$Command) {
    Write-Host "`n== $Name" -ForegroundColor Cyan
    # Some hosts treat any warning a program prints as an error. Only the exit code counts here.
    $ErrorActionPreference = "Continue"
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Name" }
}

$python = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }
Invoke-Step "Checking Python (3.10 or newer)" { & $python -c "import sys; sys.exit(sys.version_info < (3, 10))" }
if (-not (Test-Path .venv)) { Invoke-Step "Creating .venv" { & $python -m venv .venv } }
$venv = ".\.venv\Scripts\python.exe"
Invoke-Step "Updating pip" { & $venv -m pip install --quiet --upgrade pip }
Invoke-Step "Installing packages (a few minutes the first time)" { & $venv -m pip install --quiet -e ".[dev]" }
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
Invoke-Step "Running tests" { & $venv -m pytest -q }
Invoke-Step "Adding sample documents" { & $venv -m indicrecall.cli add examples }
Write-Host "`nReady. Start it with:  .\.venv\Scripts\indicrecall serve"
Write-Host "Then open http://127.0.0.1:8080"
