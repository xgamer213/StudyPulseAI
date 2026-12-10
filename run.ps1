$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating Python virtual environment..."
    python -m venv .venv
    & $VenvPython -m pip install -r requirements-local.txt
}

Write-Host "Starting StudyPulse AI at http://127.0.0.1:8000 ..."
Start-Process "http://127.0.0.1:8000"
& $VenvPython -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
