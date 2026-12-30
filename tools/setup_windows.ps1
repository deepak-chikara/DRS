param(
    [switch]$Dev,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

function Invoke-Python {
    param([string[]]$Arguments)
    & $Python @Arguments
}

$versionText = Invoke-Python @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")
$parts = $versionText.Trim().Split(".") | ForEach-Object { [int]$_ }

if ($parts[0] -ne 3 -or $parts[1] -lt 11 -or $parts[1] -ge 15) {
    throw "Unsupported Python $versionText. Install Python 3.11, 3.12, 3.13, or 3.14, then rerun: .\tools\setup_windows.ps1"
}

if (-not (Test-Path ".venv")) {
    Invoke-Python @("-m", "venv", ".venv")
}

$venvPython = Join-Path ".venv" "Scripts\python.exe"
& $venvPython -m pip install --upgrade pip setuptools wheel
& $venvPython -m pip install -r requirements.txt

if ($Dev) {
    & $venvPython -m pip install -r requirements-dev.txt
}

Write-Host ""
Write-Host "Setup complete."
Write-Host "Activate with: .\.venv\Scripts\Activate.ps1"
Write-Host "Run with:      python main.py"
