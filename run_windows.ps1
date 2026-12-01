$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$setupTemp = Join-Path $PSScriptRoot '.install-temp'
New-Item -ItemType Directory -Force -Path $setupTemp | Out-Null
$env:TEMP = $setupTemp
$env:TMP = $setupTemp

if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'frontend\dist\index.html'))) {
    throw 'The built frontend is missing: frontend\dist\index.html'
}

$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) {
        foreach ($version in @('3.14','3.13','3.12','3.11')) {
            & py ("-" + $version) -m venv (Join-Path $PSScriptRoot '.venv') 2>$null
            if ($LASTEXITCODE -eq 0) { break }
        }
    }
    if (-not (Test-Path -LiteralPath $venvPython)) {
        $python = Get-Command python -ErrorAction SilentlyContinue
        if (-not $python) { throw 'Install Python 3.11 or newer, then run this launcher again.' }
        $versionText = & $python.Source --version 2>&1
        if ($versionText -notmatch 'Python 3\.(11|12|13|14)\.') { throw 'Python 3.11 through 3.14 is required. Install one of these versions and try again.' }
        & $python.Source -m venv (Join-Path $PSScriptRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python environment. Install Python 3.11 or newer and try again.' }
    }
}

if (-not (Test-Path -LiteralPath $venvPython)) { throw 'Python environment setup did not complete.' }
& $venvPython -m pip --version *> $null
if ($LASTEXITCODE -ne 0) {
    & $venvPython -m ensurepip --upgrade --default-pip
    if ($LASTEXITCODE -ne 0) { throw 'Could not initialize pip in the Python environment.' }
}
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Could not update pip.' }
& $venvPython -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Backend dependency installation failed. Check the internet connection and install Python 3.12 if this Python version has no compatible PyTorch wheel.' }

Write-Host ''
Write-Host 'Starting Temporal Graph Attack Detection at http://127.0.0.1:8000'
Write-Host 'Keep this window open while using the app. Press Ctrl+C to stop it.'
Write-Host ''
& $venvPython -m uvicorn app.main:app --app-dir (Join-Path $PSScriptRoot 'backend') --host 127.0.0.1 --port 8000
