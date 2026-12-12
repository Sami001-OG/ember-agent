$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path -LiteralPath $venvPython) {
    & $venvPython -m my_agent.main @args
    exit $LASTEXITCODE
}

if (Get-Command python -ErrorAction SilentlyContinue) {
    & python -m my_agent.main @args
    exit $LASTEXITCODE
}

if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 -m my_agent.main @args
    exit $LASTEXITCODE
}

Write-Error "Ember requires Python 3.11 or newer. Install it from https://www.python.org/downloads/ and reopen this terminal."
exit 1
