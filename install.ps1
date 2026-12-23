# Ember one-command installer (Windows PowerShell).
#
#   irm https://raw.githubusercontent.com/Sami001-OG/ember-agent/v0.2.1/install.ps1 | iex
#
# Downloads Ember into a per-user folder, creates an isolated virtual
# environment, installs the package, puts `ember` on your PATH, seeds a
# `.env` from `.env.example`, and verifies the result. No admin rights,
# no prompts.
#
# Overrides (environment variables):
#   EMBER_REPO_URL     git URL to clone (default: the public ember-agent repo)
#   EMBER_INSTALL_DIR  install folder (default: %LOCALAPPDATA%\Programs\EmberAgent)
#   EMBER_BIN_DIR      folder for the `ember` launcher (default: <install>\bin)
& {
$ErrorActionPreference = "Stop"

$RepoUrl    = if ($env:EMBER_REPO_URL)    { $env:EMBER_REPO_URL }    else { "https://github.com/Sami001-OG/ember-agent.git" }
$DefaultRepo = "https://github.com/Sami001-OG/ember-agent.git"
$Tag = "v0.2.1"
$ArchiveUrl = "https://github.com/Sami001-OG/ember-agent/archive/refs/tags/$Tag.zip"
$InstallDir = if ($env:EMBER_INSTALL_DIR) { $env:EMBER_INSTALL_DIR }
              elseif ($env:LOCALAPPDATA)  { Join-Path $env:LOCALAPPDATA "Programs\EmberAgent" }
              else                        { Join-Path $HOME "EmberAgent" }
$BinDir     = if ($env:EMBER_BIN_DIR)     { $env:EMBER_BIN_DIR }     else { Join-Path $InstallDir "bin" }
$InstallDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallDir)
$BinDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BinDir)
$Venv       = Join-Path $InstallDir ".venv"
$VenvPython = Join-Path $Venv "Scripts\python.exe"

function Log([string]$Msg) { Write-Host "[ember] $Msg" }
function Die([string]$Msg) { throw "[ember] ERROR: $Msg" }

function Invoke-Py([string[]]$Rest) {
    # Run the selected interpreter (with any launcher prefix such as `py -3`).
    & $PyExe @PyPre @Rest
}

function Test-PythonVersion {
    # True only when the interpreter really reports Python >= 3.11
    # (the Microsoft Store python.exe stub reports nothing -> rejected).
    try { $out = Invoke-Py @("--version") 2>$null } catch { return $false }
    if ($LASTEXITCODE -ne 0 -or -not $out) { return $false }
    if ("$out" -match '^Python (\d+)\.(\d+)') {
        return ([int]$Matches[1] -gt 3) -or ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -ge 11)
    }
    return $false
}

$PyExe = $null
$PyPre = @()
foreach ($candidate in @(
        @{ Exe = "py";     Pre = @("-3") },
        @{ Exe = "python"; Pre = @() })) {
    if (Get-Command $candidate.Exe -ErrorAction SilentlyContinue) {
        $PyExe = $candidate.Exe
        $PyPre = $candidate.Pre
        if (Test-PythonVersion) { break }
        $PyExe = $null; $PyPre = @()
    }
}
if (-not $PyExe) {
    Die ("Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/ " +
         "(the py launcher or 'Add python.exe to PATH' both work), then re-run this command.")
}
Log "Using $(Invoke-Py @('--version') 2>$null)"

# ----------------------------------------------------------------- source ---
$marker = Join-Path $InstallDir ".ember-install"
$partialMarker = Join-Path $InstallDir ".ember-install.partial"
if ((Test-Path -LiteralPath $InstallDir) -and !(Test-Path -LiteralPath $marker) -and
    !(Test-Path -LiteralPath $partialMarker) -and
    !(Test-Path -LiteralPath (Join-Path $InstallDir "my_agent\main.py")) -and
    (Get-ChildItem -LiteralPath $InstallDir -Force | Select-Object -First 1)) {
    Die "$InstallDir already exists and is not an Ember installation. Choose another folder with EMBER_INSTALL_DIR."
}
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("ember-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
$oldPrompt = $env:GIT_TERMINAL_PROMPT
try {
$env:GIT_TERMINAL_PROMPT = "0"
$source = Join-Path $tmp "clone"
$cloned = $false
if (Get-Command git -ErrorAction SilentlyContinue) {
    try {
        if ($RepoUrl -ceq $DefaultRepo) {
            & git clone --depth 1 --quiet --branch $Tag -- $RepoUrl $source
            if ($LASTEXITCODE -eq 0) {
                & git -C $source describe --tags --exact-match --match $Tag HEAD | Out-Null
                $cloned = $LASTEXITCODE -eq 0
            }
        } else {
            & git clone --depth 1 --quiet -- $RepoUrl $source
            $cloned = $LASTEXITCODE -eq 0
        }
    } catch { $cloned = $false }
}
if (!$cloned) {
    if ($RepoUrl -cne $DefaultRepo) { Die "Custom repository clone failed." }
    Log "Git unavailable or clone failed; downloading the $Tag archive ..."
    $zip = Join-Path $tmp "ember.zip"
    Invoke-WebRequest -Uri $ArchiveUrl -OutFile $zip -UseBasicParsing
    $extract = Join-Path $tmp "archive"
    Expand-Archive -LiteralPath $zip -DestinationPath $extract
    $roots = @(Get-ChildItem -LiteralPath $extract -Directory)
    if ($roots.Count -ne 1) { Die "Unexpected archive layout." }
    $source = $roots[0].FullName
}
if (!(Test-Path -LiteralPath (Join-Path $source "pyproject.toml")) -or
    !(Test-Path -LiteralPath (Join-Path $source "my_agent\main.py"))) {
    Die "Downloaded source is missing Ember package files."
}
New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
if (!(Test-Path -LiteralPath $partialMarker)) { New-Item -ItemType File -Path $partialMarker | Out-Null }

# ------------------------------------------------------------------- venv ---
function Test-VenvReady {
    if (-not (Test-Path -LiteralPath (Join-Path $Venv "pyvenv.cfg"))) { return $false }
    if (-not (Test-Path -LiteralPath $VenvPython)) { return $false }
    try {
        # Verify the interpreter belongs to this venv (not the host) and has pip.
        & $VenvPython -c "import sys; raise SystemExit(0 if sys.prefix != sys.base_prefix else 1)" 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) { return $false }
        & $VenvPython -m pip --version 2>$null | Out-Null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}
# Refuse a linked/reparse .venv before any readiness probe can execute through it.
$venvItem = Get-Item -LiteralPath $Venv -Force -ErrorAction SilentlyContinue
if ($venvItem -and (($venvItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)) {
    Die "$Venv is a symlink or reparse point; refusing to modify or follow it. Move it aside and re-run."
}
if (-not (Test-VenvReady)) {
    if ($venvItem) {
        if (-not $venvItem.PSIsContainer) {
            Die "$Venv exists but is not a directory; refusing to modify it. Move it aside and re-run."
        }
        $venvHasPython = Test-Path -LiteralPath $VenvPython
        $venvHasConfig = Test-Path -LiteralPath (Join-Path $Venv "pyvenv.cfg")
        $venvEmpty = -not (Get-ChildItem -LiteralPath $Venv -Force | Select-Object -First 1)
        if (-not ($venvHasPython -or $venvHasConfig -or $venvEmpty)) {
            Die "$Venv exists but is not a recognizable virtual environment; refusing to modify it. Move it aside and re-run."
        }
        # Repair in place without --clear so unrelated files and any previous
        # environment contents are preserved if creation fails.
        Log "Existing virtual environment is incomplete; repairing in place ..."
    } else {
        Log "Creating virtual environment ..."
    }
    Invoke-Py @("-m", "venv", $Venv)
    if ($LASTEXITCODE -ne 0) {
        Die "Creating or repairing the virtual environment failed (see output above). Install Python's venv/ensurepip support and re-run; existing files in $Venv were left in place."
    }
    if (-not (Test-VenvReady)) {
        Die "The virtual environment at $Venv is missing pip or unusable. Install Python's venv/ensurepip support and re-run; existing files in $Venv were left in place."
    }
}
Log "Installing Ember (this can take a minute) ..."
& $VenvPython -m pip install --quiet $source
if ($LASTEXITCODE -ne 0) { Die "Installing Ember failed (see output above). Existing settings are kept; re-run this installer to retry." }

$envExample = Join-Path $source ".env.example"
$envFile = Join-Path $InstallDir ".env"
if (-not (Test-Path -LiteralPath $envFile) -and (Test-Path -LiteralPath $envExample)) {
    Copy-Item -LiteralPath $envExample -Destination $envFile
    Log "Created $envFile from .env.example (add your API key there, or run: ember connect)"
}
} finally {
    $env:GIT_TERMINAL_PROMPT = $oldPrompt
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

# --------------------------------------------------------------- launcher ---
New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
$launcher = Join-Path $BinDir "ember.cmd"
$cmdDir = $InstallDir.Replace('%', '%%')
@"
@echo off
setlocal DisableDelayedExpansion
rem Ember launcher, created by install.ps1 - do not edit by hand.
set "EMBER_INSTALL_DIR=$cmdDir"
if not exist "%EMBER_INSTALL_DIR%\.venv\Scripts\ember.exe" goto fallback
"%EMBER_INSTALL_DIR%\.venv\Scripts\ember.exe" %*
exit /b %ERRORLEVEL%
:fallback
"%EMBER_INSTALL_DIR%\.venv\Scripts\python.exe" -I -m my_agent.main %*
exit /b %ERRORLEVEL%
"@ | Set-Content -LiteralPath $launcher -Encoding OEM

$version = & $launcher --version
if ($LASTEXITCODE -ne 0) { Die "Ember verification failed." }
if ($RepoUrl -ceq $DefaultRepo -and "$version " -notlike "Ember $($Tag.Substring(1)) *") {
    Die "Expected Ember $Tag; check the downloaded package."
}
if (!(Test-Path -LiteralPath $marker)) { New-Item -ItemType File -Path $marker | Out-Null }
Remove-Item -LiteralPath $partialMarker -Force -ErrorAction SilentlyContinue

# ------------------------------------------------------------------- PATH ---
$userPath = [Environment]::GetEnvironmentVariable("PATH", "User")
$entries = @()
if ($userPath) { $entries = $userPath -split ";" | Where-Object { $_ } }
if ($entries -notcontains $BinDir) {
    [Environment]::SetEnvironmentVariable("PATH", (($BinDir) + ";" + ($entries -join ";")).TrimEnd(";"), "User")
    Log "Added $BinDir to your user PATH."
}
if (($env:PATH -split ";") -notcontains $BinDir) { $env:PATH = "$BinDir;$env:PATH" }

# ----------------------------------------------------------------- verify ---
Log "Installed $version"
Log ""
Log "Next steps:"
Log "  1. Open a new PowerShell terminal (PATH updates apply to new terminals)."
Log "  2. ember doctor            # check your setup"
Log "  3. ember connect           # add your provider API key"
Log "  4. cd <your-project>; ember"
}
