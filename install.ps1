# Ember one-command installer (Windows PowerShell).
#
#   irm https://raw.githubusercontent.com/Sami001-OG/ember-agent/main/install.ps1 | iex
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
$ErrorActionPreference = "Stop"

$RepoUrl    = if ($env:EMBER_REPO_URL)    { $env:EMBER_REPO_URL }    else { "https://github.com/Sami001-OG/ember-agent.git" }
$DefaultRepo = "https://github.com/Sami001-OG/ember-agent.git"
$ArchiveUrl = "https://github.com/Sami001-OG/ember-agent/archive/refs/heads/main.zip"
$InstallDir = if ($env:EMBER_INSTALL_DIR) { $env:EMBER_INSTALL_DIR }
              elseif ($env:LOCALAPPDATA)  { Join-Path $env:LOCALAPPDATA "Programs\EmberAgent" }
              else                        { Join-Path $HOME "EmberAgent" }
$BinDir     = if ($env:EMBER_BIN_DIR)     { $env:EMBER_BIN_DIR }     else { Join-Path $InstallDir "bin" }
$Venv       = Join-Path $InstallDir ".venv"
$VenvPython = Join-Path $Venv "Scripts\python.exe"

function Log([string]$Msg) { Write-Host "[ember] $Msg" }
function Die([string]$Msg) { throw "[ember] ERROR: $Msg" }

function Invoke-Py([string[]]$Rest) {
    # Run the selected interpreter (with any launcher prefix such as `py -3`).
    if ($script:PyPre.Count -gt 0) { & $script:PyExe $script:PyPre[0] @Rest }
    else { & $script:PyExe @Rest }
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

$script:PyExe = $null
$script:PyPre = @()
foreach ($candidate in @(
        @{ Exe = "py";     Pre = @("-3") },
        @{ Exe = "python"; Pre = @() })) {
    if (Get-Command $candidate.Exe -ErrorAction SilentlyContinue) {
        $script:PyExe = $candidate.Exe
        $script:PyPre = $candidate.Pre
        if (Test-PythonVersion) { break }
        $script:PyExe = $null; $script:PyPre = @()
    }
}
if (-not $script:PyExe) {
    Die ("Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/ " +
         "(the py launcher or 'Add python.exe to PATH' both work), then re-run this command.")
}
Log "Using $(Invoke-Py @('--version') 2>$null)"

function Get-InstallFromZip([string]$Dest) {
    # Download the GitHub archive and copy its contents over $Dest,
    # preserving an existing .env.
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("ember-install-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmp -Force | Out-Null
    try {
        $zip = Join-Path $tmp "ember.zip"
        Invoke-WebRequest -Uri $ArchiveUrl -OutFile $zip -UseBasicParsing
        $extract = Join-Path $tmp "src"
        Expand-Archive -Path $zip -DestinationPath $extract -Force
        $root = Get-ChildItem -Path $extract -Directory | Select-Object -First 1
        if (-not $root) { $root = Get-Item $extract }
        New-Item -ItemType Directory -Path $Dest -Force | Out-Null
        Get-ChildItem -Path $root.FullName -Force | Where-Object { $_.Name -ne ".env" } | ForEach-Object {
            Copy-Item -Path $_.FullName -Destination $Dest -Recurse -Force
        }
    } finally {
        Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# ----------------------------------------------------------------- source ---
$parent = Split-Path -Parent $InstallDir
if ($parent) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
$hasGit = [bool](Get-Command git -ErrorAction SilentlyContinue)
if (Test-Path (Join-Path $InstallDir ".git")) {
    if (-not $hasGit) { Die "git is required to update an existing installation. Install git, then re-run." }
    Log "Updating existing Ember installation in $InstallDir ..."
    & git -C $InstallDir pull --ff-only --quiet
    if ($LASTEXITCODE -ne 0) { Die "git pull failed (see output above)." }
} elseif (Test-Path (Join-Path $InstallDir "pyproject.toml")) {
    Log "Refreshing existing Ember installation in $InstallDir ..."
    if ($RepoUrl -ne $DefaultRepo) { Die "A custom EMBER_REPO_URL needs git to update. Install git, then re-run." }
    Get-InstallFromZip $InstallDir
} elseif ((Test-Path $InstallDir) -and (Get-ChildItem -Path $InstallDir -Force | Select-Object -First 1)) {
    Die "$InstallDir already exists and is not an Ember installation. Choose another folder with EMBER_INSTALL_DIR."
} elseif ($hasGit) {
    Log "Downloading Ember from $RepoUrl ..."
    & git clone --depth 1 --quiet $RepoUrl $InstallDir
    if ($LASTEXITCODE -ne 0) { Die "git clone failed (see output above)." }
} elseif ($RepoUrl -eq $DefaultRepo) {
    Log "Downloading Ember archive ..."
    Get-InstallFromZip $InstallDir
} else {
    Die "git is required for a custom EMBER_REPO_URL. Install git, then re-run."
}

# ------------------------------------------------------------------- venv ---
if (-not (Test-Path $VenvPython)) {
    Log "Creating virtual environment ..."
    Invoke-Py @("-m", "venv", $Venv)
    if ($LASTEXITCODE -ne 0) { Die "Creating the virtual environment failed (see output above)." }
}
Log "Installing Ember (this can take a minute) ..."
& $VenvPython -m pip install --quiet --upgrade pip
if ($LASTEXITCODE -ne 0) { Die "Upgrading pip failed (see output above)." }
& $VenvPython -m pip install --quiet $InstallDir
if ($LASTEXITCODE -ne 0) { Die "Installing Ember failed (see output above)." }

$envExample = Join-Path $InstallDir ".env.example"
$envFile = Join-Path $InstallDir ".env"
if (-not (Test-Path $envFile) -and (Test-Path $envExample)) {
    Copy-Item -Path $envExample -Destination $envFile
    Log "Created $envFile from .env.example (add your API key there, or run: ember connect)"
}

# --------------------------------------------------------------- launcher ---
New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
$emberExe = Join-Path $Venv "Scripts\ember.exe"
$launcher = Join-Path $BinDir "ember.cmd"
@"
@echo off
rem Ember launcher, created by install.ps1 - do not edit by hand.
if exist "$emberExe" (
    "$emberExe" %*
) else (
    "$VenvPython" -m my_agent.main %*
)
exit /b %ERRORLEVEL%
"@ | Set-Content -Path $launcher -Encoding ASCII

# ------------------------------------------------------------------- PATH ---
$userPath = [Environment]::GetEnvironmentVariable("PATH", "User")
$entries = @()
if ($userPath) { $entries = $userPath -split ";" | Where-Object { $_ } }
if ($entries -notcontains $BinDir) {
    [Environment]::SetEnvironmentVariable("PATH", (($BinDir) + ";" + ($entries -join ";")).TrimEnd(";"), "User")
    Log "Added $BinDir to your user PATH."
}
$env:PATH = "$BinDir;$env:PATH"

# ----------------------------------------------------------------- verify ---
& $launcher --version | Out-Null
if ($LASTEXITCODE -ne 0) { Die "Installation finished but 'ember --version' failed. See the output above." }
Log "Installed Ember."
Log ""
Log "Next steps:"
Log "  1. Open a new PowerShell terminal (PATH updates apply to new terminals)."
Log "  2. ember doctor            # check your setup"
Log "  3. ember connect           # add your provider API key"
Log "  4. cd <your-project>; ember"
