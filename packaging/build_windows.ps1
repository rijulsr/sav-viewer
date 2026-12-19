# Build the Windows app folder and installer.
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 [-Python path\to\python.exe] [-SkipInstaller]
# Needs: pip install -r requirements.txt pyinstaller   and Inno Setup 6 (for the installer).
# Output: dist\SAVViewer\ (portable folder) and dist\installers\SAVViewer-<version>-windows-x64-setup.exe
param(
    [string]$Python = "",
    [switch]$SkipInstaller
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not $Python) {
    $venv = Join-Path $Root ".venv\Scripts\python.exe"
    $Python = if (Test-Path $venv) { $venv } else { "python" }
}
$Version = (Select-String -Path "savviewer\__init__.py" -Pattern '__version__ = "([^"]+)"').Matches[0].Groups[1].Value
Write-Host "Building SAV Viewer $Version with $Python"

& $Python packaging\collect_licenses.py
if ($LASTEXITCODE) { throw "collect_licenses failed" }
& $Python -m PyInstaller packaging\savviewer.spec --noconfirm --clean --log-level WARN
if ($LASTEXITCODE) { throw "PyInstaller failed" }

# Smoke test the frozen program (it is a windowed exe, so it reports through a log file)
$log = Join-Path $env:TEMP "savviewer-selftest.log"
Remove-Item $log -ErrorAction SilentlyContinue
$p = Start-Process -FilePath "dist\SAVViewer\SAVViewer.exe" -ArgumentList "--selftest" -Wait -PassThru
if (Test-Path $log) { Get-Content $log }
if ($p.ExitCode -ne 0) { throw "Frozen app self-test failed (exit $($p.ExitCode))" }

if ($SkipInstaller) { return }
$iscc = @(
    (Get-Command iscc.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source),
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 not found (winget install JRSoftware.InnoSetup)" }
& $iscc "/DAppVersion=$Version" /Q packaging\windows\savviewer.iss
if ($LASTEXITCODE) { throw "Inno Setup failed" }
Get-ChildItem dist\installers\*.exe | ForEach-Object { "{0}  {1:N1} MB" -f $_.FullName, ($_.Length / 1MB) }
