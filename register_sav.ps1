# Makes .sav / .zsav / .por files open in SAV Viewer when double-clicked (current user only).
# Undo with: .\register_sav.ps1 -Remove
param([switch]$Remove)

$dir    = $PSScriptRoot
$progId = "SavViewer.Data"
$cls    = "HKCU:\Software\Classes"
$exts   = ".sav", ".zsav", ".por"

if ($Remove) {
    Remove-Item "$cls\$progId" -Recurse -ErrorAction SilentlyContinue
    foreach ($e in $exts) {
        if ((Get-ItemProperty "$cls\$e" -ErrorAction SilentlyContinue).'(default)' -eq $progId) {
            Set-ItemProperty "$cls\$e" -Name "(default)" -Value ""
        }
        Remove-ItemProperty "$cls\$e\OpenWithProgids" -Name $progId -ErrorAction SilentlyContinue
    }
    Write-Host "SAV Viewer file association removed."
} else {
    $exe = "$dir\.venv\Scripts\pythonw.exe"
    if (-not (Test-Path $exe)) { throw "Missing $exe - recreate the venv first." }
    New-Item "$cls\$progId\shell\open\command" -Force | Out-Null
    Set-ItemProperty "$cls\$progId" -Name "(default)" -Value "Statistics data file (.sav)"
    New-Item "$cls\$progId\DefaultIcon" -Force | Out-Null
    Set-ItemProperty "$cls\$progId\DefaultIcon" -Name "(default)" -Value "$env:SystemRoot\System32\imageres.dll,2"
    Set-ItemProperty "$cls\$progId\shell\open\command" -Name "(default)" `
        -Value "`"$exe`" `"$dir\sav_viewer.py`" `"%1`""
    foreach ($e in $exts) {
        New-Item "$cls\$e\OpenWithProgids" -Force | Out-Null
        Set-ItemProperty "$cls\$e" -Name "(default)" -Value $progId
        New-ItemProperty "$cls\$e\OpenWithProgids" -Name $progId -Value "" -PropertyType String -Force | Out-Null
    }
    Write-Host "SAV Viewer registered for $($exts -join ', ')."
}

# Another statistics program chosen via 'Always use this app' overrides the above.
foreach ($e in $exts) {
    $uc = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\$e\UserChoice"
    $p  = (Get-ItemProperty $uc -ErrorAction SilentlyContinue).ProgId
    if ($p) { Write-Host "Note: $e has a saved 'Always use' choice: $p" }
}

Add-Type -Namespace W -Name S -MemberDefinition '[DllImport("shell32.dll")] public static extern void SHChangeNotify(int e,int f,System.IntPtr a,System.IntPtr b);'
[W.S]::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)
