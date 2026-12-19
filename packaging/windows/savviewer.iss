; Inno Setup script for the SAV Viewer Windows installer.
; Built by packaging\build_windows.ps1 after PyInstaller has produced dist\SAVViewer\.
; Installs per user by default (no administrator rights needed); users may choose all-users.

#define AppName "SAV Viewer"
#define ExeName "SAVViewer.exe"
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{B85F473C-94EF-4826-BB43-EB1CE214788B}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=The SAV Viewer authors
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\..\LICENSE
SetupIconFile=..\icon.ico
UninstallDisplayIcon={app}\{#ExeName}
UninstallDisplayName={#AppName}
OutputDir=..\..\dist\installers
OutputBaseFilename=SAVViewer-{#AppVersion}-windows-x64-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesAssociations=yes
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "assoc"; Description: "Open .sav, .zsav and .por data files with {#AppName}"; GroupDescription: "File associations:"

[Files]
Source: "..\..\dist\SAVViewer\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#ExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#ExeName}"; Tasks: desktopicon

[Registry]
; Own ProgID (distinct from the SavViewer.Data one that register_sav.ps1 creates for a source checkout)
Root: HKA; Subkey: "Software\Classes\SAVViewer.DataFile"; ValueType: string; ValueName: ""; ValueData: "Statistics data file"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\SAVViewer.DataFile\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#ExeName},0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\SAVViewer.DataFile\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#ExeName}"" ""%1"""; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.sav\OpenWithProgids"; ValueType: string; ValueName: "SAVViewer.DataFile"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.zsav\OpenWithProgids"; ValueType: string; ValueName: "SAVViewer.DataFile"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.por\OpenWithProgids"; ValueType: string; ValueName: "SAVViewer.DataFile"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assoc
; Become the default only where no other program has claimed the extension yet. No uninsdeletevalue:
; it would also delete a default that another program set; [Code] below removes only our own.
Root: HKA; Subkey: "Software\Classes\.sav"; ValueType: string; ValueName: ""; ValueData: "SAVViewer.DataFile"; Flags: createvalueifdoesntexist; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.zsav"; ValueType: string; ValueName: ""; ValueData: "SAVViewer.DataFile"; Flags: createvalueifdoesntexist; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.por"; ValueType: string; ValueName: ""; ValueData: "SAVViewer.DataFile"; Flags: createvalueifdoesntexist; Tasks: assoc
; "Open with" list entry
Root: HKA; Subkey: "Software\Classes\Applications\{#ExeName}"; ValueType: string; ValueName: "FriendlyAppName"; ValueData: "{#AppName}"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\Applications\{#ExeName}\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#ExeName}"" ""%1"""
Root: HKA; Subkey: "Software\Classes\Applications\{#ExeName}\SupportedTypes"; ValueType: string; ValueName: ".sav"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\{#ExeName}\SupportedTypes"; ValueType: string; ValueName: ".zsav"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\{#ExeName}\SupportedTypes"; ValueType: string; ValueName: ".por"; ValueData: ""

[Run]
Filename: "{app}\{#ExeName}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[Code]
// On uninstall, clear an extension's default only if it still points at our ProgID, so a default
// that another program (or a source checkout's register_sav.ps1) set is left alone.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Exts: array[0..2] of String;
  I: Integer;
  Val: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    Exts[0] := '.sav';
    Exts[1] := '.zsav';
    Exts[2] := '.por';
    for I := 0 to 2 do
      if RegQueryStringValue(HKA, 'Software\Classes\' + Exts[I], '', Val) and
         (CompareText(Val, 'SAVViewer.DataFile') = 0) then
        RegDeleteValue(HKA, 'Software\Classes\' + Exts[I], '');
  end;
end;
