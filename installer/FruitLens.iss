; Inno Setup script for Fruit Lens.
; Build the portable folder first:
;   powershell -File scripts\build_installer.ps1
; Then compile this file with Inno Setup 6:
;   iscc installer\FruitLens.iss
; The result is dist\FruitLens-Setup.exe. Do not commit the binary to git;
; attach it to a GitHub Release instead.

#define MyAppName "Fruit Lens"
#define MyAppVersion "1.0"
#define MyAppPublisher "Smokey X Bandit"
#define MyAppExeName "FruitLens.exe"

[Setup]
AppId={{8F2C1B7A-4D2E-4E7B-9C61-3A5D8E0F7B42}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\FruitLens
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=FruitLens-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\FruitLens\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
