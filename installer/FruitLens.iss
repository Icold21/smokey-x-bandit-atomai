; Inno Setup script for Fruit Lens.
;
; This is a small bootstrapper installer: it copies the application source,
; recipe books, thresholds and the shipping checkpoint, then optionally runs
; scripts\install_windows.ps1 to create .venv and install PyTorch/PyQt.
; Dependencies are not bundled because a CUDA PyTorch build is several GB.
;
; Build:
;   iscc installer\FruitLens.iss
; Result:
;   dist\FruitLens-Setup.exe

#define MyAppName "Fruit Lens"
#define MyAppVersion "1.1"
#define MyAppPublisher "Smokey X Bandit"
#define MyAppExeName "FruitLens.bat"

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
LicenseFile=..\LICENSE

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "deps"; Description: "Install Python dependencies now (recommended, several GB)"; GroupDescription: "First launch:"; Flags: checkedonce

[Files]
Source: "..\app\*"; DestDir: "{app}\app"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__\*,*.pyc"
Source: "..\leaderboard\*"; DestDir: "{app}\leaderboard"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__\*,*.pyc"
Source: "..\scripts\*"; DestDir: "{app}\scripts"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__\*,*.pyc"
Source: "..\data\recipes\*.json"; DestDir: "{app}\data\recipes"; Flags: ignoreversion
Source: "..\results\*.json"; DestDir: "{app}\results"; Flags: ignoreversion
Source: "..\requirements-app.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\FruitLens.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\INSTALL.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\USAGE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\runs\rfdetr\fruit-rfdetr-m-v2\checkpoint_best_total.pth"; DestDir: "{app}\runs\rfdetr\fruit-rfdetr-m-v2"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\scripts\install_windows.ps1"" -NoShortcut"; WorkingDir: "{app}"; StatusMsg: "Installing Python dependencies (venv, PyTorch, PyQt)..."; Flags: waituntilterminated; Tasks: deps
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent; Tasks: deps

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"
