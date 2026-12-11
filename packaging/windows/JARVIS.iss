#ifndef MyAppVersion
  #error Pass /DMyAppVersion=<VERSION> when compiling this installer.
#endif

[Setup]
AppId={{2A9C8DA2-57C0-4A1A-9C9A-88427A5DB30A}
AppName=J.A.R.V.I.S.
AppVersion={#MyAppVersion}
AppPublisher=J.A.R.V.I.S. Project
DefaultDirName={localappdata}\Programs\JARVIS
DefaultGroupName=JARVIS
UninstallDisplayName=J.A.R.V.I.S.
UninstallDisplayIcon={app}\JARVIS.exe
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
OutputDir=..\..\release
OutputBaseFilename=JARVIS-{#MyAppVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"; Flags: unchecked

[Files]
Source: "..\..\dist\JARVIS\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\J.A.R.V.I.S."; Filename: "{app}\JARVIS.exe"
Name: "{autodesktop}\J.A.R.V.I.S."; Filename: "{app}\JARVIS.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\JARVIS.exe"; Description: "Launch J.A.R.V.I.S."; Flags: postinstall skipifsilent nowait
