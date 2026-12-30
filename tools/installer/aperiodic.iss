; For Inno Setup, called by build.py with /DVersion= and /DDist=
[Setup]
AppId={{6E0B7D57-7F1D-4C86-9C6B-3A2B8E0F5D21}
AppName=Aperiodic
AppVersion={#Version}
DefaultDirName={autopf}\Aperiodic
DefaultGroupName=Aperiodic
PrivilegesRequired=lowest
OutputDir={#Dist}
OutputBaseFilename=Aperiodic-{#Version}-windows-setup
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible

[Files]
Source: "{#Dist}\Aperiodic\*"; DestDir: "{app}"; Flags: recursesubdirs

[Icons]
Name: "{group}\Aperiodic"; Filename: "{app}\Aperiodic.exe"
Name: "{autodesktop}\Aperiodic"; Filename: "{app}\Aperiodic.exe"; Tasks: desktop

[Tasks]
Name: desktop; Description: "A symbol on the desktop"; Flags: unchecked
