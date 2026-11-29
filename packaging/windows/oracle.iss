; Inno Setup script: builds ORACLE-Setup.exe from the PyInstaller output in dist\ORACLE.
; Per-user install: no administrator rights needed.
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{6E0F5D3C-3A4B-4C1E-9B7A-5C1E0A7E0001}
AppName=ORACLE
AppVersion={#AppVersion}
AppVerName=ORACLE {#AppVersion}
AppPublisher=ORACLE
DefaultDirName={localappdata}\Programs\ORACLE
DefaultGroupName=ORACLE
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\..\dist
OutputBaseFilename=ORACLE-Setup
SetupIconFile=..\icon.ico
UninstallDisplayIcon={app}\ORACLE.exe
UninstallDisplayName=ORACLE
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\..\dist\ORACLE\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\ORACLE"; Filename: "{app}\ORACLE.exe"
Name: "{autodesktop}\ORACLE"; Filename: "{app}\ORACLE.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ORACLE.exe"; Description: "Launch ORACLE"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    Data := ExpandConstant('{localappdata}\ORACLE');
    if DirExists(Data) then
      { SuppressibleMsgBox: silent uninstalls answer No and keep the data }
      if SuppressibleMsgBox('Also remove ORACLE''s downloaded reasoning runtime, settings and logs?' + #13#10 + Data,
                mbConfirmation, MB_YESNO, IDNO) = IDYES then
        DelTree(Data, True, True, True);
  end;
end;
