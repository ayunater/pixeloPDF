; Inno Setup 6 script for pixeloPDF.
; build-installer.bat builds dist\pixeloPDF\ with PyInstaller first, then compiles this file.
#define AppName "pixeloPDF"
#define AppExe  "pixeloPDF.exe"
#define VerHandle FileOpen("VERSION")
#define AppVersion Trim(FileRead(VerHandle))
#expr FileClose(VerHandle)

[Setup]
AppId={{5B0F2C8E-7A41-4E93-9C2D-6F1A8B3D7E05}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Ayush Pansare
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
OutputDir=dist
OutputBaseFilename=pixeloPDF-Setup
SetupIconFile=assets\pixelopdf.ico
UninstallDisplayIcon={app}\{#AppExe}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
; installs just for you (no admin prompt); the installer offers "for all users" as a choice
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesEnvironment=yes

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional shortcuts:"

[Files]
Source: "dist\pixeloPDF\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; PyInstaller puts data files under _internal. Only {app}\bin is added to PATH:
; a pixeloPDF.cmd next to pixeloPDF.exe would be shadowed by the windowed exe
; when CMD resolves the bare command pixeloPDF. From bin the shim finds
; pixeloPDF-cli.exe one folder up.
Source: "dist\pixeloPDF\_internal\pixeloPDF.cmd"; DestDir: "{app}\bin"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Registry]
; Let `pixeloPDF` resolve from any new Command Prompt. Existing terminals keep
; their old PATH, but Settings shows the full quoted launcher path when needed.
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}\bin"; Check: NeedsAddPath('{app}\bin')

[Run]
Filename: "{app}\{#AppExe}"; Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKCU, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + ExpandConstant(Param) + ';', ';' + OrigPath + ';') = 0;
end;

// Your index copy and page cache live in %LOCALAPPDATA%\pixelopdf and are
// deliberately NOT removed on uninstall: re-embedding 5,988 chunks is minutes.
