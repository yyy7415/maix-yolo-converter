#ifndef MyAppVersion
  #define MyAppVersion "0.1.2"
#endif
#ifndef StageDir
  #define StageDir "..\.release\stage"
#endif
#ifndef OutputDir
  #define OutputDir "output"
#endif

[Setup]
AppId={{B59C482E-87E2-4B35-A2E8-971D995A6E2F}
AppName=Maix YOLO Converter
AppVersion={#MyAppVersion}
AppPublisher=chushengzhink
AppPublisherURL=https://github.com/chushengzhink/maix-yolo-converter
AppSupportURL=https://github.com/chushengzhink/maix-yolo-converter/issues
AppUpdatesURL=https://github.com/chushengzhink/maix-yolo-converter/releases
DefaultDirName={code:GetDefaultInstallDir}
DefaultGroupName=Maix YOLO Converter
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=MaixYoloConverter-Setup-{#MyAppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
LicenseFile={#StageDir}\LICENSE
UninstallDisplayIcon={app}\MaixYoloConverter.exe
SetupLogging=yes
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Maix YOLO Converter"; Filename: "{app}\MaixYoloConverter.exe"; WorkingDir: "{app}"
Name: "{group}\Uninstall Maix YOLO Converter"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Maix YOLO Converter"; Filename: "{app}\MaixYoloConverter.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\MaixYoloConverter.exe"; Description: "{cm:LaunchProgram,Maix YOLO Converter}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[Code]
var
  NonSystemRoot: String;

function GetDriveType(RootPathName: String): Integer;
  external 'GetDriveTypeW@kernel32.dll stdcall';

function SystemDrive: String;
begin
  Result := ExtractFileDrive(ExpandConstant('{win}'));
end;

function FindNonSystemRoot: String;
var
  DriveCode: Integer;
  Candidate: String;
begin
  Result := '';
  for DriveCode := Ord('D') to Ord('Z') do
  begin
    Candidate := Chr(DriveCode) + ':\';
    if DirExists(Candidate) and (GetDriveType(Candidate) = 3) and
       (CompareText(ExtractFileDrive(Candidate), SystemDrive) <> 0) then
    begin
      Result := Candidate;
      Exit;
    end;
  end;
end;

function IsAllowedInstallPath(Path: String): Boolean;
var
  Drive: String;
begin
  Drive := ExtractFileDrive(ExpandFileName(Path));
  Result := (Length(Drive) = 2) and (Drive[2] = ':') and
            (CompareText(Drive, SystemDrive) <> 0) and
            DirExists(Drive + '\') and (GetDriveType(Drive + '\') = 3);
end;

function GetDefaultInstallDir(Param: String): String;
begin
  Result := NonSystemRoot + 'Programs\MaixYoloConverter';
end;

function InitializeSetup(): Boolean;
var
  PolicyTestPath: String;
begin
  PolicyTestPath := ExpandConstant('{param:CI_SYSTEM_DRIVE_TEST|}');
  if PolicyTestPath <> '' then
  begin
    Result := IsAllowedInstallPath(PolicyTestPath);
    Exit;
  end;
  NonSystemRoot := FindNonSystemRoot;
  Result := NonSystemRoot <> '';
  if not Result then
    MsgBox('No non-system drive was found. This release requires the application to be installed outside the Windows system drive.', mbError, MB_OK);
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpSelectDir) and not IsAllowedInstallPath(WizardDirValue) then
  begin
    MsgBox('Choose a directory on a non-system drive. The Windows system drive is not allowed.', mbError, MB_OK);
    Result := False;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not IsAllowedInstallPath(WizardDirValue) then
    Result := 'Installation is blocked because the selected directory is on the Windows system drive.';
end;
