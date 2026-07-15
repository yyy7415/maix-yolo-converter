[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$SetupPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$SetupPath = (Resolve-Path $SetupPath).Path
$blockedDir = Join-Path $env:LOCALAPPDATA "Temp\MaixYoloBlocked-$PID"
$temporaryRoot = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { $env:TEMP }
$backing = Join-Path $temporaryRoot "MaixYoloVirtualDrive-$PID"
New-Item -ItemType Directory -Path $backing -Force | Out-Null

$drive = $null
foreach ($letter in [char[]](82..90)) {
    if (-not (Test-Path "$letter`:\")) {
        $drive = "$letter`:"
        break
    }
}
if (-not $drive) {
    throw "No unused drive letter is available for installer smoke testing."
}

try {
    $blocked = Start-Process -FilePath $SetupPath -ArgumentList @(
        "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
        "/CI_SYSTEM_DRIVE_TEST=$blockedDir", "/DIR=$blockedDir"
    ) -PassThru -Wait
    if ($blocked.ExitCode -eq 0) {
        $unexpectedUninstaller = Join-Path $blockedDir "unins000.exe"
        if (Test-Path $unexpectedUninstaller) {
            Start-Process $unexpectedUninstaller -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART" -Wait
        }
        throw "Installer unexpectedly accepted a system-drive destination."
    }

    & subst.exe $drive $backing
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to create virtual non-system drive $drive"
    }
    $installDir = "$drive\MaixYoloConverter"
    $installed = Start-Process -FilePath $SetupPath -ArgumentList @(
        "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/DIR=$installDir"
    ) -PassThru -Wait
    if ($installed.ExitCode -ne 0) {
        throw "Installer failed on the virtual non-system drive with exit code $($installed.ExitCode)."
    }

    $required = @(
        "MaixYoloConverter.exe", "release-manifest.json", "LICENSE",
        "src\maix_yolo_converter\main.py"
    )
    foreach ($relative in $required) {
        if (-not (Test-Path -LiteralPath (Join-Path $installDir $relative) -PathType Leaf)) {
            throw "Installed payload is missing: $relative"
        }
    }
    $forbidden = @(Get-ChildItem -LiteralPath $installDir -Recurse -File | Where-Object {
        $_.Extension.ToLowerInvariant() -in @(".pt", ".onnx", ".mlir", ".cvimodel", ".axmodel", ".npz", ".jpg", ".png")
    })
    if ($forbidden.Count -gt 0) {
        throw "Installed payload contains forbidden model or data artifacts."
    }

    $diagnostic = Join-Path $installDir "python-diagnostics.json"
    $launcher = Join-Path $installDir "MaixYoloConverter.exe"
    $probe = Start-Process -FilePath $launcher -ArgumentList "--diagnose-python", $diagnostic -PassThru -Wait
    if ($probe.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $diagnostic -PathType Leaf)) {
        throw "Installed launcher diagnostic failed with exit code $($probe.ExitCode)."
    }
    Remove-Item -LiteralPath $diagnostic -Force

    $uninstaller = Join-Path $installDir "unins000.exe"
    if (-not (Test-Path -LiteralPath $uninstaller -PathType Leaf)) {
        throw "Installed uninstaller was not found."
    }
    $removed = Start-Process -FilePath $uninstaller -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART" -PassThru -Wait
    if ($removed.ExitCode -ne 0) {
        throw "Uninstaller failed with exit code $($removed.ExitCode)."
    }
    if (Test-Path -LiteralPath $launcher) {
        throw "Uninstaller left the application launcher behind."
    }
    Write-Host "Installer smoke test passed on $drive"
}
finally {
    if ($drive) {
        & subst.exe $drive /D 2>$null
    }
    Remove-Item -LiteralPath $blockedDir -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $backing -Recurse -Force -ErrorAction SilentlyContinue
}
