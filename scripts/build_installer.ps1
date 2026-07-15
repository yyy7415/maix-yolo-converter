[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^\d+\.\d+\.\d+$')]
    [string]$Version,
    [string]$ArtifactsDir = "",
    [string]$IsccPath = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ReleaseRoot = Join-Path $ProjectRoot ".release"
if (-not $ArtifactsDir) {
    $ArtifactsDir = Join-Path $ReleaseRoot "artifacts"
}
$ArtifactsDir = [IO.Path]::GetFullPath($ArtifactsDir)
New-Item -ItemType Directory -Path $ArtifactsDir -Force | Out-Null

& (Join-Path $PSScriptRoot "build_release.ps1") -Version $Version -ReleaseRoot $ReleaseRoot | Out-Host
$StageRoot = Join-Path $ReleaseRoot "stage"

if (-not $IsccPath) {
    $candidates = @(
        $env:ISCC_PATH,
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
    ) | Where-Object { $_ }
    $IsccPath = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
if (-not $IsccPath -or -not (Test-Path -LiteralPath $IsccPath -PathType Leaf)) {
    throw "Inno Setup 6 compiler was not found. Set ISCC_PATH to ISCC.exe."
}

$setupName = "MaixYoloConverter-Setup-$Version.exe"
$setupPath = Join-Path $ArtifactsDir $setupName
Remove-Item -LiteralPath $setupPath -Force -ErrorAction SilentlyContinue

$iss = Join-Path $ProjectRoot "installer\MaixYoloConverter.iss"
$arguments = @(
    "/DMyAppVersion=$Version",
    "/DStageDir=$StageRoot",
    "/DOutputDir=$ArtifactsDir",
    $iss
)
& $IsccPath @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Inno Setup failed with exit code $LASTEXITCODE"
}
if (-not (Test-Path -LiteralPath $setupPath -PathType Leaf)) {
    throw "Expected installer was not generated: $setupPath"
}

$item = Get-Item -LiteralPath $setupPath
if ($item.Length -gt 10MB) {
    throw "Installer exceeds the 10 MiB release limit: $($item.Length) bytes"
}
$digest = (Get-FileHash -LiteralPath $setupPath -Algorithm SHA256).Hash.ToLowerInvariant()
$hashPath = "$setupPath.sha256"
"$digest  $setupName" | Set-Content -LiteralPath $hashPath -Encoding ASCII

Write-Host "Installer ready: $setupPath ($($item.Length) bytes)"
Write-Output $setupPath
