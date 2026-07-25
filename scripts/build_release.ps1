[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^\d+\.\d+\.\d+$')]
    [string]$Version,
    [string]$ReleaseRoot = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "release_helpers.ps1")

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $ReleaseRoot) {
    $ReleaseRoot = Join-Path $ProjectRoot ".release"
}
$ReleaseRoot = [IO.Path]::GetFullPath($ReleaseRoot)
$StageRoot = Join-Path $ReleaseRoot "stage"

function Assert-SafeStagePath([string]$Path) {
    $resolved = [IO.Path]::GetFullPath($Path).TrimEnd('\')
    $root = [IO.Path]::GetFullPath($ReleaseRoot).TrimEnd('\')
    if (-not $resolved.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Release staging path escaped the selected release root: $resolved"
    }
}

Assert-SafeStagePath $StageRoot
if (Test-Path -LiteralPath $StageRoot) {
    Remove-Item -LiteralPath $StageRoot -Recurse -Force
}
New-Item -ItemType Directory -Path $StageRoot -Force | Out-Null

& (Join-Path $ProjectRoot "build_launcher.ps1")
if ($LASTEXITCODE -ne 0) {
    throw "Launcher build failed with exit code $LASTEXITCODE"
}

$rootFiles = @(
    "MaixYoloConverter.exe",
    "settings.yaml",
    "requirements-converter.lock",
    "requirements-converter.lock.sha256",
    "requirements.txt",
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "SECURITY.md",
    "CHANGELOG.md",
    "start_converter.ps1",
    "start_converter.bat"
)
foreach ($relative in $rootFiles) {
    $source = Join-Path $ProjectRoot $relative
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "Required release file is missing: $relative"
    }
    Copy-Item -LiteralPath $source -Destination (Join-Path $StageRoot $relative) -Force
}

$sourceRoot = Join-Path $ProjectRoot "src"
Get-ChildItem -LiteralPath $sourceRoot -Recurse -File | Where-Object {
    $_.Extension -notin @(".pyc", ".pyo") -and
    $_.FullName -notmatch '[\\/]__pycache__[\\/]' -and
    $_.FullName -notmatch '[\\/][^\\/]+\.egg-info[\\/]'
} | ForEach-Object {
    $relative = $_.FullName.Substring($sourceRoot.Length).TrimStart('\', '/')
    $target = Join-Path (Join-Path $StageRoot "src") $relative
    New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
    Copy-Item -LiteralPath $_.FullName -Destination $target -Force
}

$forbiddenExtensions = @(
    ".pt", ".pth", ".onnx", ".mlir", ".cvimodel", ".axmodel", ".npz",
    ".jpg", ".jpeg", ".png", ".zip", ".7z", ".rar", ".tar", ".gz", ".log"
)
$stageFiles = @(Get-ChildItem -LiteralPath $StageRoot -Recurse -File)
$allowedImagePaths = @(
    "src/maix_yolo_converter/presentation/assets/app_icon.png"
)
$forbidden = @($stageFiles | Where-Object {
    $relative = $_.FullName.Substring($StageRoot.Length).TrimStart('\', '/').Replace('\', '/')
    $_.Extension.ToLowerInvariant() -in $forbiddenExtensions -and
    $relative -notin $allowedImagePaths
})
if ($forbidden.Count -gt 0) {
    throw "Release staging contains forbidden artifact types: $($forbidden.Name -join ', ')"
}
$oversized = @($stageFiles | Where-Object { $_.Length -gt 5MB })
if ($oversized.Count -gt 0) {
    throw "Release staging contains files larger than 5 MiB: $($oversized.Name -join ', ')"
}

$manifestFiles = @($stageFiles | Sort-Object FullName | ForEach-Object {
    [ordered]@{
        path = $_.FullName.Substring($StageRoot.Length).TrimStart('\', '/').Replace('\', '/')
        bytes = $_.Length
        sha256 = Get-Sha256Hex $_.FullName
    }
})
$manifest = [ordered]@{
    product = "Maix YOLO Converter"
    version = $Version
    generated_utc = [DateTime]::UtcNow.ToString("o")
    includes_python = $false
    includes_models = $false
    includes_toolchains = $false
    files = $manifestFiles
}
$manifestPath = Join-Path $StageRoot "release-manifest.json"
$manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

$totalBytes = (Get-ChildItem -LiteralPath $StageRoot -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host "Release stage ready: $StageRoot ($($manifestFiles.Count + 1) files, $totalBytes bytes)"
Write-Output $StageRoot
