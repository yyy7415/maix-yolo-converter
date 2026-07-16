$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$launcher = Join-Path $root "MaixYoloConverter.exe"
if (Test-Path -LiteralPath $launcher) {
    Start-Process -FilePath $launcher -WorkingDirectory $root
    exit 0
}

$candidates = @()
if ($env:MAIX_YOLO_PYTHON -and (Test-Path -LiteralPath $env:MAIX_YOLO_PYTHON)) {
    $candidates += $env:MAIX_YOLO_PYTHON
}
if (Get-Command py.exe -ErrorAction SilentlyContinue) {
    & py.exe -0p 2>$null | ForEach-Object {
        if ($_ -match '([A-Za-z]:\\.*?python(?:w)?\.exe)\s*$') {
            $candidates += $Matches[1]
        }
    }
}
if (Get-Command python.exe -ErrorAction SilentlyContinue) {
    $candidates += (Get-Command python.exe).Source
}

$python = $null
foreach ($candidate in ($candidates | Select-Object -Unique)) {
    if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
    & $candidate -c "import struct,sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 11) and struct.calcsize('P') * 8 == 64 else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $python = $candidate
        break
    }
}
if (-not $python) {
    throw "未找到 64 位 Python 3.11 及以上版本。请安装后重新运行，或设置 MAIX_YOLO_PYTHON。"
}
$data = if ($env:MAIX_YOLO_DATA_ROOT) { $env:MAIX_YOLO_DATA_ROOT } else { Join-Path $root "maix_yolo_data" }
$systemDrive = [Environment]::GetEnvironmentVariable("SystemDrive")
if ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($data)).TrimEnd('\') -eq $systemDrive.TrimEnd('\')) {
    Add-Type -AssemblyName System.Windows.Forms
    $picker = New-Object System.Windows.Forms.FolderBrowserDialog
    $picker.Description = "选择非系统盘数据目录"
    if ($picker.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { exit 2 }
    $data = Join-Path $picker.SelectedPath "maix_yolo_data"
    if ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($data)).TrimEnd('\') -eq $systemDrive.TrimEnd('\')) {
        throw "应用数据目录不能位于系统盘。"
    }
}
$env:MAIX_YOLO_PROJECT_ROOT = $root
$env:MAIX_YOLO_DATA_ROOT = $data
$env:PYTHONPATH = Join-Path $root "src"
& $python -m maix_yolo_converter.bootstrap --project-root $root --data-root $data --base-python $python
