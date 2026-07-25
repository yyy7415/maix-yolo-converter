$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$Source = Join-Path $Root "launcher\MaixYoloConverterLauncher.cs"
$Out = Join-Path $Root "MaixYoloConverter.exe"
$Icon = Join-Path $Root "src\maix_yolo_converter\presentation\assets\app_icon.ico"

if (-not (Test-Path -LiteralPath $Csc)) {
  $Csc = "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"
}
if (-not (Test-Path -LiteralPath $Csc)) {
  throw "找不到 csc.exe，无法编译轻量启动器。"
}

& $Csc /nologo /target:winexe /platform:x64 /optimize+ /codepage:65001 /win32icon:$Icon /out:$Out /reference:System.Windows.Forms.dll /reference:System.Drawing.dll $Source
if ($LASTEXITCODE -ne 0) { throw "csc 编译失败，退出码 $LASTEXITCODE" }

$item = Get-Item -LiteralPath $Out
Write-Host "Built launcher: $($item.FullName) ($($item.Length) bytes)"
