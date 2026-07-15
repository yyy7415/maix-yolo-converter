param(
    [switch]$SkipHistory,
    [switch]$SkipCommitMetadata
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$root = (& git rev-parse --show-toplevel 2>$null).Trim()
if (-not $root) {
    throw "Privacy scan must run inside a Git repository."
}

Push-Location $root
try {
    $failures = [System.Collections.Generic.List[string]]::new()
    $tracked = @(& git ls-files)
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to list tracked files."
    }

    $deniedRootPattern = '^(?:maix_yolo_data|outputs|docker_workspace|docker_container_backups|Ultralytics|\.codex_artifacts|dist)/'
    $deniedExtensionPattern = '(?i)\.(?:env|pem|key|pfx|p12|sqlite|sqlite3|db|pt|pth|onnx|mlir|cvimodel|axmodel|npz|jpg|jpeg|png|zip|7z|rar|tar|gz|exe)$'
    $maxTrackedBytes = 5MB

    $contentRules = @(
        @{ Id = "github-token"; Pattern = 'gh[pousr]_[A-Za-z0-9]{20,}' },
        @{ Id = "openai-token"; Pattern = 'sk-(?:proj-)?[A-Za-z0-9_-]{20,}' },
        @{ Id = "aws-access-key"; Pattern = 'AKIA[0-9A-Z]{16}' },
        @{ Id = "private-key"; Pattern = '-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----' },
        @{ Id = "concrete-bearer-token"; Pattern = '(?i)Authorization[^\r\n]{0,80}Bearer\s+[A-Za-z0-9._~+/-]{20,}' },
        @{ Id = "windows-user-path"; Pattern = '(?i)[A-Z]:\\Users\\(?!Example(?:\\|$))[^\r\n"'']+' },
        @{ Id = "developer-root-path"; Pattern = '(?i)[A-Z]:\\(?:anacor|zhuanhua)(?:\\|$)' }
    )
    $emailPattern = '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'

    function Add-PrivacyFailure([string]$rule, [string]$location) {
        $failures.Add("[$rule] $location")
    }

    function Test-PrivacyText([string]$text, [string]$location, [switch]$CheckEmails) {
        foreach ($rule in $contentRules) {
            if ([regex]::IsMatch($text, $rule.Pattern)) {
                Add-PrivacyFailure $rule.Id $location
            }
        }
        if ($CheckEmails) {
            foreach ($match in [regex]::Matches($text, $emailPattern)) {
                $value = $match.Value
                if (-not $value.EndsWith("@users.noreply.github.com", [System.StringComparison]::OrdinalIgnoreCase) -and
                    -not $value.EndsWith("@example.test", [System.StringComparison]::OrdinalIgnoreCase) -and
                    -not $value.EndsWith("@fsf.org", [System.StringComparison]::OrdinalIgnoreCase) -and
                    -not $value.EndsWith("@kernel32.dll", [System.StringComparison]::OrdinalIgnoreCase)) {
                    Add-PrivacyFailure "email-address" $location
                    break
                }
            }
        }
    }

    foreach ($relative in $tracked) {
        $normalized = $relative.Replace('\', '/')
        if ($normalized -match $deniedRootPattern) {
            Add-PrivacyFailure "denied-directory" $relative
            continue
        }
        if ($normalized -match $deniedExtensionPattern) {
            Add-PrivacyFailure "denied-file-type" $relative
            continue
        }
        $path = Join-Path $root $relative
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            continue
        }
        $item = Get-Item -LiteralPath $path
        if ($item.Length -gt $maxTrackedBytes) {
            Add-PrivacyFailure "large-tracked-file" $relative
            continue
        }
        try {
            $text = Get-Content -LiteralPath $path -Raw -Encoding UTF8
            Test-PrivacyText $text $relative -CheckEmails
        }
        catch {
            Add-PrivacyFailure "unreadable-tracked-file" $relative
        }
    }

    if (-not $SkipHistory) {
        $historyText = (& git log -p HEAD --format=fuller --no-ext-diff 2>$null) -join "`n"
        if ($LASTEXITCODE -ne 0) {
            throw "Unable to inspect Git history."
        }
        Test-PrivacyText $historyText "visible Git history"
    }

    if (-not $SkipCommitMetadata) {
        $commitEmails = @(& git log HEAD --format='%ae%n%ce' 2>$null | Sort-Object -Unique)
        foreach ($email in $commitEmails) {
            if ($email -and -not $email.EndsWith("@users.noreply.github.com", [System.StringComparison]::OrdinalIgnoreCase)) {
                Add-PrivacyFailure "commit-email" "visible Git history"
            }
        }
    }

    if ($failures.Count -gt 0) {
        Write-Host "Privacy scan failed. Suspected values are redacted; only rule and location are shown."
        $failures | Sort-Object -Unique | ForEach-Object { Write-Host "  $_" }
        Write-Host "Remove the tracked value or explicitly use a documented test placeholder."
        exit 1
    }

    Write-Host "Privacy scan passed: $($tracked.Count) tracked files checked."
}
finally {
    Pop-Location
}
