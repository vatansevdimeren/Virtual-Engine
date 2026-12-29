<#
.SYNOPSIS
    Installs or uninstalls Virtual Engine (GameEngineForAI) CLI binaries on the Windows User PATH.
.DESCRIPTION
    PowerShell 5.1-compatible installer that adds the directory containing geai_agent.exe,
    geai_studio.exe, and geai_cli.exe to the User PATH registry environment variable and the
    current PowerShell session $env:PATH, avoiding duplicate entries.

    Auto-detection order when -InstallDir is omitted:
      1. <repo>\build\release
      2. <repo>\build\debug
      3. <script_parent> (portable release bundle layout)
.EXAMPLE
    .\tools\install.ps1
.EXAMPLE
    .\tools\install.ps1 -InstallDir "C:\Tools\VirtualEngine"
.EXAMPLE
    .\tools\install.ps1 -Uninstall
#>
[CmdletBinding()]
param(
    [string]$InstallDir = "",
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

$RequiredBins = @("geai_agent.exe", "geai_studio.exe", "geai_cli.exe")

function Normalize-DirPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    return [System.IO.Path]::GetFullPath($Path).TrimEnd('\', '/')
}

function Test-HasCliBinaries {
    param([Parameter(Mandatory = $true)][string]$Dir)
    if (-not (Test-Path -LiteralPath $Dir -PathType Container)) { return $false }
    foreach ($bin in $RequiredBins) {
        if (-not (Test-Path -LiteralPath (Join-Path $Dir $bin) -PathType Leaf)) {
            return $false
        }
    }
    return $true
}

function Get-PathEntries {
    param([AllowNull()][string]$PathString)
    if ([string]::IsNullOrWhiteSpace($PathString)) { return @() }
    $entries = @()
    foreach ($part in ($PathString -split ';')) {
        $trimmed = $part.Trim()
        if ($trimmed.Length -gt 0) {
            $entries += $trimmed
        }
    }
    return $entries
}

function Resolve-TargetDir {
    param([string]$RequestedDir)
    $parentDir = Normalize-DirPath (Join-Path $PSScriptRoot "..")

    if (-not [string]::IsNullOrWhiteSpace($RequestedDir)) {
        $full = Normalize-DirPath $RequestedDir
        if (-not $Uninstall -and -not (Test-HasCliBinaries -Dir $full)) {
            throw "InstallDir '$full' does not contain all required binaries: $($RequiredBins -join ', ')."
        }
        return $full
    }

    $candidates = @(
        (Join-Path $parentDir "build\release"),
        (Join-Path $parentDir "build\debug"),
        $parentDir
    )

    foreach ($cand in $candidates) {
        $norm = Normalize-DirPath $cand
        if ($Uninstall) {
            # Match any candidate already present in User PATH or containing binaries.
            $userEntries = Get-PathEntries ([Environment]::GetEnvironmentVariable("Path", "User"))
            foreach ($entry in $userEntries) {
                $entryNorm = $entry.TrimEnd('\', '/')
                if ($entryNorm.Equals($norm, [System.StringComparison]::OrdinalIgnoreCase)) {
                    return $norm
                }
            }
        } elseif (Test-HasCliBinaries -Dir $norm) {
            return $norm
        }
    }

    if ($Uninstall) {
        return $null
    }

    throw "Could not auto-detect Virtual Engine CLI binaries ($($RequiredBins -join ', ')) in: $($candidates -join ', '). Build with 'cmake --preset release; cmake --build --preset release' or pass -InstallDir <path>."
}

$TargetDir = Resolve-TargetDir -RequestedDir $InstallDir

if ($Uninstall) {
    if ($null -eq $TargetDir) {
        Write-Host "[INFO] No Virtual Engine CLI directory found on User PATH. Nothing to uninstall."
        exit 0
    }

    $userEntries = Get-PathEntries ([Environment]::GetEnvironmentVariable("Path", "User"))
    $newUserEntries = @()
    $removedUser = $false
    foreach ($entry in $userEntries) {
        if ($entry.TrimEnd('\', '/').Equals($TargetDir, [System.StringComparison]::OrdinalIgnoreCase)) {
            $removedUser = $true
        } else {
            $newUserEntries += $entry
        }
    }
    if ($removedUser) {
        [Environment]::SetEnvironmentVariable("Path", ($newUserEntries -join ';'), "User")
        Write-Host "[OK] Removed '$TargetDir' from User PATH."
    } else {
        Write-Host "[INFO] '$TargetDir' was not present in User PATH."
    }

    $sessionEntries = Get-PathEntries $env:PATH
    $newSessionEntries = @()
    foreach ($entry in $sessionEntries) {
        if (-not $entry.TrimEnd('\', '/').Equals($TargetDir, [System.StringComparison]::OrdinalIgnoreCase)) {
            $newSessionEntries += $entry
        }
    }
    $env:PATH = $newSessionEntries -join ';'
    Write-Host "[OK] Updated current session PATH."
    exit 0
}

# Install: add TargetDir to User PATH (if not already present)
$userEntries = Get-PathEntries ([Environment]::GetEnvironmentVariable("Path", "User"))
$alreadyInUser = $false
foreach ($entry in $userEntries) {
    if ($entry.TrimEnd('\', '/').Equals($TargetDir, [System.StringComparison]::OrdinalIgnoreCase)) {
        $alreadyInUser = $true
        break
    }
}
if ($alreadyInUser) {
    Write-Host "[INFO] '$TargetDir' is already on User PATH."
} else {
    $updatedUserEntries = @($userEntries) + @($TargetDir)
    [Environment]::SetEnvironmentVariable("Path", ($updatedUserEntries -join ';'), "User")
    Write-Host "[OK] Added '$TargetDir' to User PATH."
}

# Update current session PATH (if not already present)
$sessionEntries = Get-PathEntries $env:PATH
$alreadyInSession = $false
foreach ($entry in $sessionEntries) {
    if ($entry.TrimEnd('\', '/').Equals($TargetDir, [System.StringComparison]::OrdinalIgnoreCase)) {
        $alreadyInSession = $true
        break
    }
}
if (-not $alreadyInSession) {
    $env:PATH = ((@($sessionEntries) + @($TargetDir)) -join ';')
    Write-Host "[OK] Updated current session PATH."
}

# Smoke verification via geai_agent capabilities
$agentExe = Join-Path $TargetDir "geai_agent.exe"
$smokeOutput = & $agentExe capabilities
if ($LASTEXITCODE -ne 0) {
    throw "Smoke verification failed: '$agentExe capabilities' exited with code $LASTEXITCODE."
}
if ([string]::IsNullOrWhiteSpace(($smokeOutput | Out-String))) {
    throw "Smoke verification failed: '$agentExe capabilities' returned empty output."
}

Write-Host "[OK] Verified Virtual Engine CLI installation from '$TargetDir'."
Write-Host "[INFO] Installed binaries: $($RequiredBins -join ', ')"
Write-Host "[INFO] Open a new terminal (or continue in this session) to run: geai_agent capabilities"
