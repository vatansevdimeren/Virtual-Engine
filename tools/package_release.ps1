<#
.SYNOPSIS
    Packages a portable, zero-dependency Windows x64 release bundle of GameEngineForAI.
.DESCRIPTION
    Copies statically linked release binaries (geai_agent.exe, geai_studio.exe, geai_cli.exe),
    showcase gameplay DLLs (neon_crypt.dll, cyber_arena.dll), games/, AGENTS.md, README.md,
    and LICENSE into dist\GameEngineForAI-win64.zip. Strictly local (never uploads).
#>
param(
    [string]$BuildDir = "build\release",
    [string]$OutZip = "dist\GameEngineForAI-win64.zip"
)

$ErrorActionPreference = "Stop"

function Resolve-PathInsideRoot {
    param(
        [Parameter(Mandatory = $true)][string]$RootPath,
        [Parameter(Mandatory = $true)][string]$CandidatePath,
        [Parameter(Mandatory = $true)][string]$ParamName
    )
    if ([string]::IsNullOrWhiteSpace($CandidatePath)) {
        throw "$ParamName cannot be empty."
    }
    $normalizedRoot = [System.IO.Path]::GetFullPath($RootPath).TrimEnd('\', '/')
    $combined = if ([System.IO.Path]::IsPathRooted($CandidatePath)) {
        $CandidatePath
    } else {
        Join-Path $normalizedRoot $CandidatePath
    }
    $full = [System.IO.Path]::GetFullPath($combined)
    $rootPrefix = $normalizedRoot + [System.IO.Path]::DirectorySeparatorChar
    if (-not ($full.Equals($normalizedRoot, [System.StringComparison]::OrdinalIgnoreCase) -or
              $full.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase))) {
        throw "$ParamName ('$CandidatePath' -> '$full') escapes repository root '$normalizedRoot'."
    }
    return $full
}

$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..")).TrimEnd('\', '/')
$AbsBuild = Resolve-PathInsideRoot -RootPath $RepoRoot -CandidatePath $BuildDir -ParamName "BuildDir"
$StageDir = Resolve-PathInsideRoot -RootPath $RepoRoot -CandidatePath "dist\stage_win64" -ParamName "StageDir"
$AbsZip = Resolve-PathInsideRoot -RootPath $RepoRoot -CandidatePath $OutZip -ParamName "OutZip"

if ($AbsZip.Equals($RepoRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "OutZip cannot resolve to the repository root itself."
}

$Binaries = @("geai_agent.exe", "geai_studio.exe", "geai_cli.exe", "neon_crypt.dll", "cyber_arena.dll")
$Missing = @()
foreach ($bin in $Binaries) {
    $src = Join-Path $AbsBuild $bin
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        $Missing += $bin
    }
}
if ($Missing.Count -gt 0) {
    throw "Missing required release binaries in '$AbsBuild': $($Missing -join ', '). Build with: cmake --build --preset release"
}

if (Test-Path -LiteralPath $StageDir) { Remove-Item -LiteralPath $StageDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $AbsZip) | Out-Null

foreach ($bin in $Binaries) {
    $src = Join-Path $AbsBuild $bin
    Copy-Item -LiteralPath $src -Destination (Join-Path $StageDir $bin) -Force
}

foreach ($doc in @("README.md", "AGENTS.md", "LICENSE")) {
    $src = Join-Path $RepoRoot $doc
    if (Test-Path -LiteralPath $src -PathType Leaf) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $StageDir $doc) -Force
    }
}

# Copy sample blueprint games (excluding config, secret, and local save files) and Neon Crypt shader
$GamesOut = Join-Path $StageDir "games"
New-Item -ItemType Directory -Force -Path $GamesOut | Out-Null
$GameFiles = Get-ChildItem -Path (Join-Path $RepoRoot "games") -Filter "*.json" -File |
    Where-Object {
        $_.Name -notlike "*config*.json" -and
        $_.Name -notlike "*secret*" -and
        $_.Name -notlike "*.kayit.json"
    }
foreach ($gf in $GameFiles) {
    Copy-Item -LiteralPath $gf.FullName -Destination (Join-Path $GamesOut $gf.Name) -Force
}

$ShaderSrc = Join-Path $RepoRoot "games\neon_crypt\shaders\neon_crypt.hlsl"
if (Test-Path -LiteralPath $ShaderSrc -PathType Leaf) {
    $ShaderOut = Join-Path $StageDir "games\neon_crypt\shaders"
    New-Item -ItemType Directory -Force -Path $ShaderOut | Out-Null
    Copy-Item -LiteralPath $ShaderSrc -Destination $ShaderOut -Force
}

if (Test-Path -LiteralPath $AbsZip) { Remove-Item -LiteralPath $AbsZip -Force }
Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $AbsZip -CompressionLevel Optimal
Remove-Item -LiteralPath $StageDir -Recurse -Force

$SizeMB = [Math]::Round((Get-Item -LiteralPath $AbsZip).Length / 1MB, 2)
$Sha256 = (Get-FileHash -LiteralPath $AbsZip -Algorithm SHA256).Hash
Write-Host "[OK] Packaged $AbsZip ($SizeMB MB)"
Write-Host "[SHA-256] $Sha256"
