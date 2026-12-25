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
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$AbsBuild = Join-Path $RepoRoot $BuildDir
$StageDir = Join-Path $RepoRoot "dist\stage_win64"
$AbsZip = Join-Path $RepoRoot $OutZip

if (-not (Test-Path (Join-Path $AbsBuild "geai_agent.exe"))) {
    throw "Release build not found at $AbsBuild. Build with: cmake --build --preset release"
}

if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $AbsZip) | Out-Null

$Binaries = @("geai_agent.exe", "geai_studio.exe", "geai_cli.exe", "neon_crypt.dll", "cyber_arena.dll")
foreach ($bin in $Binaries) {
    $src = Join-Path $AbsBuild $bin
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $StageDir $bin) -Force
    }
}

foreach ($doc in @("README.md", "AGENTS.md", "LICENSE")) {
    $src = Join-Path $RepoRoot $doc
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $StageDir $doc) -Force
    }
}

# Copy sample blueprint games and Neon Crypt shader
$GamesOut = Join-Path $StageDir "games"
New-Item -ItemType Directory -Force -Path $GamesOut | Out-Null
Copy-Item (Join-Path $RepoRoot "games\*.json") $GamesOut -Force

$ShaderSrc = Join-Path $RepoRoot "games\neon_crypt\shaders\neon_crypt.hlsl"
if (Test-Path $ShaderSrc) {
    $ShaderOut = Join-Path $StageDir "games\neon_crypt\shaders"
    New-Item -ItemType Directory -Force -Path $ShaderOut | Out-Null
    Copy-Item $ShaderSrc $ShaderOut -Force
}

if (Test-Path $AbsZip) { Remove-Item -Force $AbsZip }
Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $AbsZip -CompressionLevel Optimal
Remove-Item -Recurse -Force $StageDir

$SizeMB = [Math]::Round((Get-Item $AbsZip).Length / 1MB, 2)
Write-Host "[OK] Packaged $AbsZip ($SizeMB MB)"
