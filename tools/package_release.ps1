<#
.SYNOPSIS
    Packages a portable, zero-dependency Windows x64 release bundle of GameEngineForAI.
.DESCRIPTION
    Copies statically linked release binaries (geai_agent.exe, geai_studio.exe, geai_cli.exe),
    shared C ABI runtime (geai.dll, geai.lib), showcase gameplay DLLs (neon_crypt.dll, cyber_arena.dll,
    apex_horizon.dll), engine headers (engine/include/geai/), games/ (blueprints, manifests, scenarios,
    shaders, assets, showcase sources), examples/ SDKs, .agents/skills/virtual-engine/SKILL.md,
    tools/install.ps1, AI_CONTEXT.md, AGENTS.md, CHANGELOG.md, key docs/*.md guides, README.md, and
    LICENSE into dist\GameEngineForAI-win64.zip.
    Strictly local (never uploads).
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

$Binaries = @(
    "geai_agent.exe",
    "geai_studio.exe",
    "geai_cli.exe",
    "geai.dll",
    "geai.lib",
    "neon_crypt.dll",
    "cyber_arena.dll",
    "apex_horizon.dll"
)
$Missing = @()
foreach ($bin in $Binaries) {
    $src = Join-Path $AbsBuild $bin
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        $Missing += $bin
    }
}
if ($Missing.Count -gt 0) {
    throw "Missing required release binaries in '$AbsBuild': $($Missing -join ', '). Build with: cmake --preset release -DGEAI_BUILD_SHARED=ON; cmake --build --preset release"
}

if (Test-Path -LiteralPath $StageDir) { Remove-Item -LiteralPath $StageDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $AbsZip) | Out-Null

foreach ($bin in $Binaries) {
    $src = Join-Path $AbsBuild $bin
    Copy-Item -LiteralPath $src -Destination (Join-Path $StageDir $bin) -Force
}

foreach ($doc in @("README.md", "AGENTS.md", "AI_CONTEXT.md", "CHANGELOG.md", "LICENSE")) {
    $src = Join-Path $RepoRoot $doc
    if (Test-Path -LiteralPath $src -PathType Leaf) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $StageDir $doc) -Force
    }
}

# Copy public engine C/C++ headers so packaged users can build gameplay DLLs with build-game
$HeadersSrc = Join-Path $RepoRoot "engine\include\geai"
if (Test-Path -LiteralPath $HeadersSrc -PathType Container) {
    $HeadersOut = Join-Path $StageDir "engine\include\geai"
    New-Item -ItemType Directory -Force -Path $HeadersOut | Out-Null
    Copy-Item -Path (Join-Path $HeadersSrc "*") -Destination $HeadersOut -Recurse -Force
}

# Copy Windows CLI installer script
$InstallerSrc = Join-Path $RepoRoot "tools\install.ps1"
if (Test-Path -LiteralPath $InstallerSrc -PathType Leaf) {
    $ToolsOut = Join-Path $StageDir "tools"
    New-Item -ItemType Directory -Force -Path $ToolsOut | Out-Null
    Copy-Item -LiteralPath $InstallerSrc -Destination (Join-Path $ToolsOut "install.ps1") -Force
}

# Copy key documentation markdown files
$DocsOut = Join-Path $StageDir "docs"
foreach ($docRel in @("ARCHITECTURE.md", "ENGINE_MASTER_BLUEPRINT.md", "VS2022_SETUP.md")) {
    $src = Join-Path $RepoRoot "docs\$docRel"
    if (Test-Path -LiteralPath $src -PathType Leaf) {
        New-Item -ItemType Directory -Force -Path $DocsOut | Out-Null
        Copy-Item -LiteralPath $src -Destination (Join-Path $DocsOut $docRel) -Force
    }
}

# Copy sample blueprint games (excluding config, secret, and local save files)
$GamesOut = Join-Path $StageDir "games"
New-Item -ItemType Directory -Force -Path $GamesOut | Out-Null
$GameFiles = Get-ChildItem -Path (Join-Path $RepoRoot "games") -Filter "*.json" -File |
    Where-Object {
        $_.Name -notlike "*config*.json" -and
        $_.Name -notlike "*secret*" -and
        $_.Name -notlike "*.save.json" -and
        $_.Name -notlike "*.kayit.json"
    }
foreach ($gf in $GameFiles) {
    Copy-Item -LiteralPath $gf.FullName -Destination (Join-Path $GamesOut $gf.Name) -Force
}

# Copy showcase game manifests, scenarios, shaders, assets, and module/system sources
foreach ($showcase in @("neon_crypt", "cyber_arena", "apex_horizon")) {
    $ShowcaseSrc = Join-Path $RepoRoot "games\$showcase"
    if (-not (Test-Path -LiteralPath $ShowcaseSrc -PathType Container)) { continue }
    $ShowcaseOut = Join-Path $GamesOut $showcase
    New-Item -ItemType Directory -Force -Path $ShowcaseOut | Out-Null

    foreach ($scenario in (Get-ChildItem -Path $ShowcaseSrc -Filter "*.scenario.json" -File -ErrorAction SilentlyContinue)) {
        Copy-Item -LiteralPath $scenario.FullName -Destination (Join-Path $ShowcaseOut $scenario.Name) -Force
    }

    foreach ($srcFile in (Get-ChildItem -Path $ShowcaseSrc -Filter "*_module.cpp" -File -ErrorAction SilentlyContinue)) {
        Copy-Item -LiteralPath $srcFile.FullName -Destination (Join-Path $ShowcaseOut $srcFile.Name) -Force
    }
    foreach ($hdrFile in (Get-ChildItem -Path $ShowcaseSrc -Filter "*_state.hpp" -File -ErrorAction SilentlyContinue)) {
        Copy-Item -LiteralPath $hdrFile.FullName -Destination (Join-Path $ShowcaseOut $hdrFile.Name) -Force
    }

    foreach ($sub in @("manifests", "shaders", "assets", "systems")) {
        $SubSrc = Join-Path $ShowcaseSrc $sub
        if (Test-Path -LiteralPath $SubSrc -PathType Container) {
            Copy-Item -LiteralPath $SubSrc -Destination (Join-Path $ShowcaseOut $sub) -Recurse -Force
        }
    }
}

# Copy multi-language SDK bindings (python, typescript, csharp)
foreach ($sdk in @("python", "typescript", "csharp")) {
    $SdkSrc = Join-Path $RepoRoot "examples\$sdk"
    if (Test-Path -LiteralPath $SdkSrc -PathType Container) {
        $SdkOut = Join-Path $StageDir "examples\$sdk"
        New-Item -ItemType Directory -Force -Path $SdkOut | Out-Null
        Get-ChildItem -Path $SdkSrc -File |
            Where-Object { $_.Extension -ne ".pyc" } |
            ForEach-Object {
                Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $SdkOut $_.Name) -Force
            }
    }
}

# Copy Virtual Engine agent skill definition
$SkillSrc = Join-Path $RepoRoot ".agents\skills\virtual-engine\SKILL.md"
if (Test-Path -LiteralPath $SkillSrc -PathType Leaf) {
    $SkillOut = Join-Path $StageDir ".agents\skills\virtual-engine"
    New-Item -ItemType Directory -Force -Path $SkillOut | Out-Null
    Copy-Item -LiteralPath $SkillSrc -Destination (Join-Path $SkillOut "SKILL.md") -Force
}

if (Test-Path -LiteralPath $AbsZip) { Remove-Item -LiteralPath $AbsZip -Force }
Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $AbsZip -CompressionLevel Optimal
Remove-Item -LiteralPath $StageDir -Recurse -Force

$SizeMB = [Math]::Round((Get-Item -LiteralPath $AbsZip).Length / 1MB, 2)
$Sha256 = (Get-FileHash -LiteralPath $AbsZip -Algorithm SHA256).Hash
Write-Host "[OK] Packaged $AbsZip ($SizeMB MB)"
Write-Host "[SHA-256] $Sha256"
