<#
.SYNOPSIS
  Build a Windows x64 air-gapped bundle of Aristo (qwen4-lite + llama.cpp + bundled Python runtime), natively ON Windows.

.DESCRIPTION
  Produces (under dist\):
    Aristo-Setup-<ver>.exe      NSIS installer with Electron + bundled llama.cpp runtime + bundled Python 3.12 runtime (fastapi, uvicorn, tiktoken, numpy)
    Aristo-Windows-models.zip.partNN  GGUF model files (qwen3.8-27b + bge-m3), unless -SkipModels is set

  Or with -Portable:
    Aristo-Windows-app.zip      code + Electron + llama.cpp runtime + Python runtime (NO models)
    Aristo-Windows-models.zip   resources\models GGUF files only

.PARAMETER Force
  Re-zip even if dist\*.zip already exist.

.PARAMETER RefreshLlama
  Re-download the Windows llama.cpp runtime even if it is cached.

.PARAMETER RefreshPython
  Re-download and rebuild the bundled Windows Python Embeddable runtime even if it is cached/staged.

.PARAMETER PythonVersion
  Python 3.12 embeddable version to bundle for qwen4-lite. Default: '3.12.10'.

.PARAMETER Cuda
  NVIDIA CUDA backend to bundle: 'cuda-12.4' (default, includes cudart DLLs),
  'cuda-13.5', or 'none' (CPU-only).

.PARAMETER LlamaTag
  ggml-org/llama.cpp release tag. The default is the one that was tested on a graphics
  card with Aristo 1.2.2; test on a graphics card again when you change it. When empty,
  resolves the latest b-numbered release from GitHub.

.PARAMETER SplitSizeMB
  Max size of each models-zip part. Default 1900 (under GitHub's 2 GB limit).
  Set to 0 to disable splitting.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\build-windows-on-windows.ps1
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\build-windows-on-windows.ps1 -SkipModels
#>
[CmdletBinding()]
param(
  [switch]$Force,
  [switch]$RefreshLlama,
  [switch]$RefreshPython,
  [switch]$SkipModels, # Installer only - models ship as standalone GGUF assets
                       # built by scripts/package-model-assets.py.
  [switch]$Portable,   # Build portable app+models zips instead of an NSIS installer
  [ValidateSet('none', 'cuda-12.4', 'cuda-13.5')] [string]$Cuda = 'cuda-12.4',
  [string]$LlamaTag = 'b13842',
  [string]$PythonVersion = '3.12.10',
  [int]$SplitSizeMB = 1900
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # IWR's progress bar cripples download speed on PS 5.1
try { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 } catch {}

# -- Paths ---------------------------------------------------------------------
$Root      = Split-Path -Parent $PSScriptRoot
$Dist      = Join-Path $Root 'dist'
$Unpacked  = Join-Path $Dist 'win-unpacked'
$CacheDir  = Join-Path $Root '.build-cache'
$Resources = Join-Path $Root 'resources'
$ModelsDir = Join-Path $Resources 'models'
$DocsDir   = Join-Path $Resources 'documents'
$LlamaDir  = Join-Path $Resources 'llama'
$PythonDir = Join-Path $Resources 'python'
$PkgDir    = Join-Path $Root 'packages\aristo-agent'
$AppZip    = Join-Path $Dist 'Aristo-Windows-app.zip'
$ModelsZip = Join-Path $Dist 'Aristo-Windows-models.zip'

function Info($m) { Write-Host "==> $m" -ForegroundColor Cyan }
function Ok  ($m) { Write-Host "    $m" -ForegroundColor Green }
function Warn($m) { Write-Host "WARNING: $m" -ForegroundColor Yellow }
function Die ($m) { Write-Host "ERROR: $m" -ForegroundColor Red; exit 1 }

# -- Helpers -------------------------------------------------------------------

# Create a STORED (uncompressed) zip. Store, not deflate: GGUF weights are
# incompressible, so deflate just burns CPU. Uses .NET ZipArchive directly.
function New-StoredZip {
  param(
    [Parameter(Mandatory)] [string]   $OutFile,
    [Parameter(Mandatory)] [string]   $SourceDir,
    [string]                          $ArcPrefix,
    [string[]]                        $ExcludeDirs = @(),
    [string[]]                        $IncludeFiles = $null
  )
  Add-Type -AssemblyName System.IO.Compression | Out-Null
  if (Test-Path $OutFile) { Remove-Item $OutFile -Force }
  $src = (Resolve-Path $SourceDir).Path.TrimEnd('\')
  $fs  = [System.IO.File]::Open($OutFile, [System.IO.FileMode]::Create)
  $zip = New-Object System.IO.Compression.ZipArchive($fs, [System.IO.Compression.ZipArchiveMode]::Create)
  $files = if ($null -ne $IncludeFiles) { $IncludeFiles | ForEach-Object { Get-Item -LiteralPath $_ } }
           else { Get-ChildItem -LiteralPath $src -Recurse -File }
  try {
    $files | ForEach-Object {
      $full = $_.FullName
      foreach ($ex in $ExcludeDirs) {
        if ($full.StartsWith($ex, [System.StringComparison]::OrdinalIgnoreCase)) { return }
      }
      $rel   = $full.Substring($src.Length).TrimStart('\', '/') -replace '\\', '/'
      $entry = if ($ArcPrefix) { "$ArcPrefix/$rel" } else { $rel }
      $e   = $zip.CreateEntry($entry, [System.IO.Compression.CompressionLevel]::NoCompression)
      $out = $e.Open()
      $in  = [System.IO.File]::OpenRead($full)
      try { $in.CopyTo($out, 1MB) } finally { $in.Dispose(); $out.Dispose() }
    }
  } finally { $zip.Dispose(); $fs.Dispose() }
}

# Split a file into zero-padded .partNN chunks for GitHub's 2 GB/file limit.
function Split-IntoParts {
  param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][int]$ChunkMB)
  $chunk = [int64]$ChunkMB * 1MB
  $parts = @()
  $in = [System.IO.File]::OpenRead($Path)
  try {
    $buf = New-Object byte[] (4MB)
    $idx = 0
    while ($true) {
      $partPath = "{0}.part{1:D2}" -f $Path, $idx
      $out = [System.IO.File]::Open($partPath, [System.IO.FileMode]::Create)
      $written = [int64]0
      try {
        while ($written -lt $chunk) {
          $want = [int][math]::Min($buf.Length, $chunk - $written)
          $read = $in.Read($buf, 0, $want)
          if ($read -le 0) { break }
          $out.Write($buf, 0, $read)
          $written += $read
        }
      } finally { $out.Dispose() }
      if ($written -eq 0) { Remove-Item $partPath -Force; break }
      $parts += $partPath
      $idx++
      if ($in.Position -ge $in.Length) { break }
    }
  } finally { $in.Dispose() }
  return $parts
}

function Get-SizeStr($path) {
  if (-not (Test-Path $path)) { return 'missing' }
  $mb = (Get-Item $path).Length / 1MB
  if ($mb -ge 1024) { '{0:N2} GB' -f ($mb / 1024) } else { '{0:N0} MB' -f $mb }
}

function Initialize-WinCodeSignCache {
  param([string]$Version = '2.6.0')
  $cacheRoot = Join-Path $env:LOCALAPPDATA 'electron-builder\Cache\winCodeSign'
  $dst = Join-Path $cacheRoot "winCodeSign-$Version"
  if (Test-Path (Join-Path $dst 'windows-10')) { Ok 'winCodeSign cache already present'; return }
  $z = Join-Path $Root 'node_modules\7zip-bin\win\x64\7za.exe'
  if (-not (Test-Path $z)) { Warn 'bundled 7za not found; skipping winCodeSign pre-seed'; return }
  $arc = Join-Path $cacheRoot "winCodeSign-$Version.7z"
  $url = "https://github.com/electron-userland/electron-builder-binaries/releases/download/winCodeSign-$Version/winCodeSign-$Version.7z"
  try {
    New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
    if (-not (Test-Path $arc)) { Ok 'fetching winCodeSign helper'; Invoke-WebRequest -Uri $url -OutFile $arc }
    if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
    & $z x $arc "-o$dst" '-x!darwin' '-x!linux' -y | Out-Null
    if ($LASTEXITCODE -eq 0 -and (Test-Path (Join-Path $dst 'windows-10'))) {
      Ok 'winCodeSign cache seeded (no symlinks)'
    } else {
      Warn 'winCodeSign pre-seed failed; electron-builder will extract it itself (may need admin/Developer Mode).'
    }
  } catch {
    Warn "winCodeSign pre-seed error: $($_.Exception.Message)"
  }
}

# Resolve a GGUF model (including shards if split) inside resources\models.
function Find-GgufFiles {
  param([string]$ConfiguredFile, [string]$Hint, [string]$ExcludeHint = '')
  if (-not (Test-Path $ModelsDir)) { return @() }
  $primary = $null
  if ($ConfiguredFile) {
    $exact = Join-Path $ModelsDir $ConfiguredFile
    if (Test-Path $exact) { $primary = Get-Item -LiteralPath $exact }
  }
  if (-not $primary) {
    $cands = Get-ChildItem -Path $ModelsDir -File -Filter '*.gguf' | Sort-Object Name
    foreach ($c in $cands) {
      $lc = $c.Name.ToLowerInvariant()
      if ($lc.Contains('mmproj')) { continue }
      if ($ExcludeHint -and $lc.Contains($ExcludeHint.ToLowerInvariant())) { continue }
      if ($lc -match '-(\d{5})-of-\d{5}\.gguf$' -and $Matches[1] -ne '00001') { continue }
      if ($lc.Contains($Hint.ToLowerInvariant())) { $primary = $c; break }
    }
  }
  if (-not $primary) { return @() }
  if ($primary.Name -match '^(.*)-\d{5}-of-\d{5}\.gguf$') {
    $prefix = $Matches[1] + '-'
    return @(Get-ChildItem -Path $ModelsDir -File -Filter '*.gguf' |
      Where-Object { $_.Name.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase) } |
      Sort-Object Name | Select-Object -ExpandProperty FullName)
  }
  return @($primary.FullName)
}

function Resolve-LlamaReleaseTag {
  if ($LlamaTag) { return $LlamaTag }
  $headers = @{ 'User-Agent' = 'aristo-build'; Accept = 'application/vnd.github+json' }
  $ghToken = if ($env:GITHUB_TOKEN) { $env:GITHUB_TOKEN } elseif ($env:GH_TOKEN) { $env:GH_TOKEN } else { '' }
  if ($ghToken) { $headers['Authorization'] = "Bearer $ghToken" }
  $rels = Invoke-RestMethod -Uri 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10' -Headers $headers
  $match = $rels | Where-Object { $_.tag_name -match '^b\d+$' } | Select-Object -First 1
  if (-not $match) { Die 'Could not resolve latest ggml-org/llama.cpp release tag. Pass -LlamaTag explicitly.' }
  return $match.tag_name
}

function Expand-LlamaZip {
  param([string]$ZipPath, [string]$DestDir)
  Add-Type -AssemblyName System.IO.Compression.FileSystem | Out-Null
  $zip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
  try {
    foreach ($e in $zip.Entries) {
      if ($e.FullName.EndsWith('/')) { continue }
      $leaf = [System.IO.Path]::GetFileName($e.FullName)
      if ($leaf -eq 'llama-server.exe' -or $leaf -like '*.dll') {
        $dest = Join-Path $DestDir $leaf
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dest, $true)
      }
    }
  } finally { $zip.Dispose() }
}

function Invoke-IsolatedPython {
  param(
    [Parameter(Mandatory)] [string]   $PythonExe,
    [Parameter(Mandatory)] [string[]] $Arguments,
    [string]                          $PythonPath = ''
  )
  $saved = @{
    PYTHONNOUSERSITE = $env:PYTHONNOUSERSITE
    PYTHONUTF8       = $env:PYTHONUTF8
    PYTHONHOME       = $env:PYTHONHOME
    PYTHONPATH       = $env:PYTHONPATH
  }
  try {
    $env:PYTHONNOUSERSITE = '1'
    $env:PYTHONUTF8       = '1'
    Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
    if ($PythonPath) { $env:PYTHONPATH = $PythonPath }
    else { Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue }
    & $PythonExe @Arguments | Out-Host
    return $LASTEXITCODE
  } finally {
    foreach ($k in $saved.Keys) {
      if ($null -eq $saved[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
      else { Set-Item "Env:$k" -Value $saved[$k] }
    }
  }
}

function Test-BundledPython {
  param(
    [Parameter(Mandatory)] [string] $PythonExe,
    [Parameter(Mandatory)] [string] $EngineDir
  )
  if (-not (Test-Path $PythonExe)) { return $false }
  $code = 'import sys, fastapi, uvicorn, tiktoken, numpy; import server.api, server.launch, server.tokenizer, server.q4_engine; print("Python", sys.version.split()[0], "fastapi", fastapi.__version__, "uvicorn", uvicorn.__version__, "tiktoken", tiktoken.__version__, "numpy", numpy.__version__)'
  $rc = Invoke-IsolatedPython -PythonExe $PythonExe -Arguments @('-c', $code) -PythonPath $EngineDir
  return ($rc -eq 0)
}

function Enable-EmbeddableSitePackages {
  param([Parameter(Mandatory)] [string] $Dir)
  $pth = Get-ChildItem -Path $Dir -Filter 'python*._pth' -File | Select-Object -First 1
  if (-not $pth) { Die "No python*._pth file found in $Dir" }
  $lines = [System.IO.File]::ReadAllLines($pth.FullName)
  $out = New-Object System.Collections.Generic.List[string]
  $hasSitePackages = $false
  $hasImportSite = $false
  foreach ($line in $lines) {
    $trimmed = $line.Trim()
    if ($trimmed -eq 'Lib\site-packages') { $hasSitePackages = $true }
    if ($trimmed -eq '#import site' -or $trimmed -eq 'import site') {
      if (-not $hasSitePackages) {
        $out.Add('Lib\site-packages')
        $hasSitePackages = $true
      }
      $out.Add('import site')
      $hasImportSite = $true
      continue
    }
    $out.Add($line)
  }
  if (-not $hasSitePackages) { $out.Add('Lib\site-packages') }
  if (-not $hasImportSite) { $out.Add('import site') }
  # Write UTF-8 WITHOUT BOM (PowerShell 5.1 Set-Content -Encoding UTF8 emits a BOM that breaks ._pth).
  $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
  [System.IO.File]::WriteAllText($pth.FullName, (($out -join "`r`n") + "`r`n"), $utf8NoBom)

  # Embeddable Python with ._pth ignores PYTHONPATH and cwd; add a sitecustomize.py
  # in Lib\site-packages so Aristo's isolated PYTHONPATH (qwen4-lite engine dir) is honored.
  $sitePkg = Join-Path $Dir 'Lib\site-packages'
  New-Item -ItemType Directory -Force -Path $sitePkg | Out-Null
  $siteCustomize = @(
    'import os, sys'
    '_pp = os.environ.get("PYTHONPATH", "")'
    'if _pp:'
    '    for _p in reversed(_pp.split(os.pathsep)):'
    '        if _p and _p not in sys.path:'
    '            sys.path.insert(0, _p)'
  ) -join "`r`n"
  [System.IO.File]::WriteAllText((Join-Path $sitePkg 'sitecustomize.py'), ($siteCustomize + "`r`n"), $utf8NoBom)
  Ok "patched $($pth.Name) (enabled Lib\site-packages + import site + sitecustomize.py)"
}

# -- Pre-flight ----------------------------------------------------------------
if ($env:OS -ne 'Windows_NT') { Die 'This script must run on Windows. For a macOS cross-build use scripts/build-windows.sh.' }
foreach ($exe in 'node', 'npm', 'npx') {
  if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { Die "$exe was not found on PATH." }
}
New-Item -ItemType Directory -Force -Path $CacheDir, $Dist | Out-Null

if (-not $Force -and $Portable -and (Test-Path $AppZip) -and (Test-Path $ModelsZip)) {
  Info 'Bundles already exist (use -Force to rebuild):'
  Ok ("{0}  ({1})" -f $AppZip,    (Get-SizeStr $AppZip))
  Ok ("{0}  ({1})" -f $ModelsZip, (Get-SizeStr $ModelsZip))
  exit 0
}

$drive = (Get-Item $Root).PSDrive
$freeGB = [math]::Floor($drive.Free / 1GB)
if ($freeGB -lt 15) { Warn "only ${freeGB} GB free on $($drive.Name): - build needs ~15 GB headroom." }

if (-not (Test-Path (Join-Path $PkgDir 'package.json'))) { Die "agent package missing: $PkgDir" }
$buildCfg = (Get-Content (Join-Path $Root 'package.json') -Raw | ConvertFrom-Json).build
if (-not ($buildCfg.files -contains 'packages/**/*')) {
  Die 'package.json build.files is missing "packages/**/*" - the agent package would not be bundled.'
}
$pkgJson   = Get-Content (Join-Path $PkgDir 'package.json') -Raw | ConvertFrom-Json
$modelId   = $pkgJson.model.id
$modelFile = $pkgJson.model.file
$embedId   = $pkgJson.embed_model.id
$embedFile = $pkgJson.embed_model.file

if (-not (Test-Path $DocsDir) -or -not (Get-ChildItem $DocsDir -File -Recurse -ErrorAction SilentlyContinue)) {
  Warn 'resources\documents is empty - the bundle will ship with NO documents to answer from.'
}

$chatFiles  = Find-GgufFiles -ConfiguredFile $modelFile -Hint 'qwen3.8' -ExcludeHint $embedId
$embedFiles = Find-GgufFiles -ConfiguredFile $embedFile -Hint $embedId
if ($chatFiles.Count -gt 0)  { Ok ("chat model staged: {0}" -f (($chatFiles | ForEach-Object { Split-Path $_ -Leaf }) -join ', ')) }
else { Warn "chat model '$modelId' ($modelFile) not found in $ModelsDir." }
if ($embedFiles.Count -gt 0) { Ok ("embedding model staged: {0}" -f (($embedFiles | ForEach-Object { Split-Path $_ -Leaf }) -join ', ')) }
else { Warn "embedding model '$embedId' ($embedFile) not found in $ModelsDir." }

$shipFiles = @($chatFiles) + @($embedFiles)
if (-not $SkipModels -and $shipFiles.Count -eq 0) {
  Die "No GGUF models found in $ModelsDir (place $modelFile and $embedFile there, or pass -SkipModels)."
}

$tag = Resolve-LlamaReleaseTag
Info "Build plan: runtime='llama.cpp $tag ($Cuda)', python='$PythonVersion-embed-amd64', model='$modelId', embed='$embedId', docs='$DocsDir', out='$Dist'"

# -- 1. Windows llama.cpp runtime ----------------------------------------------
Info '[1/6] Preparing Windows llama.cpp runtime'
$binAsset = if ($Cuda -eq 'none') { "llama-$tag-bin-win-cpu-x64.zip" } else { "llama-$tag-bin-win-$Cuda-x64.zip" }
$binUrl   = "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$binAsset"
$binZip   = Join-Path $CacheDir $binAsset

if ($RefreshLlama -or -not (Test-Path $binZip)) {
  Ok "downloading $binUrl"
  Invoke-WebRequest -Uri $binUrl -OutFile $binZip
} else {
  Ok "using cached $binZip"
}

if (Test-Path $LlamaDir) { Remove-Item $LlamaDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $LlamaDir | Out-Null
Expand-LlamaZip -ZipPath $binZip -DestDir $LlamaDir

if ($Cuda -ne 'none') {
  $cudartAsset = "cudart-llama-bin-win-$Cuda-x64.zip"
  $cudartUrl   = "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$cudartAsset"
  $cudartZip   = Join-Path $CacheDir "$tag-$cudartAsset"
  if ($RefreshLlama -or -not (Test-Path $cudartZip)) {
    Ok "downloading $cudartUrl"
    Invoke-WebRequest -Uri $cudartUrl -OutFile $cudartZip
  } else {
    Ok "using cached $cudartZip"
  }
  Expand-LlamaZip -ZipPath $cudartZip -DestDir $LlamaDir
}

if (-not (Test-Path (Join-Path $LlamaDir 'llama-server.exe'))) {
  Die 'llama-server.exe was not extracted - check the llama.cpp release archive.'
}
$dllCount = (Get-ChildItem -Path $LlamaDir -Filter '*.dll' -ErrorAction SilentlyContinue).Count
Ok ("llama-server runtime: {0}, {1} DLLs ({2})" -f (Get-SizeStr (Join-Path $LlamaDir 'llama-server.exe')), $dllCount, $Cuda)

# -- 2. Bundled Windows Python Embeddable runtime (qwen4-lite) -----------------
Info "[2/6] Preparing bundled Windows Python $PythonVersion runtime (qwen4-lite)"
$pyExe        = Join-Path $PythonDir 'python.exe'
$q4EngineDir  = Join-Path $Root 'engines\qwen4-lite'
$pyZipName    = "python-$PythonVersion-embed-amd64.zip"
$pyUrl        = "https://www.python.org/ftp/python/$PythonVersion/$pyZipName"
$pyZip        = Join-Path $CacheDir $pyZipName
$getPipUrl    = 'https://bootstrap.pypa.io/get-pip.py'
$getPipFile   = Join-Path $CacheDir 'get-pip.py'
$pipCacheDir  = Join-Path $CacheDir 'pip-cache'
$pyDeps       = @('fastapi', 'uvicorn', 'tiktoken', 'numpy')

if (-not $RefreshPython -and (Test-BundledPython -PythonExe $pyExe -EngineDir $q4EngineDir)) {
  Ok "reusing staged Python runtime at $PythonDir (pass -RefreshPython to rebuild)"
} else {
  if ($RefreshPython -or -not (Test-Path $pyZip)) {
    Ok "downloading $pyUrl"
    Invoke-WebRequest -Uri $pyUrl -OutFile $pyZip
  } else {
    Ok "using cached $pyZip"
  }
  if ($RefreshPython -or -not (Test-Path $getPipFile)) {
    Ok "downloading $getPipUrl"
    Invoke-WebRequest -Uri $getPipUrl -OutFile $getPipFile
  } else {
    Ok "using cached $getPipFile"
  }

  if (Test-Path $PythonDir) { Remove-Item $PythonDir -Recurse -Force }
  New-Item -ItemType Directory -Force -Path $PythonDir | Out-Null
  Add-Type -AssemblyName System.IO.Compression.FileSystem | Out-Null
  [System.IO.Compression.ZipFile]::ExtractToDirectory($pyZip, $PythonDir)
  if (-not (Test-Path $pyExe)) { Die "python.exe was not extracted from $pyZip" }

  Enable-EmbeddableSitePackages -Dir $PythonDir
  New-Item -ItemType Directory -Force -Path (Join-Path $PythonDir 'Lib\site-packages'), $pipCacheDir | Out-Null

  Ok 'bootstrapping pip into embeddable Python'
  $rc = Invoke-IsolatedPython -PythonExe $pyExe -Arguments @($getPipFile, '--no-warn-script-location')
  if ($rc -ne 0) { Die "get-pip.py failed with exit code $rc" }

  Ok ("installing qwen4-lite dependencies: {0}" -f ($pyDeps -join ', '))
  $pipArgs = @('-m', 'pip', 'install', '--prefer-binary', '--no-warn-script-location', '--cache-dir', $pipCacheDir) + $pyDeps
  $rc = Invoke-IsolatedPython -PythonExe $pyExe -Arguments $pipArgs
  if ($rc -ne 0) { Die "pip install failed with exit code $rc" }

  Ok 'running bundled Python smoke test'
  if (-not (Test-BundledPython -PythonExe $pyExe -EngineDir $q4EngineDir)) {
    Die 'Bundled Python smoke test failed (fastapi, uvicorn, tiktoken, numpy, server.*).'
  }
}
$pySizeMB = [math]::Round(((Get-ChildItem -Path $PythonDir -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Ok ("bundled Python runtime ready: {0} MB total" -f $pySizeMB)

# -- 2b. Bundle VC++ 14.40+ CRT DLLs (msvcp140.dll etc.) ----------------------
# VS 2022 17.10+ (14.40+) changed std::mutex to constexpr zero-init, which crashes
# with a NULL dereference on older Windows System32 msvcp140.dll (e.g. 14.22 on
# clean Windows Server 2022). Bundling the 14.40+ CRT DLLs next to both
# python.exe (which loads q4gpu.dll) and llama-server.exe makes the app 100%
# self-contained without requiring a VC++ Redistributable install on the client.
Info 'Bundling VC++ 14.40+ CRT DLLs (msvcp140.dll, vcruntime140.dll, ...)'
$crtDlls = @('msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'concrt140.dll')
$crtSrcDir = $null
$crtSearchDirs = @()
$vsRoots = @(
  'C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Redist\MSVC',
  'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Redist\MSVC',
  'C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Redist\MSVC'
)
foreach ($vr in $vsRoots) {
  if (Test-Path $vr) {
    $found = Get-ChildItem -Path $vr -Directory -ErrorAction SilentlyContinue |
      Sort-Object Name -Descending |
      ForEach-Object { Join-Path $_.FullName 'x64\Microsoft.VC143.CRT' } |
      Where-Object { Test-Path (Join-Path $_ 'msvcp140.dll') }
    $crtSearchDirs += $found
  }
}
$crtSearchDirs += 'C:\Windows\System32'
foreach ($d in $crtSearchDirs) {
  $cand = Join-Path $d 'msvcp140.dll'
  if (-not (Test-Path $cand)) { continue }
  $ver = (Get-Item $cand).VersionInfo.FileVersionRaw
  if ($ver -ge [version]'14.40.0.0') {
    $crtSrcDir = $d
    Ok "using VC++ CRT $ver from $d"
    break
  }
}
if (-not $crtSrcDir) {
  Die 'Could not find VC++ CRT msvcp140.dll >= 14.40 on build host (needed for MSVC 17.10+ std::mutex ABI).'
}
foreach ($dll in $crtDlls) {
  $src = Join-Path $crtSrcDir $dll
  if (Test-Path $src) {
    Copy-Item -LiteralPath $src -Destination (Join-Path $PythonDir $dll) -Force
    Copy-Item -LiteralPath $src -Destination (Join-Path $LlamaDir $dll) -Force
  }
}

# -- 3. Install dependencies (pulls the Windows canvas binary) ------------------
Info '[3/6] npm install (fetches @napi-rs/canvas-win32-x64-msvc)'
Push-Location $Root
try {
  npm install --no-audit --no-fund
  if ($LASTEXITCODE -ne 0) { Die 'npm install failed.' }

  # -- 4. Next.js static export + electron-builder ----------------------------
  Info '[4/6] next build'
  npx next build
  if ($LASTEXITCODE -ne 0) { Die 'next build failed.' }

  Initialize-WinCodeSignCache
  if (Test-Path $Unpacked) { Remove-Item $Unpacked -Recurse -Force }
  if ($Portable) {
    Info '[5/6] electron-builder --win --x64 --dir (portable)'
    npx electron-builder --win --x64 --dir --publish never
  } else {
    Info '[5/6] electron-builder --win --x64 (NSIS installer)'
    Get-ChildItem $Dist -Filter 'Aristo-Setup-*.exe' -ErrorAction SilentlyContinue | Remove-Item -Force
    npx electron-builder --win --x64 --publish never
  }
  if ($LASTEXITCODE -ne 0) { Die 'electron-builder failed.' }
} finally { Pop-Location }

if (-not (Test-Path $Unpacked)) { Die 'dist\win-unpacked was not produced.' }

# -- 3b. Regression guards -----------------------------------------------------
Info 'Verifying the bundle'
$canvas = Get-ChildItem -Path (Join-Path $Unpacked 'resources\app.asar.unpacked') -Recurse -Filter 'skia.win32-x64-msvc.node' -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $canvas) { Die 'canvas Windows binary (skia.win32-x64-msvc.node) is NOT in the bundle.' }
Ok "canvas win32 binary present: $($canvas.FullName.Substring($Unpacked.Length+1))"
$asar = Join-Path $Unpacked 'resources\app.asar'
if (-not (Test-Path $asar)) { Die 'resources\app.asar missing from the bundle.' }
Ok ("app.asar present: {0}" -f (Get-SizeStr $asar))
$bundledLlama = Join-Path $Unpacked 'resources\llama\llama-server.exe'
if (-not (Test-Path $bundledLlama)) { Die 'resources\llama\llama-server.exe missing from the bundle.' }
Ok ("bundled llama-server.exe present: {0}" -f (Get-SizeStr $bundledLlama))
$bundledPython = Join-Path $Unpacked 'resources\python\python.exe'
if (-not (Test-Path $bundledPython)) { Die 'resources\python\python.exe missing from the bundle.' }
$bundledQ4Engine = Join-Path $Unpacked 'resources\qwen4-lite'
if (-not (Test-Path (Join-Path $bundledQ4Engine 'server\launch.py'))) {
  Die 'resources\qwen4-lite\server\launch.py missing from the bundle.'
}
if (-not (Test-BundledPython -PythonExe $bundledPython -EngineDir $bundledQ4Engine)) {
  Die 'Packaged resources\python\python.exe failed qwen4-lite import smoke test.'
}
Ok ("bundled python.exe present & verified: {0}" -f (Get-SizeStr $bundledPython))
foreach ($crtCheck in @(
  (Join-Path $Unpacked 'resources\python\msvcp140.dll'),
  (Join-Path $Unpacked 'resources\llama\msvcp140.dll')
)) {
  if (-not (Test-Path $crtCheck)) { Die "$crtCheck missing from the bundle." }
  $cv = (Get-Item $crtCheck).VersionInfo.FileVersionRaw
  if ($cv -lt [version]'14.40.0.0') { Die "$crtCheck version $cv < 14.40 (incompatible with MSVC 17.10+ std::mutex ABI)." }
  Ok ("bundled CRT verified: {0} ({1})" -f $crtCheck.Substring($Unpacked.Length+1), $cv)
}

# -- 6. Zip: app + GGUF models, split for GitHub's 2 GB/file limit ------------
if ($Portable) {
  Info '[6/6] Creating portable zip(s)'
  Ok 'app zip (no models)...'
  New-StoredZip -OutFile $AppZip -SourceDir $Unpacked -ArcPrefix 'win-unpacked'
  Ok ("{0}  ({1})" -f (Split-Path $AppZip -Leaf), (Get-SizeStr $AppZip))
  if (-not $SkipModels) {
    Ok 'models zip...'
    New-StoredZip -OutFile $ModelsZip -SourceDir $ModelsDir -ArcPrefix 'win-unpacked/resources/models' -IncludeFiles $shipFiles
    Ok ("{0}  ({1})" -f (Split-Path $ModelsZip -Leaf), (Get-SizeStr $ModelsZip))
    if ($SplitSizeMB -gt 0 -and (Get-Item $ModelsZip).Length -gt ([int64]$SplitSizeMB * 1MB)) {
      Ok ("splitting models zip into <{0} MB parts..." -f $SplitSizeMB)
      Get-ChildItem -Path $Dist -Filter 'Aristo-Windows-models.zip.part*' -ErrorAction SilentlyContinue | Remove-Item -Force
      $parts = Split-IntoParts -Path $ModelsZip -ChunkMB $SplitSizeMB
      foreach ($p in $parts) { Ok ("  {0}  ({1})" -f (Split-Path $p -Leaf), (Get-SizeStr $p)) }
    }
  }
  Write-Host ''
  Write-Host 'Build complete (portable)' -ForegroundColor Green
  Ok ("{0}  ({1})" -f $AppZip, (Get-SizeStr $AppZip))
  if (-not $SkipModels) { Ok ("{0}  ({1})" -f $ModelsZip, (Get-SizeStr $ModelsZip)) }
}
else {
  Info '[6/6] Building model parts for the installer'
  $setup = Get-ChildItem $Dist -Filter 'Aristo-Setup-*.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $setup) { Die 'NSIS installer (Aristo-Setup-*.exe) was not produced.' }
  Ok ("installer: {0}  ({1})" -f $setup.Name, (Get-SizeStr $setup.FullName))
  if ($SkipModels) {
    Write-Host ''
    Write-Host 'Build complete (installer, NO models - standalone distribution)' -ForegroundColor Green
    Write-Host 'Release / install:' -ForegroundColor Cyan
    Write-Host ("  - Upload {0} plus the GGUF assets from scripts/package-model-assets.py" -f $setup.Name)
    Write-Host '    (Aristo-model-qwen3.8-27b.zip[.partNN] + Aristo-model-core-embeddings.zip + .sha256).'
    Write-Host '  - Operator: run the installer, then extract both model zips into <install>\resources\models.'
    return
  }
  Ok 'model zip (GGUF)...'
  New-StoredZip -OutFile $ModelsZip -SourceDir $ModelsDir -ArcPrefix '' -IncludeFiles $shipFiles
  $chunk = if ($SplitSizeMB -gt 0) { $SplitSizeMB } else { 1900 }
  Ok ("splitting model zip into <{0} MB parts..." -f $chunk)
  Get-ChildItem -Path $Dist -Filter 'Aristo-Windows-models.zip.part*' -ErrorAction SilentlyContinue | Remove-Item -Force
  $parts = Split-IntoParts -Path $ModelsZip -ChunkMB $chunk
  Remove-Item $ModelsZip -Force
  foreach ($p in $parts) { Ok ("  {0}  ({1})" -f (Split-Path $p -Leaf), (Get-SizeStr $p)) }
  Write-Host ''
  Write-Host 'Build complete (installer)' -ForegroundColor Green
  Ok ("{0}  ({1})" -f $setup.Name, (Get-SizeStr $setup.FullName))
  Ok ("model parts: {0}" -f $parts.Count)
}
