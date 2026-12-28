# Pure-ASCII Windows build and smoke-test script for qwen4-lite (q4gpu.dll + test_win_port.exe).
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File engines\qwen4-lite\board\build-win.ps1 [-SkipTest]
param(
    [switch]$SkipTest,
    [string]$CudaPath = $env:CUDA_PATH
)

$ErrorActionPreference = "Stop"

$BoardDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir  = Split-Path -Parent $BoardDir
$GpuDir   = Join-Path $RootDir "gpu"
$CoreDir  = Join-Path $RootDir "core"
$EmuDir   = Join-Path $GpuDir "emu"
$BuildDir = Join-Path $BoardDir "build-win"
$ObjDir   = Join-Path $BuildDir "obj"

New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
New-Item -ItemType Directory -Force -Path $ObjDir | Out-Null

function Find-CudaToolkit {
    param([string]$Hint)
    if ($Hint -and (Test-Path (Join-Path $Hint "bin\nvcc.exe"))) {
        return $Hint
    }
    $nv = Get-Command nvcc.exe -ErrorAction SilentlyContinue
    if ($nv) {
        return (Split-Path -Parent (Split-Path -Parent $nv.Source))
    }
    $base = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $base) {
        $dirs = Get-ChildItem -Directory $base | Sort-Object Name -Descending
        foreach ($d in $dirs) {
            if (Test-Path (Join-Path $d.FullName "bin\nvcc.exe")) {
                return $d.FullName
            }
        }
    }
    throw "CUDA toolkit (nvcc.exe) not found. Set CUDA_PATH or pass -CudaPath."
}

function Import-MsvcEnv {
    $cl = Get-Command cl.exe -ErrorAction SilentlyContinue
    if ($cl) {
        Write-Host "[build-win] Using active MSVC environment: $($cl.Source)"
        return
    }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "vswhere.exe not found; install Visual Studio Build Tools (C++ x64) or run from x64 Native Tools prompt."
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw "Visual Studio C++ x64 build tools not found via vswhere.exe."
    }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) {
        throw "vcvars64.bat not found at $vcvars"
    }
    Write-Host "[build-win] Loading MSVC x64 environment from $vcvars"
    $lines = cmd /c "`"$vcvars`" >nul 2>&1 && set"
    foreach ($ln in $lines) {
        $idx = $ln.IndexOf("=")
        if ($idx -gt 0) {
            $k = $ln.Substring(0, $idx)
            $v = $ln.Substring($idx + 1)
            [System.Environment]::SetEnvironmentVariable($k, $v, "Process")
        }
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        throw "Failed to initialize cl.exe from vcvars64.bat."
    }
}

$CudaDir = Find-CudaToolkit -Hint $CudaPath
$Nvcc    = Join-Path $CudaDir "bin\nvcc.exe"
$CudaInc = Join-Path $CudaDir "include"
$CudaLibDir = Join-Path $CudaDir "lib\x64"
if (-not (Test-Path (Join-Path $CudaLibDir "cudart.lib"))) {
    throw "cudart.lib not found under $CudaLibDir"
}
$CudaLib = Join-Path $CudaLibDir "cudart.lib"
$CudaBin = Join-Path $CudaDir "bin"
$CudaBinX64 = Join-Path $CudaDir "bin\x64"
if (Test-Path $CudaBin) { $env:PATH = "$CudaBin;$env:PATH" }
if (Test-Path $CudaBinX64) { $env:PATH = "$CudaBinX64;$env:PATH" }

Import-MsvcEnv
Write-Host "[build-win] CUDA: $CudaDir"

$CommonDefs = @(
    "/DQ4_BUILD=1",
    "/DQ4_BUILD_DLL=1",
    "/D_CRT_SECURE_NO_WARNINGS",
    "/DNOMINMAX",
    "/DWIN32_LEAN_AND_MEAN"
)
$IncDirs = @(
    "/I$GpuDir",
    "/I$EmuDir",
    "/I$CoreDir",
    "/I$CudaInc"
)

$CxxFlags = @("/nologo", "/c", "/O2", "/std:c++17", "/EHsc", "/MD", "/fp:precise", "/W3") + $CommonDefs + $IncDirs
$NvccArch = @(
    "-gencode", "arch=compute_86,code=sm_86",
    "-gencode", "arch=compute_89,code=sm_89",
    "-gencode", "arch=compute_86,code=compute_86"
)
$NvccHostFlags = "/O2 /EHsc /MD /fp:precise /DQ4_BUILD=1 /DQ4_BUILD_DLL=1 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /DWIN32_LEAN_AND_MEAN"

$LibCu = @(
    "q4g_host",
    "q4g_rt_cuda",
    "q4g_mtp_kernels",
    "q4g_wide_kernels",
    "q4g_fread_kernels",
    "q4g_dread_kernels",
    "q4g_dflash2_kernels"
)
$LibCpp = @(
    "q4g_tiles",
    "q4g_twin",
    "q4g_nodes_twin",
    "q4g_state",
    "q4g_step",
    "q4g_wide",
    "q4g_fread",
    "q4g_dread",
    "q4g_model",
    "q4g_decode",
    "q4g_mtp",
    "q4g_dflash2",
    "q4g_capi"
)
$LibCore = @(
    "q4_engine",
    "q4_model",
    "q4_rowtable",
    "q4_state",
    "q4_ops",
    "q4_tensor",
    "q4_file",
    "q4_mtp"
)

$Objs = @()

foreach ($name in $LibCu) {
    $src = Join-Path $GpuDir "$name.cu"
    $obj = Join-Path $ObjDir "$name.obj"
    $Objs += $obj
    Write-Host "[nvcc] $name.cu"
    & $Nvcc @NvccArch -O3 -std=c++17 --fmad=false -allow-unsupported-compiler `
        "-I$GpuDir" "-I$EmuDir" "-I$CoreDir" "-I$CudaInc" `
        -Xcompiler "$NvccHostFlags" -c $src -o $obj
    if ($LASTEXITCODE -ne 0) { throw "nvcc failed on $src" }
}

foreach ($name in $LibCpp) {
    $src = Join-Path $GpuDir "$name.cpp"
    $obj = Join-Path $ObjDir "$name.obj"
    $Objs += $obj
    Write-Host "[cl]   gpu/$name.cpp"
    & cl.exe @CxxFlags "/Fo$obj" $src
    if ($LASTEXITCODE -ne 0) { throw "cl.exe failed on $src" }
}

foreach ($name in $LibCore) {
    $src = Join-Path $CoreDir "$name.cpp"
    $obj = Join-Path $ObjDir "core_$name.obj"
    $Objs += $obj
    Write-Host "[cl]   core/$name.cpp"
    & cl.exe @CxxFlags "/Fo$obj" $src
    if ($LASTEXITCODE -ne 0) { throw "cl.exe failed on $src" }
}

$DllPath = Join-Path $BuildDir "q4gpu.dll"
$LibPath = Join-Path $BuildDir "q4gpu.lib"
Write-Host "[link] $DllPath"
& link.exe /NOLOGO /DLL "/OUT:$DllPath" "/IMPLIB:$LibPath" @Objs $CudaLib
if ($LASTEXITCODE -ne 0) { throw "link.exe failed building $DllPath" }

$TestSrc = Join-Path $BoardDir "test_win_port.cpp"
$TestExe = Join-Path $BuildDir "test_win_port.exe"
$TestObj = Join-Path $ObjDir "test_win_port.obj"
$TestCxxFlags = @(
    "/nologo", "/c", "/O2", "/std:c++17", "/EHsc", "/MD", "/fp:precise",
    "/D_CRT_SECURE_NO_WARNINGS", "/DNOMINMAX", "/DWIN32_LEAN_AND_MEAN",
    "/I$GpuDir", "/I$CoreDir", "/I$CudaInc"
)
Write-Host "[cl]   board/test_win_port.cpp"
& cl.exe @TestCxxFlags "/Fo$TestObj" $TestSrc
if ($LASTEXITCODE -ne 0) { throw "cl.exe failed on $TestSrc" }

$TestLinkObjs = @(
    $TestObj,
    (Join-Path $ObjDir "core_q4_file.obj"),
    (Join-Path $ObjDir "core_q4_rowtable.obj"),
    (Join-Path $ObjDir "core_q4_tensor.obj")
)
Write-Host "[link] $TestExe"
& link.exe /NOLOGO "/OUT:$TestExe" @TestLinkObjs $CudaLib
if ($LASTEXITCODE -ne 0) { throw "link.exe failed building $TestExe" }

if (-not $SkipTest) {
    Write-Host "[test] Running $TestExe $DllPath"
    & $TestExe $DllPath
    if ($LASTEXITCODE -ne 0) { throw "test_win_port.exe failed with exit code $LASTEXITCODE" }
}

Write-Host "[build-win] SUCCESS: $DllPath"
