<#
.SYNOPSIS
  Build the Zero-PCIe BitSplit-Spec bare-metal Rust + CUDA + AVX-VNNI engine on Windows.

.PARAMETER CudaArch
  Target NVIDIA GPU compute capability (default: sm_75 for Turing / RTX 20-series).
  Examples: sm_75 (RTX 20xx), sm_86 (RTX 30xx), sm_89 (RTX 40xx).

.PARAMETER CudaPath
  Optional explicit path to CUDA Toolkit (defaults to $env:CUDA_PATH or newest installed v12.*).
#>
[CmdletBinding()]
param(
    [string]$CudaArch = 'sm_75',
    [string]$CudaPath = ''
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location $root

# 1. Locate nvcc.exe
if (-not $CudaPath) {
    if ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH 'bin\nvcc.exe'))) {
        $CudaPath = $env:CUDA_PATH
    } else {
        $found = Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*' -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            Where-Object { Test-Path (Join-Path $_.FullName 'bin\nvcc.exe') } |
            Select-Object -First 1
        if ($found) { $CudaPath = $found.FullName }
    }
}
if (-not $CudaPath) {
    throw 'CUDA Toolkit (nvcc.exe) not found. Install CUDA 12.x or pass -CudaPath "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8".'
}
$nvcc = Join-Path $CudaPath 'bin\nvcc.exe'

# 2. Locate MSVC vcvars64.bat via vswhere.exe
$vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
$vcvars = $null
if (Test-Path $vswhere) {
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vsInstall) {
        $cand = Join-Path $vsInstall 'VC\Auxiliary\Build\vcvars64.bat'
        if (Test-Path $cand) { $vcvars = $cand }
    }
}
if (-not $vcvars) {
    foreach ($ed in @('BuildTools', 'Community', 'Professional', 'Enterprise')) {
        foreach ($yr in @('2022', '2019')) {
            foreach ($pf in @('C:\Program Files\Microsoft Visual Studio', 'C:\Program Files (x86)\Microsoft Visual Studio')) {
                $cand = "$pf\$yr\$ed\VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path $cand) { $vcvars = $cand; break }
            }
            if ($vcvars) { break }
        }
        if ($vcvars) { break }
    }
}
if (-not $vcvars) {
    throw 'MSVC x64 Build Tools (vcvars64.bat) not found. Install Visual Studio 2022 C++ Build Tools.'
}

$env:RUSTFLAGS = '-C target-cpu=native'

Write-Host "[1/3] Compiling CUDA ($CudaArch) Transformer + BitSplit library (engine_cuda.dll)..."
$cmd = "`"$vcvars`" >nul && `"$nvcc`" -O3 -arch=$CudaArch -Xptxas=-v --shared -cudart static -lcublas -Xcompiler `"/O2 /MD`" -o `"$root\engine_cuda.dll`" `"$root\engine_cuda.cu`""
cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) { throw "nvcc build failed with exit code $LASTEXITCODE" }

Write-Host '[2/3] Compiling bare-metal Rust engine (bitsplit_llm.exe, 0 external crates)...'
& cargo build --release
if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }

Write-Host '[3/3] Copying bitsplit_llm.exe next to engine_cuda.dll...'
$targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $root 'target' }
Copy-Item (Join-Path $targetDir 'release\bitsplit_llm.exe') (Join-Path $root 'bitsplit_llm.exe') -Force
Get-Item (Join-Path $root 'bitsplit_llm.exe'), (Join-Path $root 'engine_cuda.dll'), (Join-Path $root 'engine_cuda.lib') |
    Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize
