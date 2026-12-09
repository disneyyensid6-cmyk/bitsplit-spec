[CmdletBinding()]
param(
    [string]$CudaArch = 'sm_75',
    [string]$CudaPath = ''
)

$ErrorActionPreference = 'Stop'
$BenchDir = $PSScriptRoot
Set-Location $BenchDir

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
if (-not $CudaPath) { throw 'CUDA Toolkit (nvcc.exe) not found.' }
$nvcc = Join-Path $CudaPath 'bin\nvcc.exe'

$vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
$vcvars = $null
if (Test-Path $vswhere) {
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vsInstall) {
        $cand = Join-Path $vsInstall 'VC\Auxiliary\Build\vcvars64.bat'
        if (Test-Path $cand) { $vcvars = $cand }
    }
}
if (-not $vcvars) { throw 'MSVC x64 Build Tools (vcvars64.bat) not found.' }

$env:RUSTFLAGS = '-C target-cpu=native'

Write-Host "[1/3] Compiling CUDA ($CudaArch) microbenchmark library (bitsplit_cuda.dll)..."
cmd /c "call `"$vcvars`" >nul && `"$nvcc`" -O3 -arch=$CudaArch --shared -cudart static -Xcompiler `"/O2 /W3`" -o `"$BenchDir\bitsplit_cuda.dll`" `"$BenchDir\cuda_kernels.cu`""
if ($LASTEXITCODE -ne 0) { throw "nvcc build failed with exit code $LASTEXITCODE" }

Write-Host '[2/3] Compiling bare-metal Rust microbenchmark (cargo build --release)...'
cargo build --release
if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }

Write-Host '[3/3] Copying bitsplit_bench.exe next to bitsplit_cuda.dll...'
$targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $BenchDir 'target' }
Copy-Item -Force (Join-Path $targetDir 'release\bitsplit_bench.exe') (Join-Path $BenchDir 'bitsplit_bench.exe')
Get-Item (Join-Path $BenchDir 'bitsplit_bench.exe'), (Join-Path $BenchDir 'bitsplit_cuda.dll'), (Join-Path $BenchDir 'bitsplit_cuda.lib') |
    Format-Table Name, Length, LastWriteTime -AutoSize
