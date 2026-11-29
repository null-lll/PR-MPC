param([string]$Python312 = '')

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
New-Item -ItemType Directory -Force "$ProjectRoot\.cache\tmp", "$ProjectRoot\.cache\pip" | Out-Null
$env:TEMP = "$ProjectRoot\.cache\tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = "$ProjectRoot\.cache\pip"
$Python = "$ProjectRoot\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    if ($Python312) {
        & $Python312 -m venv "$ProjectRoot\.venv"
    } elseif (Test-Path -LiteralPath 'D:\Miniconda\envs\gscq-ai\python.exe') {
        & 'D:\Miniconda\envs\gscq-ai\python.exe' -m venv "$ProjectRoot\.venv"
    } else {
        py -3.12 -m venv "$ProjectRoot\.venv"
    }
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required; install it or create .venv with an existing Python 3.12 interpreter.' }
}
& $Python -c "import sys; assert sys.version_info[:2] == (3, 12), 'Use Python 3.12'"
if ($LASTEXITCODE -ne 0) { throw 'Unexpected Python version' }
$CachedTorch = "$ProjectRoot\.cache\wheels\torch-2.8.0+cu128-cp312-cp312-win_amd64.whl"
if (Test-Path -LiteralPath $CachedTorch) {
    $ExpectedHash = '0ad925202387f4e7314302a1b4f8860fa824357f9b1466d7992bf276370ebcff'
    if ((Get-FileHash -LiteralPath $CachedTorch -Algorithm SHA256).Hash.ToLower() -ne $ExpectedHash) {
        throw 'Cached PyTorch wheel does not match the official SHA256'
    }
    & $Python -m pip install $CachedTorch
} else {
    & $Python -m pip install -r requirements-torch.txt
}
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed' }
& $Python -m pip install -e '.[dev]'
if ($LASTEXITCODE -ne 0) { throw 'Project installation failed' }
& $Python scripts/check_environment.py --require-cuda
if ($LASTEXITCODE -ne 0) { throw 'Environment validation failed' }
& $Python scripts/lock_environment.py
if ($LASTEXITCODE -ne 0) { throw 'Dependency snapshot failed' }
Write-Host 'Setup complete. See outputs/setup/environment_report.json'
