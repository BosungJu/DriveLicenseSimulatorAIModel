# Builds a self-contained zip of the report runtime: unzip it anywhere and src/report.py runs with the bundled
# .venv\Scripts\python.exe and checkpoint, without installing Python or packages on the target PC.
#
# A regular venv cannot move (pyvenv.cfg stores the absolute base Python path), so .venv\Scripts holds a relocatable
# standalone CPython (the uv-managed one in .venv-tools) with the packages installed into it directly.
# PyTorch is the CPU wheel: inference of this small LSTM runs on CPU, and the CUDA wheel is several GB.
#
# Usage (project root):
#   pwsh tools/build_runtime_package.ps1
#   pwsh tools/build_runtime_package.ps1 -Checkpoint artifacts/lstm-ratio-t050.pt -SmokeSession <session folder>

param(
    [string]$Checkpoint = "artifacts/lstm-ratio-t050.pt",
    [string]$OutputZip = "artifacts/package/DriveLicenseAIRuntime.zip",
    [string]$SmokeSession = ""
)

$ErrorActionPreference = "Stop"

$TorchVersion = "2.11.0"
$OpenAiVersion = "3.59.0"
$TorchCpuIndex = "https://download.pytorch.org/whl/cpu"
$RuntimeSources = @("src/report.py", "src/session_predict.py", "src/baseline.py", "src/model.py")

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$standalonePython = Join-Path $projectRoot ".venv-tools/python/cpython-3.12-windows-x86_64-none"
$uv = Join-Path $projectRoot ".venv-tools/uv.exe"
$checkpointPath = Join-Path $projectRoot $Checkpoint
$checkpointName = Split-Path -Leaf $checkpointPath
$outputZipPath = Join-Path $projectRoot $OutputZip

foreach ($requiredPath in @($standalonePython, $uv, $checkpointPath) + $RuntimeSources)
{
    if (-not (Test-Path $requiredPath))
    {
        throw "build_runtime_package: missing $requiredPath"
    }
}

# Every run builds in its own new temporary folder and removes only that folder, so existing data is never deleted.
$buildRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("drive-ai-package-" + [guid]::NewGuid().ToString("N"))
$packageRoot = Join-Path $buildRoot "package"
$packagePython = Join-Path $packageRoot ".venv/Scripts/python.exe"
$packageCheckpoint = Join-Path $packageRoot "artifacts/$checkpointName"
$temporaryZip = $null

$readme = @"
DriveLicenseAIRuntime - Unity AI 보고서 실행 환경

1. 짧은 영문 경로에 압축을 푸세요. 예: C:\DriveLicenseAI
   (내부 경로가 길어서, 깊은 폴더에 풀면 Windows 경로 길이 제한 260자에 걸릴 수 있습니다.)
2. Simulator 씬의 ReportGenerationRunner에서 아래 세 칸을 설정하세요. C:\DriveLicenseAI는 압축을 푼 폴더로 바꿉니다.
   Python Executable Path : C:\DriveLicenseAI\.venv\Scripts\python.exe
   AI Project Root Path   : C:\DriveLicenseAI
   Checkpoint Path        : C:\DriveLicenseAI\artifacts\$checkpointName
3. OpenAI API 키는 들어 있지 않습니다. Assets/LocalSettings/ReportPipelineSettings에 넣거나
   PC의 OPENAI_API_KEY 환경변수로 설정하세요.

동작 확인 (압축을 푼 폴더에서 터미널 실행, 세션 폴더 하나의 예측을 출력):
   .venv\Scripts\python.exe src\session_predict.py --checkpoint artifacts\$checkpointName <세션 폴더>

요구사항: Windows x64. PyTorch에 Microsoft Visual C++ 재배포 패키지(x64)가 필요합니다. Unity가 설치된 PC에는 보통 있습니다.
구성: 독립 실행형 CPython 3.12, torch $TorchVersion (CPU), openai $OpenAiVersion, src (report, session_predict,
baseline, model), checkpoint $checkpointName. 빌드 날짜 $(Get-Date -Format "yyyy-MM-dd").
"@

try
{
    New-Item -ItemType Directory (Join-Path $packageRoot ".venv") | Out-Null
    New-Item -ItemType Directory -Force (Split-Path -Parent $outputZipPath) | Out-Null

    Write-Host "[1/5] Copying standalone Python to .venv\Scripts"
    Copy-Item -LiteralPath $standalonePython -Destination (Join-Path $packageRoot ".venv/Scripts") -Recurse

    Write-Host "[2/5] Installing torch $TorchVersion (CPU) and openai $OpenAiVersion"
    & $uv pip install --python $packagePython --system --break-system-packages --index-url $TorchCpuIndex "torch==$TorchVersion"
    if ($LASTEXITCODE -ne 0) { throw "build_runtime_package: torch install failed" }
    & $uv pip install --python $packagePython --system --break-system-packages "openai==$OpenAiVersion"
    if ($LASTEXITCODE -ne 0) { throw "build_runtime_package: openai install failed" }

    # C++ headers (for building extensions) and package test data are not used at runtime. They hold the longest
    # paths, which Windows Explorer and PowerShell 5.1 cannot extract once the full path exceeds 260 characters.
    $sitePackages = Join-Path $packageRoot ".venv/Scripts/Lib/site-packages"
    foreach ($unusedFolder in @("torch/include", "pkg_resources/tests", "setuptools/tests"))
    {
        $unusedPath = Join-Path $sitePackages $unusedFolder
        if (Test-Path $unusedPath)
        {
            Remove-Item -LiteralPath $unusedPath -Recurse -Force
        }
    }

    Write-Host "[3/5] Copying runtime code and checkpoint"
    New-Item -ItemType Directory (Join-Path $packageRoot "src") | Out-Null
    foreach ($source in $RuntimeSources)
    {
        Copy-Item -LiteralPath $source -Destination (Join-Path $packageRoot "src")
    }
    New-Item -ItemType Directory (Join-Path $packageRoot "artifacts") | Out-Null
    Copy-Item -LiteralPath $checkpointPath -Destination $packageCheckpoint
    Set-Content -LiteralPath (Join-Path $packageRoot "README.txt") -Value $readme -Encoding utf8

    Write-Host "[4/5] Checking the packaged runtime"
    & $packagePython -c "import torch, openai; print('torch', torch.__version__, 'openai', openai.__version__)"
    if ($LASTEXITCODE -ne 0) { throw "build_runtime_package: package imports failed" }
    & $packagePython -c "import sys; sys.path.insert(0, sys.argv[2]); from baseline import LSTMBaseline; b = LSTMBaseline.load(sys.argv[1], device='cpu'); print('checkpoint labels', len(b.label_thresholds))" $packageCheckpoint (Join-Path $packageRoot "src")
    if ($LASTEXITCODE -ne 0) { throw "build_runtime_package: checkpoint load failed" }
    if ($SmokeSession -ne "")
    {
        # Predicts on a copy in the build folder, because session_predict writes predictions.json into the session.
        $smokeCopy = Join-Path $buildRoot "smoke-session"
        Copy-Item -LiteralPath $SmokeSession -Destination $smokeCopy -Recurse
        Remove-Item -LiteralPath (Join-Path $smokeCopy "predictions.json") -ErrorAction SilentlyContinue
        & $packagePython (Join-Path $packageRoot "src/session_predict.py") --checkpoint $packageCheckpoint --device cpu $smokeCopy | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "build_runtime_package: smoke prediction failed" }
        Write-Host "smoke prediction OK"
    }

    Write-Host "[5/5] Writing $OutputZip"
    Get-ChildItem -LiteralPath $packageRoot -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
    # The new zip is written next to the output and renamed over it only when complete (same folder, so the
    # replacement is a rename, not a copy), so a failed build keeps the previous zip.
    $temporaryZip = "$outputZipPath.partial-" + [guid]::NewGuid().ToString("N") + ".zip"
    Compress-Archive -Path (Join-Path $packageRoot "*") -DestinationPath $temporaryZip -CompressionLevel Optimal
    Move-Item -LiteralPath $temporaryZip -Destination $outputZipPath -Force
    $zipMegabytes = [math]::Round((Get-Item $outputZipPath).Length / 1MB)
    Write-Host "Done: $OutputZip ($zipMegabytes MB)"
}
finally
{
    # Only this run's own temporary folder and partial zip are removed; a failed removal is reported, not hidden.
    foreach ($temporaryPath in @($buildRoot, $temporaryZip))
    {
        if ($temporaryPath -and (Test-Path -LiteralPath $temporaryPath))
        {
            try
            {
                Remove-Item -LiteralPath $temporaryPath -Recurse -Force
            }
            catch
            {
                Write-Warning "build_runtime_package: could not remove temporary $temporaryPath ($($_.Exception.Message))"
            }
        }
    }
}
