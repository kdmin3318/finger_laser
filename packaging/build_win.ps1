# Windows 트레이 앱 빌드: dist\FingerLaser\FingerLaser.exe (+ dist\FingerLaser-win.zip)
#   powershell -ExecutionPolicy Bypass -File packaging\build_win.ps1            # 빌드
#   powershell -ExecutionPolicy Bypass -File packaging\build_win.ps1 -Run       # 빌드 후 실행
#   powershell -ExecutionPolicy Bypass -File packaging\build_win.ps1 -Console   # 오류가 보이는 콘솔 창 포함 빌드
# 공식 Python 3.11 (python.org) 이 필요하다. conda 파이썬은 PySide6 DLL 에러가 난다.
param([switch]$Run, [switch]$Console)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$venvPy = ".venv-build\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3.11 -m venv .venv-build }
    else { python -m venv .venv-build }
    if ($LASTEXITCODE -ne 0) { throw "가상환경을 만들지 못했습니다. python.org 에서 Python 3.11 을 설치하세요." }
}
& $venvPy -m pip install -q --upgrade pip
& $venvPy -m pip install -q -r packaging\requirements-build.txt
if ($LASTEXITCODE -ne 0) { throw "패키지 설치 실패" }

foreach ($p in "build\FingerLaser-win", "dist\FingerLaser", "dist\FingerLaser-win.zip") {
    if (Test-Path $p) { Remove-Item -Recurse -Force $p }
}
$env:FL_CONSOLE = if ($Console) { "1" } else { "0" }
& $venvPy -m PyInstaller --noconfirm --clean --distpath dist --workpath build\FingerLaser-win packaging\FingerLaser-win.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller 빌드 실패" }

Compress-Archive -Path dist\FingerLaser -DestinationPath dist\FingerLaser-win.zip
$size = "{0:N0} MB" -f ((Get-ChildItem -Recurse dist\FingerLaser | Measure-Object Length -Sum).Sum / 1MB)
Write-Host "완료: dist\FingerLaser\FingerLaser.exe ($size), 배포용 dist\FingerLaser-win.zip"

if ($Run) { Start-Process dist\FingerLaser\FingerLaser.exe }
