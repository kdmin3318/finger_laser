#!/usr/bin/env bash
# macOS 메뉴바 앱 빌드: dist/FingerLaser.app
#   bash packaging/build_mac.sh          # 빌드만
#   bash packaging/build_mac.sh --open   # 빌드 후 실행
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3.11}"
command -v "$PY" >/dev/null || PY=python3
if [ ! -x .venv-build/bin/python ]; then
  "$PY" -m venv .venv-build
fi
.venv-build/bin/python -m pip install -q --upgrade pip
.venv-build/bin/python -m pip install -q -r packaging/requirements-build.txt

rm -rf build/FingerLaser dist/FingerLaser dist/FingerLaser.app
.venv-build/bin/pyinstaller --noconfirm --clean --distpath dist --workpath build packaging/FingerLaser.spec

# 서명 없이 빌드한 앱이라 ad-hoc 서명만 다시 한다(카메라 권한 창이 뜨려면 번들 서명이 일관돼야 한다)
codesign --force --deep --sign - dist/FingerLaser.app
du -sh dist/FingerLaser.app
echo "완료: dist/FingerLaser.app"

if [ "${1:-}" = "--open" ]; then
  open dist/FingerLaser.app
fi
