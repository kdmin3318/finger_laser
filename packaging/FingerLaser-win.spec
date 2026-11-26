# PyInstaller 설정: Windows 트레이 앱(dist\FingerLaser\FingerLaser.exe). 빌드는 packaging\build_win.ps1 로 한다.
# 한 파일(onefile) 대신 폴더로 만든다: 실행이 빠르고 백신 오탐이 적다. 배포할 때는 폴더를 통째로 zip 한다.
import os
from pathlib import Path

ROOT = Path(SPECPATH).parent

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    hiddenimports=["apps.keys", "apps.winsys"],   # 슬라이드 넘기기를 켤 때만 불러온다
    excludes=["mediapipe", "pytest", "tkinter", "matplotlib", "baseline", "tests"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="FingerLaser",
    console=os.environ.get("FL_CONSOLE") == "1",   # 기본은 콘솔 창 없이 트레이에만. -Console 이면 오류가 보인다
    upx=False,          # UPX 압축은 Qt DLL 을 깨뜨리거나 백신 오탐을 부른다
)
coll = COLLECT(exe, a.binaries, a.datas, name="FingerLaser", upx=False)
