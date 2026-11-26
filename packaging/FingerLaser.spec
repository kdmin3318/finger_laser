# PyInstaller 설정: macOS 메뉴바 앱(FingerLaser.app). 빌드는 packaging/build_mac.sh 로 한다.
# Windows 트레이 앱은 packaging/FingerLaser-win.spec + build_win.ps1.
from pathlib import Path

ROOT = Path(SPECPATH).parent
VERSION = "0.1.0"

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    hiddenimports=["apps.keys"],          # 슬라이드 넘기기를 켤 때만 불러온다
    excludes=["mediapipe", "pytest", "tkinter", "matplotlib", "baseline", "tests"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="FingerLaser",
    console=False,
    argv_emulation=False,
    target_arch=None,                      # 빌드한 Mac 의 아키텍처(Apple Silicon 이면 arm64)
    codesign_identity=None,                # 서명·공증은 아직 안 한다(ad-hoc 서명만)
)
coll = COLLECT(exe, a.binaries, a.datas, name="FingerLaser")
app = BUNDLE(
    coll,
    name="FingerLaser.app",
    bundle_identifier="com.sjlog.fingerlaser",
    version=VERSION,
    info_plist={
        "CFBundleDisplayName": "Finger Laser",
        "CFBundleShortVersionString": VERSION,
        "LSUIElement": True,               # Dock 아이콘 없이 메뉴바에만
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
        "NSCameraUsageDescription": "웹캠으로 검지 끝을 찾아 화면에 레이저 포인터를 띄웁니다. 영상은 저장하거나 보내지 않습니다.",
        "NSAppleEventsUsageDescription": "슬라이드를 넘기는 화살표 키를 보냅니다.",
    },
)
