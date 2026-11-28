"""PyInstaller 진입점: 패키징한 앱은 메뉴바(macOS)·트레이(Windows) 앱으로 시작한다.

Windows 개발 실행의 '로그인 시 자동 실행'도 이 파일을 pythonw 로 부른다(그때는 저장소 루트를 import 경로에 넣는다).
"""
import sys
from pathlib import Path

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apps.menubar import main  # noqa: E402

if __name__ == "__main__":
    main()
