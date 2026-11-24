"""카메라 없이 DPI 상태를 조회한다. --probe-cursor는 커서를 잠깐 이동한 뒤 복원하며 클릭하지 않는다."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from hybrid.coordinates import map_mouse_point
from hybrid.dpi import configure_qt_dpi, dpi_snapshot, logical_to_native


def probe_cursor(screen, report):
    from PySide6.QtGui import QGuiApplication
    from hybrid.windows_mouse import WindowsMouseBackend
    if sys.platform != "win32":
        return dict(status="not_windows", clicks_sent=0)
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    get_position = user32.GetPhysicalCursorPos
    get_position.argtypes, get_position.restype = (ctypes.POINTER(wintypes.POINT),), wintypes.BOOL
    restore = user32.SetPhysicalCursorPos
    restore.argtypes, restore.restype = (ctypes.c_int, ctypes.c_int), wintypes.BOOL
    original = wintypes.POINT()
    if not get_position(ctypes.byref(original)):
        return dict(status="physical_cursor_query_failed", clicks_sent=0, error=ctypes.get_last_error())
    info = next(s for s in report["screens"] if s["name"] == screen.name())
    if info["native_geometry"] is None or report["windows"]["native_geometry_units"] != "physical":
        return dict(status="physical_monitor_geometry_unavailable", clicks_sent=0)
    backend = WindowsMouseBackend(screen=screen)
    samples = []
    restored = False
    try:
        for camera in ((0, 0), (0.25, 0.25), (0.5, 0.5), (0.75, 0.75), (1, 1)):
            result = map_mouse_point(camera, (0, 0, 1, 1), info["logical_geometry"])
            logical = tuple(round(v) for v in result.screen)
            expected = logical_to_native(logical, info["logical_geometry"], info["native_geometry"], info["dpr"])
            backend.move_to(*logical)
            QGuiApplication.processEvents()
            time.sleep(0.02)
            observed = backend.cursor_state()
            samples.append(dict(requested_logical=logical, expected_physical=expected, observed=observed,
                                physical_error=(tuple(a - b for a, b in zip(observed["windows_physical"], expected))
                                                if observed["windows_physical"] is not None else None)))
    finally:
        # 이미 물리 좌표로 읽은 원래 위치를 그대로 복원한다. 이 값은 논리 좌표 변환에 사용하지 않는다.
        restored = bool(restore(original.x, original.y))
    valid = all(s["physical_error"] is not None and max(map(abs, s["physical_error"])) <= 1 for s in samples)
    status = "passed" if valid and restored else "restore_failed" if not restored else "position_mismatch"
    return dict(status=status, samples=samples, restored=restored, clicks_sent=0)


def simulate_scales(scales, screen, probe=False):
    # 시스템 설정을 바꾸지 않고 각 자식 프로세스의 Qt 배율만 바꾼다. 기본 DPR은 동적으로 조회한다.
    env = dict(os.environ)
    for key in ("QT_SCALE_FACTOR", "QT_SCREEN_SCALE_FACTORS", "QT_SCALE_FACTOR_ROUNDING_POLICY",
                "QT_ENABLE_HIGHDPI_SCALING", "QT_FONT_DPI", "QT_USE_PHYSICAL_DPI"):
        env.pop(key, None)
    command = [sys.executable, "-m", "apps.dpi_diagnostics", "--screen", str(screen)]
    baseline = json.loads(subprocess.run(command, env=env, check=True, capture_output=True, text=True).stdout)
    base_dpr = baseline["dpi"]["screens"][screen]["dpr"]
    runs = []
    for target in scales:
        child_env = dict(env, QT_SCALE_FACTOR=str(target / base_dpr))
        child_command = command + (["--probe-cursor"] if probe else [])
        report = json.loads(subprocess.run(child_command, env=child_env, check=True, capture_output=True, text=True).stdout)
        runs.append(dict(requested_dpr=target, qt_scale_factor=target / base_dpr, report=report))
    return dict(kind="per_process_qt_scale_simulation", system_settings_changed=False, baseline=baseline, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=int, default=0)
    parser.add_argument("--probe-cursor", action="store_true", help="커서 이동/물리 좌표 읽기/원래 위치 복원 (클릭 없음)")
    parser.add_argument("--effective-scales", nargs="+", type=float, help="별도 Qt 프로세스에서 유효 DPR 검증 (예: 1 1.25 1.5 2)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.effective_scales is not None:
        import math
        if not all(math.isfinite(v) and v > 0 for v in args.effective_scales):
            parser.error("유효 배율은 양수여야 합니다.")
        result = simulate_scales(args.effective_scales, args.screen, args.probe_cursor)
    else:
        from PySide6.QtWidgets import QApplication
        configure_qt_dpi()
        app = QApplication([])
        screens = app.screens()
        if not 0 <= args.screen < len(screens):
            parser.error("존재하지 않는 화면 번호입니다.")
        report = dpi_snapshot(app)
        result = dict(dpi=report, selected_screen=args.screen)
        if args.probe_cursor:
            result["probe"] = probe_cursor(screens[args.screen], report)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
