"""고전 방식 손끝 검출의 단계별 중간 결과를 보며 튜닝하는 창.

화면 4분할: [카메라 + 윤곽/껍질/손끝] [피부 확률] / [원본 마스크] [정리된 손 마스크]

사용 순서
 1) 손을 화면 밖으로 빼고 b  -> 배경 저장(약 1초)
 2) 손바닥을 하늘색 상자에 대고 s -> 피부색 저장(data/skin_hist.npy, 다른 앱에서도 재사용)
 3) 검지만 세워서 움직여 보기. 손끝 점이 진한 빨강이면 '검지 하나' 로 인식된 것

키: b 배경 저장, c 배경 지우기, s 피부색 샘플, [ ] 피부 임계값, m MediaPipe 비교(파란 점),
    r 녹화 시작/정지(data/), w 현재 화면 저장, q/ESC 종료
실행: python -m apps.debug_view [--scale 4] [--region X0 Y0 X1 Y1]
"""
import argparse
import time

import cv2
import numpy as np

from apps.common import (DATA, DEFAULT_REGION, SAMPLE_BOX, SKIN_PATH, draw_detection, norm_rect_px,
                         open_camera, proc_to_frame)
from pointer.detector import ClassicDetector
from pointer.segment import SkinModel

PANEL_W, PANEL_H = 640, 360
WINDOW = "debug view (q: quit)"


def to_panel(img):
    if img is None:
        return np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    elif img.dtype != np.uint8:
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.resize(img, (PANEL_W, PANEL_H), interpolation=cv2.INTER_NEAREST)


def label(img, text, y=22, color=(255, 255, 255)):
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=4, help="처리 해상도 축소 배율(1280x720 / 4 = 320x180)")
    ap.add_argument("--region", type=float, nargs=4, default=DEFAULT_REGION, metavar=("X0", "Y0", "X1", "Y1"))
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    det = ClassicDetector(region=tuple(args.region), scale=args.scale)
    if SKIN_PATH.exists():
        det.skin = SkinModel.load(SKIN_PATH)
        print(f"피부색 모델 불러옴: {SKIN_PATH}")
    cap = open_camera()
    mp_det = None
    bg_capturing, writer = False, None
    fps, prev = 0.0, time.perf_counter()
    msg, msg_until = "b: 배경 저장 -> s: 피부색 샘플", time.perf_counter() + 5

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("프레임을 읽지 못했습니다.")
                break
            frame = np.ascontiguousarray(frame[:, ::-1])  # 거울 모드(좌우 반전)
            if writer is not None:
                writer.write(frame)
            if bg_capturing and det.add_background(frame):
                bg_capturing = False
                msg, msg_until = "background saved", time.perf_counter() + 2

            out = det.detect(frame)
            h, w = frame.shape[:2]
            cam = frame.copy()
            p0, p1 = norm_rect_px(det.region, w, h)
            cv2.rectangle(cam, p0, p1, (200, 200, 200), 1)
            s0, s1 = norm_rect_px(SAMPLE_BOX, w, h)
            cv2.rectangle(cam, s0, s1, (255, 255, 0), 2)
            draw_detection(cam, out, proc_to_frame(det, frame.shape))
            if mp_det is not None:
                m = mp_det.detect(frame)
                if m.tip is not None:
                    cv2.circle(cam, (int(m.tip[0] * w), int(m.tip[1] * h)), 7, (255, 0, 0), 2, cv2.LINE_AA)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            p_cam = to_panel(cam)
            label(p_cam, f"FPS {fps:.0f}  fingers {out.fingers}  "
                         f"{'ACTIVE' if out.active else 'inactive'}",
                  color=(0, 255, 0) if out.active else (255, 255, 255))
            ms = " ".join(f"{k} {v * 1000:.1f}" for k, v in out.timings.items())
            label(p_cam, f"ms: {ms}", y=46)
            state = "BG on" if det.bg.ready else ("BG capturing" if bg_capturing else "BG off (b)")
            label(p_cam, f"{state}  skin thr {det.skin_thresh:.2f}  {'REC' if writer else ''}", y=70)
            if now < msg_until:
                label(p_cam, msg, y=PANEL_H - 12, color=(0, 255, 255))
            p_prob = to_panel(out.prob)
            label(p_prob, "skin probability")
            p_raw = to_panel(out.raw_mask)
            label(p_raw, "skin & foreground")
            p_hand = to_panel(out.hand_mask)
            label(p_hand, "open/close + largest blob")
            grid = np.vstack([np.hstack([p_cam, p_prob]), np.hstack([p_raw, p_hand])])
            cv2.imshow(WINDOW, grid)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("b"):
                det.bg.reset()
                bg_capturing = True
                msg, msg_until = "capturing background... keep hands out", now + 2
            elif key == ord("c"):
                det.bg.reset()
            elif key == ord("s"):
                det.sample_skin(frame, SAMPLE_BOX)
                det.skin.save(SKIN_PATH)
                msg, msg_until = f"skin model saved -> {SKIN_PATH.name}", now + 2
            elif key == ord("["):
                det.skin_thresh = max(0.02, det.skin_thresh - 0.02)
            elif key == ord("]"):
                det.skin_thresh = min(0.98, det.skin_thresh + 0.02)
            elif key == ord("m"):
                if mp_det is None:
                    from baseline.mediapipe_detector import MediaPipeDetector
                    mp_det = MediaPipeDetector()
                else:
                    mp_det.close()
                    mp_det = None
            elif key == ord("r"):
                if writer is None:
                    path = DATA / time.strftime("rec_%Y%m%d_%H%M%S.mp4")
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                    msg, msg_until = f"recording -> {path.name}", now + 2
                else:
                    writer.release()
                    writer = None
            elif key == ord("w"):
                path = DATA / time.strftime("snap_%Y%m%d_%H%M%S.png")
                cv2.imwrite(str(path), grid)
                msg, msg_until = f"saved {path.name}", now + 2
    finally:
        if writer is not None:
            writer.release()
        if mp_det is not None:
            mp_det.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
