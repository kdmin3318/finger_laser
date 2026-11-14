"""MediaPipe 베이스라인 데모: 웹캠 창에서 검지 끝에 빨간 점 표시 (비교용, 핵심 구현 아님).

MediaPipe 1.x 에서는 mp.solutions 가 제거되어 Tasks API(HandLandmarker)를 쓴다.

키(영상 창을 클릭해 선택한 상태에서): q/ESC 또는 창 X 버튼 종료, l 랜드마크 골격 표시 토글, m 좌우 반전 토글
실행: python -m apps.mediapipe_demo
"""
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

from apps.common import open_camera
from baseline.mediapipe_detector import INDEX_FINGER_TIP, create_landmarker

WINDOW = "mediapipe baseline - index fingertip (q: quit)"


def draw_skeleton(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for c in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(frame, pts[c.start], pts[c.end], (200, 200, 200), 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 2, (0, 255, 0), -1, cv2.LINE_AA)


def main():
    cap = open_camera()
    print("손 모델 로딩 중...", flush=True)
    landmarker = create_landmarker()
    print("준비 완료. 창에서 q 를 누르면 종료합니다.", flush=True)
    show_skeleton, mirror = False, True
    t0 = time.perf_counter()
    last_ts = -1
    fps, prev = 0.0, time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("프레임을 읽지 못했습니다.")
                break
            if mirror:
                frame = cv2.flip(frame, 1)  # 거울처럼 보이게: 손을 오른쪽으로 옮기면 점도 오른쪽

            # VIDEO 모드는 타임스탬프가 단조 증가해야 한다.
            ts = int((time.perf_counter() - t0) * 1000)
            ts = max(ts, last_ts + 1)
            last_ts = ts

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, ts)

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                if show_skeleton:
                    draw_skeleton(frame, landmarks)
                h, w = frame.shape[:2]
                tip = landmarks[INDEX_FINGER_TIP]
                x, y = int(tip.x * w), int(tip.y * h)
                cv2.circle(frame, (x, y), 12, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(frame, f"tip=({x},{y})", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now
            cv2.putText(frame, f"FPS {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            # X 버튼으로 창을 닫으면 imshow 가 창을 다시 만들기 전에 종료
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("l"):
                show_skeleton = not show_skeleton
            if key == ord("m"):
                mirror = not mirror
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
