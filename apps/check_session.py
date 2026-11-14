"""안내형 점검 세션: 화면 지시에 따라 동작하면, 고전 검출기를 MediaPipe(심판)와 비교해 기록한다.

단계: 준비 -> 손 빼기(배경 저장) -> 손바닥 대기(피부색 저장) -> 검지 세워 움직이기 -> 주먹 -> 손 펴기 -> 손 빼기
결과: data/session_<시각>/ 에 프레임별 CSV, 원본 프레임(frames/, 640x360), 4분할 스냅샷, 요약(summary.txt)
      원본 프레임은 apps.replay_eval 로 설정을 바꿔가며 다시 평가할 때 쓴다.

실행: python -m apps.check_session [--region X0 Y0 X1 Y1] [--sample-box X0 Y0 X1 Y1]
"""
import argparse
import csv
import json
import math
import time

import cv2
import numpy as np

from apps.common import DATA, DEFAULT_REGION, SAMPLE_BOX, draw_detection, norm_rect_px, open_camera, proc_to_frame
from apps.debug_view import label, to_panel
from baseline.mediapipe_detector import MediaPipeDetector
from pointer.detector import ClassicDetector

WINDOW = "check session"
# (이름, 화면 지시, 시간(s), 기대: 포인터가 켜져야 하는가)
PHASES = [
    ("ready", "PRESS SPACE TO START (click this window first)", 3, None),
    ("background", "HANDS OUT of the camera, stay still", 4, None),
    ("skin", "PUT YOUR PALM inside the CYAN BOX", 5, None),
    ("point", "ONLY INDEX FINGER UP (like '1'), others folded, move slowly", 15, True),
    ("fist", "make a FIST (keep it in the gray box)", 6, False),
    ("open", "OPEN HAND, all five fingers (in the gray box)", 6, False),
    ("empty", "HANDS OUT of the camera", 5, False),
]
# 화면 글씨는 OpenCV 가 한글을 못 그려서 영어. 터미널에는 한글로 같이 띄운다.
KOREAN = {
    "ready": "점검 창을 클릭하고 스페이스바를 누르면 시작",
    "background": "손을 화면 밖으로 빼고 가만히",
    "skin": "손바닥으로 하늘색 상자를 꽉 채우기",
    "point": "검지 하나만 세우기(숫자 1), 나머지는 접고 천천히 움직이기",
    "fist": "회색 영역 안에서 주먹",
    "open": "회색 영역 안에서 다섯 손가락 펴기",
    "empty": "손을 화면 밖으로",
}
JUMP = 0.12   # 한 프레임에 프레임 폭의 12% 이상 이동하면 '튐'
GRACE = 1.5   # 단계가 바뀐 직후 이 시간(s)은 채점에서 뺀다(사람이 자세를 바꾸는 중)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", type=float, nargs=4, default=DEFAULT_REGION)
    ap.add_argument("--sample-box", type=float, nargs=4, default=SAMPLE_BOX)
    args = ap.parse_args()
    region, sample_box = tuple(args.region), tuple(args.sample_box)

    out_dir = DATA / time.strftime("session_%Y%m%d_%H%M%S")
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(dict(region=region, sample_box=sample_box,
                                                       phases=[p[:3] for p in PHASES], grace=GRACE)))
    det = ClassicDetector(region=region)
    judge = MediaPipeDetector()
    cap = open_camera()
    rows = []
    phase_i, phase_t0 = 0, time.perf_counter()
    last_snap = 0.0
    bg_done = False
    started = False
    print(f">>> {KOREAN[PHASES[0][0]]} ({PHASES[0][2]}초)", flush=True)

    try:
        while phase_i < len(PHASES):
            ok, frame = cap.read()
            if not ok:
                print("종료: 카메라 프레임을 읽지 못했습니다. debug_view 등 카메라를 쓰는 다른 프로그램을 끄고 다시 실행하세요.")
                break
            frame = np.ascontiguousarray(frame[:, ::-1])
            now = time.perf_counter()
            name, text, dur, expect = PHASES[phase_i]
            if not started:
                phase_t0 = now  # 스페이스바를 누를 때까지 첫 단계 시간을 멈춘다
            left = dur - (now - phase_t0)

            if name == "background" and left < 2.0 and not bg_done:
                bg_done = det.add_background(frame, frames_needed=20)
            out = det.detect(frame)
            ref = judge.detect(frame)

            h, w = frame.shape[:2]
            cam = frame.copy()
            p0, p1 = norm_rect_px(region, w, h)
            cv2.rectangle(cam, p0, p1, (200, 200, 200), 2)
            s0, s1 = norm_rect_px(sample_box, w, h)
            cv2.rectangle(cam, s0, s1, (255, 255, 0), 3)
            draw_detection(cam, out, proc_to_frame(det, frame.shape))
            if ref.tip is not None:
                cv2.circle(cam, (int(ref.tip[0] * w), int(ref.tip[1] * h)), 9, (255, 0, 0), 2, cv2.LINE_AA)
            p_cam = to_panel(cam)
            label(p_cam, f"{text}  ({max(left, 0):.0f}s)", y=26, color=(0, 255, 255))
            label(p_cam, f"ours: fingers {out.fingers} {'ACTIVE' if out.active else '-'}   "
                         f"mediapipe: {'ACTIVE' if ref.active else '-'}", y=52)
            p_prob, p_raw, p_hand = to_panel(out.prob), to_panel(out.raw_mask), to_panel(out.hand_mask)
            grid = np.vstack([np.hstack([p_cam, p_prob]), np.hstack([p_raw, p_hand])])
            cv2.imshow(WINDOW, grid)
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)  # 다른 창에 가려지지 않게
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and not started:
                started = True
                print("시작", flush=True)
            if key in (ord("q"), 27):
                print("종료: q/ESC 를 눌렀습니다.")
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                print("종료: 창이 닫혔습니다.")
                break

            if started and name != "ready":
                fname = f"{len(rows):05d}.jpg"
                cv2.imwrite(str(out_dir / "frames" / fname), cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append(dict(frame=fname, t=round(now, 3), tp=round(now - phase_t0, 3), phase=name,
                                 expect="" if expect is None else int(expect),
                                 active=int(out.active), fingers=out.fingers,
                                 tip_x=out.tip[0] if out.tip else "", tip_y=out.tip[1] if out.tip else "",
                                 ref_active=int(ref.active), ref_fingers=ref.fingers,
                                 ref_x=ref.tip[0] if ref.tip else "", ref_y=ref.tip[1] if ref.tip else "",
                                 ms=round(sum(out.timings.values()) * 1000, 2)))
                if expect is not None and now - last_snap > 2.5:
                    last_snap = now
                    cv2.imwrite(str(out_dir / f"{len(rows):04d}_{name}.jpg"),
                                cv2.resize(grid, None, fx=0.6, fy=0.6), [cv2.IMWRITE_JPEG_QUALITY, 80])

            if left <= 0:
                if name == "skin":
                    # 세션 폴더에만 저장(잘못 뜬 샘플이 공용 모델을 덮어쓰지 않게)
                    det.sample_skin(frame, sample_box)
                    det.skin.save(out_dir / "skin_hist.npy")
                    cv2.imwrite(str(out_dir / "skin_sample.jpg"), cam)
                phase_i, phase_t0 = phase_i + 1, now
                if phase_i < len(PHASES):
                    nxt = PHASES[phase_i]
                    print(f">>> {KOREAN[nxt[0]]} ({nxt[2]}초)", flush=True)
    finally:
        judge.close()
        cap.release()
        cv2.destroyAllWindows()

    if rows:
        with open(out_dir / "frames.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    summary = summarize(rows, bg_done)
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"saved: {out_dir}")


def summarize(rows, bg_done):
    lines = [f"background captured: {bg_done}"]
    for name, _, _, expect in PHASES:
        if expect is None:
            continue
        r = [x for x in rows if x["phase"] == name and x["tp"] >= GRACE]
        if not r:
            continue
        n = len(r)
        act = sum(x["active"] for x in r) / n
        ref_act = sum(x["ref_active"] for x in r) / n
        fingers = np.bincount([x["fingers"] for x in r], minlength=6)[:6].tolist()
        line = (f"[{name}] frames {n} | ours active {act:.0%} | mediapipe active {ref_act:.0%} | "
                f"ours finger-count histogram 0..5 {fingers}")
        if expect:
            both = [x for x in r if x["active"] and x["ref_x"] != ""]
            if both:
                err = [math.hypot((x["tip_x"] - x["ref_x"]) * 1280, (x["tip_y"] - x["ref_y"]) * 720) for x in both]
                line += f" | tip vs mediapipe: median {np.median(err):.0f}px, p90 {np.percentile(err, 90):.0f}px"
            pts = [(x["tip_x"], x["tip_y"]) for x in r if x["active"]]
            jumps = sum(math.hypot(a[0] - b[0], a[1] - b[1]) > JUMP for a, b in zip(pts, pts[1:]))
            line += f" | jumps {jumps}"
        lines.append(line)
    ms = [x["ms"] for x in rows]
    if ms:
        lines.append(f"detect time: mean {np.mean(ms):.1f} ms")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
