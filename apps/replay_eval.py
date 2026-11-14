"""녹화된 점검 세션(apps.check_session)을 설정별로 다시 돌려 MediaPipe 판정과 비교한다.

정답 = MediaPipe 의 '검지 하나' 판정과 검지 끝 좌표(사전학습 모델이지만 여기선 채점용 기준으로만 쓴다).
지표
  recall      MediaPipe 가 검지 하나라고 한 프레임 중 우리도 켠 비율 (높을수록 좋음)
  false_on    MediaPipe 가 아니라고 한 프레임 중 우리가 켠 비율 (낮을수록 좋음)
  tip_med/p90 둘 다 켰을 때 손끝 거리(1280x720 기준 px)
  jumps       켜진 상태에서 한 프레임에 화면 폭 12% 이상 튄 횟수

실행: python -m apps.replay_eval data/session_YYYYMMDD_HHMMSS
"""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from pointer.detector import ClassicDetector
from pointer.segment import SkinModel
from pointer import color

FRAME_SCALE = 2   # 녹화 프레임 640x360 -> 처리 해상도 320x180 (실시간 앱과 같은 해상도)


def load_session(path):
    meta = json.loads((path / "meta.json").read_text())
    with open(path / "frames.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["tp"] = float(r["tp"])
        r["ref_active"] = int(r["ref_active"])
    return meta, rows


def read(path, row):
    return cv2.imread(str(path / "frames" / row["frame"]))


def build_skin(frame, box, region, mode, blur):
    """mode: fallback | plain | ratio | union(plain 과 기본 범위의 합집합)"""
    if mode == "fallback":
        return SkinModel.fallback()
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    patch = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    _, cr_s, cb_s = color.bgr_to_ycrcb(patch)
    if mode == "ratio":
        rx0, ry0, rx1, ry1 = region
        crop = frame[int(ry0 * h):int(ry1 * h), int(rx0 * w):int(rx1 * w)]
        _, cr_a, cb_a = color.bgr_to_ycrcb(crop)
        return SkinModel.from_samples(cr_s, cb_s, cr_a, cb_a, blur=blur)
    model = SkinModel.from_samples(cr_s, cb_s, blur=blur)
    if mode == "union":
        model = SkinModel(np.maximum(model.hist, SkinModel.fallback().hist))
    return model


def evaluate(path, meta, rows, cfg, frames_cache):
    region, box = tuple(meta["region"]), tuple(meta["sample_box"])
    det = ClassicDetector(region=region, scale=FRAME_SCALE, skin_thresh=cfg["thresh"],
                          open_r=cfg.get("open_r", 1), close_r=cfg.get("close_r", 2),
                          circle_factor=cfg.get("circle", 2.0), finger_min_width=cfg.get("min_w", 0.4))
    bg_dur = dict((p[0], p[2]) for p in meta["phases"])["background"]
    bg_rows = [r for r in rows if r["phase"] == "background" and r["tp"] >= bg_dur - 2.0]
    if cfg["bg"]:
        for r in bg_rows:
            det.add_background(frames_cache(r), frames_needed=len(bg_rows))
    skin_rows = [r for r in rows if r["phase"] == "skin"]
    det.skin = build_skin(frames_cache(skin_rows[-1]), box, region, cfg["skin"], cfg.get("blur", 1))

    tp = fn = fp = tn = 0
    errs, jumps, prev = [], 0, None
    grace = meta.get("grace", 1.5)
    for r in rows:
        if r["phase"] in ("background", "skin"):
            continue
        out = det.detect(frames_cache(r))
        if r["tp"] < grace:
            prev = None
            continue
        truth = r["ref_active"] == 1
        if out.active and truth:
            tp += 1
            errs.append(math.hypot((out.tip[0] - float(r["ref_x"])) * 1280,
                                   (out.tip[1] - float(r["ref_y"])) * 720))
        elif out.active:
            fp += 1
        elif truth:
            fn += 1
        else:
            tn += 1
        if out.active:
            if prev is not None and math.hypot(out.tip[0] - prev[0], out.tip[1] - prev[1]) > 0.12:
                jumps += 1
            prev = out.tip
        else:
            prev = None
    return dict(recall=tp / max(tp + fn, 1), false_on=fp / max(fp + tn, 1),
                tip_med=float(np.median(errs)) if errs else float("nan"),
                tip_p90=float(np.percentile(errs, 90)) if errs else float("nan"),
                jumps=jumps, n_true=tp + fn, n_false=fp + tn)


VARIANTS = {
    "fallback (no sample)":       dict(skin="fallback", thresh=0.12, bg=True),
    "ratio sample (old)":         dict(skin="ratio", thresh=0.12, bg=True, blur=1),
    "plain sample":               dict(skin="plain", thresh=0.12, bg=True, blur=1),
    "plain sample, blur 2":       dict(skin="plain", thresh=0.12, bg=True, blur=2),
    "union(plain+fallback)":      dict(skin="union", thresh=0.12, bg=True, blur=1),
    "union, blur 2":              dict(skin="union", thresh=0.12, bg=True, blur=2),
    "union, thresh 0.06":         dict(skin="union", thresh=0.06, bg=True, blur=1),
    "union, thresh 0.25":         dict(skin="union", thresh=0.25, bg=True, blur=1),
    "union, close 3":             dict(skin="union", thresh=0.12, bg=True, blur=1, close_r=3),
    "union, open 0 close 3":      dict(skin="union", thresh=0.12, bg=True, blur=1, open_r=0, close_r=3),
    "union, circle 1.7 min_w 0":  dict(skin="union", thresh=0.12, bg=True, blur=1, circle=1.7, min_w=0.0),
    "union, circle 1.7 min_w .4": dict(skin="union", thresh=0.12, bg=True, blur=1, circle=1.7, min_w=0.4),
    "union, circle 2.0 min_w 0":  dict(skin="union", thresh=0.12, bg=True, blur=1, circle=2.0, min_w=0.0),
    "union, circle 2.3 min_w .4": dict(skin="union", thresh=0.12, bg=True, blur=1, circle=2.3, min_w=0.4),
    "union, no background":       dict(skin="union", thresh=0.12, bg=False, blur=1),
    "fallback, no background":    dict(skin="fallback", thresh=0.12, bg=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--only", nargs="*", help="이 이름이 들어간 변형만")
    args = ap.parse_args()
    meta, rows = load_session(args.session)
    cache = {}

    def frames_cache(r):
        if r["frame"] not in cache:
            cache[r["frame"]] = read(args.session, r)
        return cache[r["frame"]]

    print(f"session {args.session.name}: {len(rows)} frames")
    print(f"{'variant':28s} {'recall':>7s} {'false_on':>9s} {'tip_med':>8s} {'tip_p90':>8s} {'jumps':>6s}")
    for name, cfg in VARIANTS.items():
        if args.only and not any(k in name for k in args.only):
            continue
        m = evaluate(args.session, meta, rows, cfg, frames_cache)
        print(f"{name:28s} {m['recall']:7.0%} {m['false_on']:9.0%} {m['tip_med']:8.0f} {m['tip_p90']:8.0f} {m['jumps']:6d}"
              f"   (truth on {m['n_true']}, off {m['n_false']})")


if __name__ == "__main__":
    main()
