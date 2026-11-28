"""진단 녹화: 검출기에 들어간 입력을 그대로 저장해, 다른 컴퓨터에서 똑같이 다시 돌려 본다.

제스처(꼬집기, 스와이프)가 안 될 때 실제 손 영상으로 원인을 찾고 임계값을 맞추기 위한 도구다.
- 저장: 탐색 영역을 축소한 처리 해상도 영상(검출기 입력과 동일, 무손실), 프레임 시각, 시작 시점의 배경·피부색 모델,
  화면에 그려진 레이저 점과 제스처 상태. 탐색 영역 밖(얼굴 쪽)은 저장하지 않는다
- 다시 돌리기: python -m apps.diag data/diagnostics/diag_<시각>.npz
"""
import json
import sys
import time
from math import dist

import numpy as np

from pointer import color
from pointer.calib import apply_homography
from pointer.detector import ClassicDetector
from pointer.draw import DrawGesture
from pointer.pinch import PinchFrame
from pointer.segment import SkinModel
from pointer.swipe import SwipeFrame, SwipeGesture

UI_COLUMNS = ("time", "seq", "dot_x", "dot_y", "alpha", "enabled", "pen", "phase")
PHASES = ("aim", "opening", "armed", "closing")


class Recorder:
    """Tracker 스레드가 add(), UI 스레드가 add_ui() 를 부른다. 끝나면 save()."""

    def __init__(self, meta=None):
        self.meta = dict(meta or {})
        self.frames, self.times, self.seqs, self.labels = [], [], [], []
        self.ui = []
        self.label = 0            # 지금 화면에 띄운 안내 번호(UI 스레드가 바꾼다)
        self.bg_mean = self.skin = self.prev_center = None
        self.geometry = None

    def add(self, seq, captured, frame, det):
        """detect() 직전에 부른다. frame 은 좌우 반전된 전체 BGR 프레임."""
        crop, (px0, py0, fw, fh) = det._crop(frame)
        if not self.frames:       # 첫 프레임이 쓰는 모델 상태를 그대로 남긴다
            self.bg_mean = None if det.bg.mean is None else det.bg.mean.copy()
            self.skin = det.skin.hist.copy()
            self.prev_center = None if det.prev_center is None else [float(v) for v in det.prev_center]
            self.geometry = dict(px0=px0, py0=py0, fw=fw, fh=fh, scale=det.scale, region=list(det.region),
                                 skin_thresh=det.skin_thresh, open_r=det.open_r, close_r=det.close_r,
                                 min_area=det.min_area, circle_factor=det.circle_factor,
                                 finger_min_width=det.finger_min_width, pinch=det.pinch)
        self.frames.append(color.downscale(crop, det.scale))
        self.times.append(captured)
        self.seqs.append(seq)
        self.labels.append(self.label)

    def add_ui(self, now, seq, dot, alpha, enabled, pen, phase):
        x, y = dot if dot is not None else (np.nan, np.nan)
        self.ui.append((now, -1 if seq is None else seq, x, y, alpha, float(enabled), float(pen),
                        float(PHASES.index(phase)) if phase in PHASES else -1.0))

    def save(self, path):
        if not self.frames:
            raise ValueError("녹화된 프레임이 없습니다")
        frames = np.stack(self.frames)
        # 정지한 배경은 프레임 간 차이가 거의 0 이라, 차이를 저장하면 압축이 잘 된다(uint8 넘침은 복원 때 상쇄)
        delta = np.concatenate([frames[:1], np.diff(frames, axis=0)])
        meta = dict(self.meta, geometry=self.geometry, prev_center=self.prev_center,
                    created=time.strftime("%Y-%m-%d %H:%M:%S"), version=1)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, delta=delta, times=np.array(self.times), seqs=np.array(self.seqs),
            labels=np.array(self.labels, np.int16),
            bg_mean=np.zeros(0, np.float32) if self.bg_mean is None else self.bg_mean, skin=self.skin,
            ui=np.array(self.ui, float).reshape(-1, len(UI_COLUMNS)),
            meta=np.array(json.dumps(meta, ensure_ascii=False)))
        return path


def load(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["frames"] = np.cumsum(d.pop("delta"), axis=0, dtype=np.uint8)
    d["meta"] = json.loads(str(d["meta"]))
    return d


def make_detector(rec, **overrides):
    """녹화 시작 시점과 같은 상태의 검출기. 저장된 영상이 이미 잘라서 축소한 것이라 region 전체, scale 1."""
    g = rec["meta"]["geometry"]
    params = dict(skin_thresh=g["skin_thresh"], open_r=g["open_r"], close_r=g["close_r"], min_area=g["min_area"],
                  circle_factor=g["circle_factor"], finger_min_width=g["finger_min_width"], pinch=g["pinch"])
    params.update(overrides)
    det = ClassicDetector(scale=1, skin=SkinModel(rec["skin"].copy()), **params)
    if rec["bg_mean"].size:
        det.bg.mean = rec["bg_mean"].copy()
    center = rec["meta"].get("prev_center")
    det.prev_center = tuple(center) if center else None
    return det


def screen_point(rec, tip_px):
    """처리 해상도의 손끝 -> 화면 좌표(녹화 때의 캘리브레이션, 없으면 ROI 선형 대응). 평활은 하지 않는다."""
    meta, g = rec["meta"], rec["meta"]["geometry"]
    tip = ((g["px0"] + (tip_px[0] + 0.5) * g["scale"]) / g["fw"], (g["py0"] + (tip_px[1] + 0.5) * g["scale"]) / g["fh"])
    width, height = meta.get("screen", (1, 1))
    if meta.get("homography"):
        x, y = apply_homography(np.array(meta["homography"], float), tip)
    else:
        x0, y0, x1, y1 = meta.get("roi", (0, 0, 1, 1))
        x, y = (tip[0] - x0) / (x1 - x0) * width, (tip[1] - y0) / (y1 - y0) * height
    return (float(min(max(x, 0.0), width)), float(min(max(y, 0.0), height)))


def replay(rec, detector=None, swipe=None, draw=None):
    """녹화를 다시 돌려 프레임마다 dict 를 낸다.

    제스처 판정에 넣는 점은 녹화 때 화면에 있던 위치를 쓰고, 그때 점이 꺼져 있었으면(판정 로직이 달라져
    지금은 켜졌을 프레임) 직전 프레임의 손끝을 화면 좌표로 옮겨 대신 쓴다.
    """
    det = detector or make_detector(rec)
    swipe, draw = swipe or SwipeGesture(), draw or DrawGesture()
    shown = None                        # 직전 프레임까지 반영해 화면에 그려져 있을 점
    ui = rec["ui"]
    dots = {}
    for row in ui:                      # 프레임마다 그 프레임을 처음 처리한 UI 틱의 점
        seq = int(row[1])
        if seq >= 0 and seq not in dots and not np.isnan(row[2]) and row[4] > 0.6:
            dots[seq] = (row[2], row[3])
    rows = []
    for frame, t, seq, label in zip(rec["frames"], rec["times"], rec["seqs"], rec["labels"]):
        out = det.detect(frame)
        seq = int(seq)
        pf = PinchFrame(seq, float(t), out.palm, out.tip_px if out.active else None, out.pair,
                        out.fingers, out.tip_px, out.open_hand)
        width = out.raw_mask.shape[1] if out.raw_mask is not None else 0
        swiped = swipe.update(SwipeFrame(seq, float(t), out.palm, out.fingers, width, out.open_hand))
        dot = dots.get(seq, shown)
        event = draw.update(pf, float(t), dot, True)
        if draw.anchor is None:         # 점을 고정한 동안에는 손끝을 따라가지 않는다
            visible = out.tip_px is not None and (out.active or draw.pinch.tracking or draw.pen)
            shown = screen_point(rec, out.tip_px) if visible else None
        reach = dist(out.tip_px, out.palm[:2]) / out.palm[2] if out.palm and out.tip_px else None
        rows.append(dict(seq=seq, t=float(t), label=int(label), fingers=out.fingers, palm=out.palm,
                         tip=out.tip_px, active=out.active, open=out.open_hand, reach=reach, dot=dot,
                         phase=draw.pinch.phase, pen=draw.pen, swipe=swiped, event=event, out=out))
    return rows


def main():
    rec = load(sys.argv[1])
    meta = rec["meta"]
    print(json.dumps({k: v for k, v in meta.items() if k != "geometry"}, ensure_ascii=False))
    print(f"프레임 {len(rec['frames'])}장 {rec['frames'].shape[1:]}, "
          f"{rec['times'][-1] - rec['times'][0]:.1f}초, 배경 {'있음' if rec['bg_mean'].size else '없음'}")
    t0 = rec["times"][0]
    for r in replay(rec):
        palm = "-" if r["palm"] is None else f"({r['palm'][0]:.0f},{r['palm'][1]:.0f}) r={r['palm'][2]:.1f}"
        reach = "-" if r["reach"] is None else f"{r['reach']:.2f}"
        event = r["event"][0] if r["event"] else ""
        extra = " ".join(str(v) for v in (r["swipe"], event) if v)
        print(f"{r['seq']:5d} {r['t'] - t0:6.2f}s L{r['label']} 손가락 {r['fingers']}{' 편손' if r['open'] else '     '} "
              f"손바닥 {palm:22s} 손끝거리 {reach:5s} {r['phase']:8s}{' 펜' if r['pen'] else '   '} {extra}")


if __name__ == "__main__":
    main()
