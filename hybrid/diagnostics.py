"""선택적 실행 계측. 카메라 처리 FPS와 단계별 지연, 검출기 전환을 구분한다."""
from collections import Counter, deque
from statistics import mean


def distribution(values):
    ordered = sorted(values)
    n = len(ordered)
    return {"median": (ordered[(n - 1) // 2] + ordered[n // 2]) / 2,
            "p95": ordered[min(n - 1, int((n - 1) * 0.95 + 0.5))]}


class TrackingDiagnostics:
    def __init__(self, window=120):
        self.rows = deque(maxlen=window)
        self.previous_source = self.previous_status = None
        self.switches = self.dropouts = self.losses = self.recoveries = 0
        self.rejections = Counter()

    def record(self, timestamp, capture_ms, preview_ms, frame_age_ms, out):
        source = getattr(out, "source", "mediapipe" if "mediapipe" in out.timings else "classic")
        status = getattr(out, "tracking_state", "tracked" if out.tip is not None else "lost")
        rejection = getattr(out, "rejection", None)
        if rejection:
            self.rejections[rejection] += 1
        if self.previous_source is not None and source != self.previous_source:
            self.switches += 1
        if status != self.previous_status:
            self.dropouts += status in ("coasting", "fallback") and self.previous_status == "tracked"
            self.losses += status == "lost"
            self.recoveries += status == "tracked" and self.previous_status in ("coasting", "fallback", "lost")
        self.previous_source, self.previous_status = source, status
        self.rows.append(dict(timestamp=timestamp, capture_ms=capture_ms, preview_ms=preview_ms,
                              frame_age_ms=frame_age_ms,
                              classic_ms=1000 * out.timings.get("classic_total",
                                  sum(out.timings.values()) if source == "classic" else 0),
                              mediapipe_ms=1000 * out.timings.get("mediapipe_total",
                                                                 out.timings.get("mediapipe", 0)),
                              fusion_ms=1000 * out.timings.get("fusion", 0)))
        span = self.rows[-1]["timestamp"] - self.rows[0]["timestamp"]
        result = {key: mean(row[key] for row in self.rows) for key in self.rows[0] if key != "timestamp"}
        result.update(fps=(len(self.rows) - 1) / span if span > 0 else 0,
                      frame_p95_ms=distribution([row["frame_age_ms"] for row in self.rows])["p95"],
                      source=source, status=status, switches=self.switches,
                      dropouts=self.dropouts, losses=self.losses, recoveries=self.recoveries,
                      rejection=rejection, rejections=dict(self.rejections))
        return result


def format_debug(info, mouse=None):
    text = (f"DEBUG fps={info['fps']:.1f} classic={info['classic_ms']:.1f}ms "
            f"mp={info['mediapipe_ms']:.1f}ms fusion={info['fusion_ms']:.1f}ms "
            f"capture={info['capture_ms']:.1f}ms preview={info['preview_ms']:.1f}ms "
            f"age={info['frame_age_ms']:.1f}ms p95={info['frame_p95_ms']:.1f}ms\n"
            f"source={info['source']} hand={info['status']} switches={info['switches']} "
            f"dropouts={info['dropouts']} losses={info['losses']} returns={info['recoveries']} "
            f"detector_reject={info.get('rejection')} rejects={info.get('rejections', {})}")
    if mouse is not None:
        text += (f" motion={mouse.tracking_state} click={mouse.gesture.phase} "
                 f"state={mouse.gesture.state.name} ready={mouse.gesture.ready} "
                 f"fingers={mouse.finger_states} "
                 f"gesture_pose={mouse.gesture.effective_states} pose_rule={mouse.gesture.pose_rule} "
                 f"anchor={mouse.click_anchor} anchor_kind={mouse.lock_anchor_kind} sample_age_ms={mouse.sample_age_ms} "
                 f"input_reject={mouse.rejection_reason} "
                 f"xy={mouse.output_position} L/R={mouse.click_counts['left']}/{mouse.click_counts['right']} "
                 f"last_click={mouse.last_click_position}")
    return text
