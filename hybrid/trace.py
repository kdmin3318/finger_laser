"""선택적 JSONL 관측 기록. 영상/이미지는 기록하지 않는다."""
from dataclasses import asdict, is_dataclass
import json
import math
import time
import uuid
from hybrid.gestures import GESTURE_POLICY


def plain(value):
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    return value


class TrackingTrace:
    def __init__(self, path, context):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8")
        self.error = None
        self.session = uuid.uuid4().hex
        self.last_flush = time.perf_counter()
        self.write(dict(event="session", schema=2,
                        context=dict(context, gesture_policy=GESTURE_POLICY)))

    def write(self, record):
        if self.error is not None:
            return
        try:
            self.file.write(json.dumps(plain(dict(record, session=self.session)), allow_nan=False) + "\n")
            if time.perf_counter() - self.last_flush >= 1:
                self.file.flush()
                self.last_flush = time.perf_counter()
        except OSError as exc:
            self.error = str(exc)

    def close(self):
        try:
            self.file.close()
        except OSError as exc:
            self.error = str(exc)


def mouse_snapshot(mouse):
    if mouse is None:
        return None
    return dict(enabled=mouse.enabled, motion=mouse.tracking_state, phase=mouse.gesture.phase,
                error=mouse.error, click_error=mouse.click_error,
                gesture_state=mouse.gesture.state.name, locked=mouse.gesture.holding, ready=mouse.gesture.ready,
                gesture_pose=mouse.gesture.effective_states, pose_rule=mouse.gesture.pose_rule,
                recovering=mouse.motion.recovering,
                ready_recovery_until=mouse.gesture.ready_recovery_until,
                direct=mouse.motion.direct,
                screen=mouse.output_position, anchor=mouse.click_anchor,
                lock_anchor_kind=mouse.lock_anchor_kind,
                counts=dict(mouse.click_counts), clicked_at=mouse.last_click_position,
                rejection=mouse.rejection_reason,
                sample_age_ms=mouse.sample_age_ms,
                finger_states=mouse.finger_states,
                history=[dict(timestamp=t, screen=p) for t, p in mouse.history.records])
