"""JSONL 좌표·관절 기록을 OS 입력 없이 다시 실행한다. 영상 검출기는 재실행하지 않는다."""
import argparse
from collections import Counter
from dataclasses import fields
import json
import math
from pathlib import Path

from hybrid.coordinates import map_mouse_point
from hybrid.mouse import MouseController
from hybrid.tracking import TrackingSample


class ReplayMouse:
    def __init__(self):
        self.position = None
        self.clicks = []
        self.moves = []

    def move_to(self, x, y):
        self.position = (x, y)
        self.moves.append(self.position)

    def click(self, button):
        self.clicks.append(dict(button=button, screen=self.position))


def restore_sample(data):
    allowed = {field.name for field in fields(TrackingSample)}
    data = {key: value for key, value in data.items() if key in allowed}
    for key in ("tip", "raw_classic", "raw_mediapipe", "fused_tip", "frame_size"):
        if data.get(key) is not None:
            data[key] = tuple(float(value) for value in data[key])
    if data.get("states") is not None:
        data["states"] = tuple(data["states"])
    for key in ("metrics", "finger_vectors"):
        if data.get(key) is not None:
            data[key] = tuple(tuple(float(v) for v in item) if item is not None else None for item in data[key])
    return TrackingSample(**data)


def replay(path):
    now, mapping = [0.0], [{}]
    backend = ReplayMouse()
    controller = MouseController(backend, lambda tip: map_mouse_point(tip, **mapping[0]).screen,
                                 clock=lambda: now[0])
    sources, rejections = Counter(), Counter()
    frames = 0
    session = None
    camera_samples = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["event"] == "session":
                session = row["session"]
                backend = ReplayMouse()
                controller = MouseController(backend, lambda tip: map_mouse_point(tip, **mapping[0]).screen,
                                             clock=lambda: now[0])
                frames = 0
                sources.clear()
                rejections.clear()
                camera_samples.clear()
                continue
            if row["event"] != "frame" or row.get("mouse") is None:
                if row["event"] == "pointer_lock_released":
                    controller.release_lock()
                if row["event"] in ("display_changed", "mapping_mode_changed"):
                    controller.reset()
                    controller.last_click_position = None
                    backend.position = None
                    backend.moves.append(None)  # 서로 다른 논리 좌표계 사이의 거리를 합산하지 않는다.
                continue
            frames += 1
            now[0], mapping[0] = row["now"], row["mapping"]
            desired_enabled = row["mouse"]["enabled"]
            if desired_enabled != controller.enabled:
                controller.set_enabled(desired_enabled)
            sample = restore_sample(row["sample"])
            controller.motion.direct = row["mouse"].get("direct", False)
            camera_samples.add(sample.timestamp)
            controller.update(sample, allowed=row["allowed"])
            sources[sample.source] += 1
            projection = map_mouse_point(sample.pointer_tip, **mapping[0]) if sample.pointer_tip is not None else None
            if projection is not None and not projection.valid:
                rejections[projection.reason] += 1
    return dict(session=session, frames=frames, camera_samples=len(camera_samples),
                clicks=backend.clicks, sources=dict(sources), mapping_rejections=dict(rejections),
                max_output_step=max((math.dist(a, b) for a, b in zip(backend.moves, backend.moves[1:])
                                     if a is not None and b is not None), default=0),
                final_screen=backend.position, os_input=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.trace), indent=2))


if __name__ == "__main__":
    main()
