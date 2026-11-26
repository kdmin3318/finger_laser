"""기록된 한 프레임으로 단계별 처리 시간을 측정한다. 웹캠 FPS 측정은 --debug-tracking을 쓴다."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from apps.common import DEFAULT_REGION, POINT_ROI
from hybrid.detector import HybridDetector
from hybrid.diagnostics import distribution


def benchmark(detector, frame, frames=120, warmup=10, preview=None, clock=time.perf_counter):
    if frames <= 0 or warmup < 0:
        raise ValueError("frames must be positive and warmup must be nonnegative")
    rows, sources = [], Counter()
    for i in range(warmup + frames):
        start = clock()
        out = detector.detect(frame)
        detected = clock()
        if preview is not None:
            preview(frame, out)
        end = clock()
        if i >= warmup:
            rows.append({**{key + "_ms": value * 1000 for key, value in out.timings.items()},
                         "detector_ms": (detected - start) * 1000,
                         "preview_ms": (end - detected) * 1000, "pipeline_ms": (end - start) * 1000})
            sources[getattr(out, "source", "unknown")] += 1
    summary = {key: distribution([row.get(key, 0) for row in rows]) for key in rows[0]}
    return dict(input="repeated image; excludes camera wait and Qt rendering", frames=frames,
                frame_size=[frame.shape[1], frame.shape[0]], timings=summary,
                processing_fps=1000 * frames / max(sum(row["pipeline_ms"] for row in rows), 1e-9),
                sources=dict(sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--region", type=float, nargs=4, default=DEFAULT_REGION)
    parser.add_argument("--preview", action="store_true", help="미리보기 영상 생성 시간 포함 (OS 입력 없음)")
    parser.add_argument("--minimal-preview", action="store_true", help="손끝/관절 표시만 그리는 전체 화면 카메라용 미리보기")
    parser.add_argument("--width", type=int, help="입력 이미지를 지정 폭으로 축소해 해상도별 처리량 비교")
    parser.add_argument("--opencv-threads", type=int, help="비교할 OpenCV 스레드 수")
    parser.add_argument("--output", type=Path, help="측정 결과 JSON 경로 (예: data/perf_after.json)")
    args = parser.parse_args()
    if args.frames <= 0 or args.warmup < 0:
        parser.error("--frames는 양수, --warmup은 0 이상이어야 합니다.")
    if any(value is not None and value <= 0 for value in (args.width, args.opencv_threads)):
        parser.error("--width와 --opencv-threads는 양수여야 합니다.")
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    frame = cv2.imdecode(np.frombuffer(args.image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error("이미지 파일을 읽을 수 없습니다.")
    if args.width is not None:
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (args.width, round(h * args.width / w)))
    detector = HybridDetector(region=tuple(args.region))
    try:
        preview = None
        if args.preview:
            from apps.overlay import Tracker
            tracker = Tracker(POINT_ROI, lambda: detector)
            tracker.detector = detector
            preview = lambda image, out: tracker._draw_preview(image, out, not args.minimal_preview)
        result = benchmark(detector, frame, args.frames, args.warmup, preview)
        result.update(opencv_threads=cv2.getNumThreads(), minimal_preview=args.minimal_preview)
    finally:
        detector.close()
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
