"""실제 손 녹화(2026-11-26)에서 잰 수치로 만든 제스처 테스트용 프레임. 영상 없이 판정 로직만 시험한다.

처리 해상도 좌표. 손바닥 반경 19px 기준으로 편 검지 끝은 중심에서 약 3.3배, 꼬집은 손의 윤곽 끝은 약 2.4배,
주먹은 약 1.6배 거리에 있다.
"""
from pointer.pinch import PinchFrame

PALM = (60.0, 108.0, 19.0)
POSES = {                      # 이름: (손가락 수, 윤곽 맨 끝, 편 손 여부)
    "point": (1, (47.0, 46.5), False),      # 검지 하나
    "open": (2, (48.5, 45.2), False),       # 검지를 세운 채 엄지를 벌림(ㄴ 모양)
    "bend": (2, (34.3, 53.4), False),       # 검지를 엄지 쪽으로 접기 시작(엄지는 아직 따로 보임)
    "half": (1, (29.6, 68.4), False),       # 거의 붙음
    "pinched": (1, (30.3, 72.0), False),    # 붙음: 엄지와 검지가 한 덩어리
    "fist": (0, (47.0, 80.0), False),
    "hand": (1, (49.0, 50.0), True),        # 손가락을 붙여서 편 손(손가락 수는 1로 세어진다)
}


def pinch_frame(seq, pose, time=None, shift=(0.0, 0.0)):
    """pose 가 None 이면 손을 놓친 프레임. shift 는 손 전체의 이동(px)."""
    time = seq / 30 if time is None else time
    if pose is None:
        return PinchFrame(seq, time, None, None, None)
    fingers, tip, is_open = POSES[pose]
    dx, dy = shift
    tip = (tip[0] + dx, tip[1] + dy)
    palm = (PALM[0] + dx, PALM[1] + dy, PALM[2])
    return PinchFrame(seq, time, palm, tip if fingers == 1 and not is_open else None, None, fingers, tip, is_open)
