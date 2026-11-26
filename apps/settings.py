"""메뉴바 앱 설정. data/settings.json (패키징한 앱은 ~/Library/Application Support/FingerLaser) 에 저장한다."""
import json
from dataclasses import asdict, dataclass, fields

from apps.common import DATA

SETTINGS_PATH = DATA / "settings.json"
LASER_COLORS = {"빨강": "#ff1414", "초록": "#14ff50", "파랑": "#3c8cff", "주황": "#ff8c14", "분홍": "#ff3cc8"}


@dataclass
class Settings:
    camera: int = 0
    screen: str = ""            # 모니터 이름. 비어 있으면 주 모니터
    laser_color: str = "#ff1414"
    laser_size: float = 1.0     # 0.6 ~ 2.0
    smoothing: int = 5          # 떨림 보정 1(약함, 빠름) ~ 10(강함, 느림)
    pinch_sensitivity: int = 5  # 꼬집기 민감도 1(둔함) ~ 10(예민함)
    laser: bool = True
    swipe: bool = False
    draw: bool = False
    onboarded: bool = False     # 첫 실행 마법사를 끝냈는지

    @classmethod
    def load(cls, path=SETTINGS_PATH):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        names = {f.name for f in fields(cls)}
        out = cls()
        for key, value in raw.items():
            if key not in names:
                continue
            default = getattr(out, key)
            if isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if type(value) is type(default):
                setattr(out, key, value)
        return out

    def save(self, path=SETTINGS_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")


def euro_params(smoothing):
    """떨림 보정 단계 -> 1€ 필터 (min_cutoff, beta). 5 가 기존 기본값(1.0, 0.007)."""
    s = min(max(smoothing, 1), 10)
    return 3.0 * (1 / 3.0) ** ((s - 1) / 4) if s <= 5 else 1.0 * 0.25 ** ((s - 5) / 5), 0.007


def pinch_close_ratio(sensitivity):
    """꼬집기 민감도 -> PinchGesture.CLOSE (벌렸을 때 손끝 거리 대비 닫힘으로 보는 비율). 5 가 기본값 0.85.

    예민할수록 검지를 덜 접어도 붙인 것으로 본다(1 -> 0.75, 10 -> 0.92).
    """
    k = (min(max(sensitivity, 1), 10) - 5) / 5      # -0.8 ~ 1
    return 0.85 + (0.07 if k > 0 else 0.125) * k
