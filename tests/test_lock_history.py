from hybrid.history import StablePointerHistory


def test_stability_requires_multiple_recent_camera_samples_not_ui_duplicates():
    history = StablePointerHistory()
    for _ in range(20):
        history.append(0, (500, 400))
    assert history.anchor(0.1) is None
    history.append(0.03, (502, 400))
    history.append(0.06, (501, 400))
    assert history.anchor(0.09) == (501, 400)
    assert history.anchor(0.4) is None


def test_fast_motion_is_not_used_as_stable_lock_coordinate():
    history = StablePointerHistory()
    for i in range(5):
        history.append(i * 0.03, (500 + i * 30, 400))
    assert history.anchor(0.15) is None
    assert history.latest(0.15) == (620, 400)
    assert history.latest(0.5) is None
    for i in range(5, 15):
        history.append(i * 0.03, (620, 400))
    assert history.anchor(0.45) == (620, 400)


def test_stable_anchor_is_available_at_ten_camera_frames_per_second():
    history = StablePointerHistory()
    for i in range(3):
        history.append(i * 0.1, (500, 400))
    assert history.anchor(0.3) == (500, 400)
