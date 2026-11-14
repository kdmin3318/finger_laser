"""이진 영상 처리: 적분 영상 박스 필터, 모폴로지, 연결 요소 라벨링 (numpy 직접 구현)."""
import numpy as np


def box_sum(img, r, pad_value=0):
    """(2r+1)x(2r+1) 창 안의 합. 적분 영상(누적합)을 써서 창 크기와 무관하게 픽셀당 O(1)."""
    k = 2 * r + 1
    p = np.pad(img.astype(np.int32), r, constant_values=pad_value)
    ii = np.zeros((p.shape[0] + 1, p.shape[1] + 1), np.int32)
    ii[1:, 1:] = p.cumsum(0).cumsum(1)
    return ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]


def box_mean(img, r):
    """박스 평균(가장자리는 창 안에 실제로 들어온 픽셀 수로 나눈다)."""
    ones = np.ones(img.shape, np.int32)
    return box_sum(img, r) / box_sum(ones, r)


def dilate(mask, r):
    """팽창: 창 안에 전경이 하나라도 있으면 전경."""
    if r <= 0:
        return mask.copy()
    return box_sum(mask, r) > 0


def erode(mask, r):
    """침식: 창 안이 모두 전경일 때만 전경. 영상 밖은 전경으로 본다(OpenCV 기본 동작과 동일)."""
    if r <= 0:
        return mask.copy()
    k = 2 * r + 1
    return box_sum(mask, r, pad_value=1) == k * k


def opening(mask, r):
    """열림 = 침식 후 팽창. 반경 r 보다 작은 잡음 점을 지운다."""
    return dilate(erode(mask, r), r)


def closing(mask, r):
    """닫힘 = 팽창 후 침식. 반경 r 보다 작은 구멍과 틈을 메운다."""
    return erode(dilate(mask, r), r)


def find_runs(mask):
    """각 행에서 연속된 전경 구간(run)을 찾는다. 반환: (행, 시작열, 끝열(미포함)) 배열."""
    m = np.zeros((mask.shape[0], mask.shape[1] + 2), np.int8)
    m[:, 1:-1] = mask
    d = np.diff(m, axis=1)
    rows, starts = np.nonzero(d == 1)
    _, ends = np.nonzero(d == -1)  # 행 우선 순서로 나오므로 starts 와 짝이 맞는다
    return rows, starts, ends


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]  # 경로 압축
        i = parent[i]
    return i


def label_components(mask):
    """8-연결 연결 요소 라벨링. 픽셀이 아니라 run 단위로 union-find 를 해서 파이썬 반복을 줄인다.

    반환: dict(rows, starts, ends, label(run별 요소 번호), areas, cx, cy, count)
    """
    rows, starts, ends = find_runs(mask)
    n = len(rows)
    parent = list(range(n))
    if n:
        row_begin = np.searchsorted(rows, np.arange(mask.shape[0] + 1))
        s_list, e_list = starts.tolist(), ends.tolist()
        for y in range(1, mask.shape[0]):
            i, i_end = row_begin[y - 1], row_begin[y]      # 윗줄 run
            j, j_end = row_begin[y], row_begin[y + 1]      # 현재 줄 run
            while i < i_end and j < j_end:
                # 대각선까지 붙어 있으면 연결(8-연결): s1 <= e2 and s2 <= e1 (끝은 미포함)
                if s_list[i] <= e_list[j] and s_list[j] <= e_list[i]:
                    a, b = _find(parent, i), _find(parent, j)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
                if e_list[i] < e_list[j]:
                    i += 1
                else:
                    j += 1
    roots = np.array([_find(parent, i) for i in range(n)], np.int64)
    uniq, label = np.unique(roots, return_inverse=True)
    length = (ends - starts).astype(np.float64)
    areas = np.bincount(label, weights=length, minlength=len(uniq))
    sum_x = np.bincount(label, weights=(starts + ends - 1) * length / 2, minlength=len(uniq))
    sum_y = np.bincount(label, weights=rows * length, minlength=len(uniq))
    with np.errstate(invalid="ignore", divide="ignore"):
        cx, cy = sum_x / areas, sum_y / areas
    return dict(rows=rows, starts=starts, ends=ends, label=label,
                areas=areas, cx=cx, cy=cy, count=len(uniq))


def component_mask(comps, index, shape):
    """라벨링 결과에서 index 번째 요소만 그린 마스크."""
    out = np.zeros(shape, bool)
    sel = np.nonzero(comps["label"] == index)[0]
    for r, s, e in zip(comps["rows"][sel], comps["starts"][sel], comps["ends"][sel]):
        out[r, s:e] = True
    return out
