"""설치 검증 - 실제로 걸어본 기록을 예상 감지 영역과 비교 (설치 도우미 '설치 검증' 단계)

입력 (모두 평면도 좌표, 단위 m·초)
  points        테스트하는 동안 받은 감지 [(t, track_id, x, y), ...]
  path          사람이 실제로 걸은 경로 (꺾은선) - 설치 도우미에서 찍어 둔 경로
  expected_fn   예상 감지 함수 (x, y) -> bool  (도우미의 '예상 가림' 계산과 같은 것)
  door          감시할 현관 중심 (x, y)과 문 진입 반경

구역 (CELL 격자)
  감지 확인       실제로 사람이 잡힌 칸
  감지 실패 의심  걸은 경로가 지나갔는데 근처에서 한 번도 안 잡힌 칸
                  + 추적이 끊긴 동안 지나갔을 직선 구간 (끊긴 위치만으로 사각지대라고 정하지 않고 경로와 비교)
  미검증          예상 감지 범위 안이지만 아직 걸어보지 않은 칸

감지점이 많다는 이유만으로 좋은 설치라고 보지 않도록, 지표는 '걸은 경로 중 잡힌 비율',
'끊김 횟수·시간', '현관 앞 감지'로만 비교합니다.
필요: numpy, scipy
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

CELL = 0.25               # 구역 격자 크기 (m)
PATH_STEP = 0.1           # 경로를 이 간격으로 나눠서 비교
NEAR_PATH = 0.5           # 경로 점에서 이 거리 안에 감지가 있으면 '잡힘'
BREAK_MIN_S = 0.5         # 감지가 이 시간보다 오래 없으면 '끊김'
GAP_SEGMENT_MAX_S = 15.0  # 끊긴 동안 지나간 직선 구간은 이 시간 안의 끊김만 (너무 길면 어디로 갔는지 모름)
OBSERVED_MIN = 2          # 이만큼 이상 잡힌 칸만 '감지 확인'


def sample_path(path, step: float = PATH_STEP) -> np.ndarray:
    """꺾은선 경로를 step 간격 점들로 (N, 2)"""
    pts = [tuple(map(float, p)) for p in path]
    if len(pts) < 2:
        return np.array(pts, dtype=float).reshape(-1, 2)
    out = []
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        k = max(1, int(math.ceil(math.hypot(x2 - x1, y2 - y1) / step)))
        for j in range(k):
            a = j / k
            out.append((x1 + (x2 - x1) * a, y1 + (y2 - y1) * a))
    out.append(pts[-1])
    return np.array(out, dtype=float)


def path_length(path) -> float:
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path[:-1], path[1:])))


def cell_of(x, y, cell: float = CELL):
    return np.floor(np.asarray(x, dtype=float) / cell).astype(int), np.floor(np.asarray(y, dtype=float) / cell).astype(int)


def cell_center(i: int, j: int, cell: float = CELL) -> tuple[float, float]:
    return (i + 0.5) * cell, (j + 0.5) * cell


def expected_cells(expected_fn, bounds, cell: float = CELL) -> set:
    """예상 감지 범위 안의 칸들. bounds = (xmin, xmax, ymin, ymax)"""
    x0, x1, y0, y1 = bounds
    out = set()
    for i in range(int(math.floor(x0 / cell)), int(math.ceil(x1 / cell))):
        for j in range(int(math.floor(y0 / cell)), int(math.ceil(y1 / cell))):
            cx, cy = cell_center(i, j, cell)
            if expected_fn(cx, cy):
                out.add((i, j))
    return out


@dataclass
class TrialResult:
    name: str
    radar: dict = field(default_factory=dict)      # 테스트할 때 레이더 위치·각도 (x, y, angle, mirror_x)
    started_at: str = ""
    duration_s: float = 0.0
    n_points: int = 0
    n_tracks: int = 0
    path_len_m: float = 0.0
    path_ratio: float = 0.0          # 걸은 경로 중 실제로 잡힌 비율
    expected_ratio: float = 0.0      # 걸은 경로 중 예상 감지 범위 안 비율 (이론)
    agree_ratio: float = 0.0         # 경로에서 예상과 실제가 같은 비율
    missed_expected_m: float = 0.0   # 예상은 보인다고 했는데 실제로 못 본 경로 길이
    unexpected_m: float = 0.0        # 예상은 안 보인다고 했는데 실제로 잡힌 경로 길이
    n_breaks: int = 0
    break_time_s: float = 0.0
    max_gap_s: float = 0.0
    door_min_m: float | None = None  # 현관 중심에서 가장 가까이 잡힌 거리
    door_seen: bool = False          # 문 진입 반경 안에서 잡힌 적 있음
    cell: float = CELL
    cells: dict = field(default_factory=dict)      # {"observed"|"suspected"|"unverified": [[i, j], ...]}
    path: list = field(default_factory=list)
    notes: str = ""

    def rank_key(self):
        """시도 비교 순서: 현관 앞 감지 → 경로 감지율 → 끊김 적음 → 끊긴 시간 짧음"""
        return (self.door_seen, round(self.path_ratio, 3), -self.n_breaks, -round(self.break_time_s, 1))

    def line(self) -> str:
        """시도 비교 목록 한 줄 (중요한 것부터)"""
        r = self.radar or {}
        return (f"{self.name} | 경로 {self.path_ratio:.0%}(예상 {self.expected_ratio:.0%}) | 끊김 {self.n_breaks}회 "
                f"{self.break_time_s:.1f}초 | 현관 {'✓' if self.door_seen else '✗'} | "
                f"({r.get('x', 0):+.2f}, {r.get('y', 0):.2f}) {r.get('angle', 0):.0f}°")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrialResult":
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in keys})


def best_trial(results: list) -> "TrialResult | None":
    return max(results, key=lambda r: r.rank_key()) if results else None


def analyze_trial(points, path, expected_fn=None, exp_cells: set | None = None, door=None,
                  door_r: float = 1.0, name: str = "시도", radar: dict | None = None,
                  t_start: float | None = None, t_end: float | None = None, cell: float = CELL) -> TrialResult:
    """테스트 기록 하나를 분석한다 (설명은 파일 맨 위)."""
    from scipy.spatial import cKDTree
    P = np.array([(float(t), int(k), float(x), float(y)) for t, k, x, y in points], dtype=float).reshape(-1, 4)
    if len(P):
        P = P[np.argsort(P[:, 0], kind="stable")]
    res = TrialResult(name=name, radar=dict(radar or {}), started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                      cell=cell, path=[list(map(float, p)) for p in (path or [])])
    t0 = t_start if t_start is not None else (P[0, 0] if len(P) else 0.0)
    t1 = t_end if t_end is not None else (P[-1, 0] if len(P) else 0.0)
    res.duration_s = float(max(0.0, t1 - t0))
    res.n_points = int(len(P))
    res.n_tracks = int(len(np.unique(P[:, 1]))) if len(P) else 0

    observed: dict = {}
    if len(P):
        ci, cj = cell_of(P[:, 2], P[:, 3], cell)
        for a, b in zip(ci.tolist(), cj.tolist()):
            observed[(a, b)] = observed.get((a, b), 0) + 1
    obs_cells = {k for k, n in observed.items() if n >= OBSERVED_MIN}

    # 끊김: 첫 감지와 마지막 감지 사이에서 BREAK_MIN_S보다 오래 아무도 안 잡힌 구간
    suspected: set = set()
    if len(P) > 1:
        ts = np.unique(P[:, 0])
        gaps = np.diff(ts)
        brk = np.where(gaps > BREAK_MIN_S)[0]
        res.n_breaks = int(len(brk))
        res.break_time_s = float(gaps[brk].sum()) if len(brk) else 0.0
        res.max_gap_s = float(gaps.max()) if len(gaps) else 0.0
        for k in brk:
            if gaps[k] > GAP_SEGMENT_MAX_S:
                continue
            a = P[P[:, 0] == ts[k]][-1]
            b = P[P[:, 0] == ts[k + 1]][0]
            seg = sample_path([(a[2], a[3]), (b[2], b[3])], cell / 2)
            if math.hypot(b[2] - a[2], b[3] - a[3]) > 0.3:
                si, sj = cell_of(seg[:, 0], seg[:, 1], cell)
                suspected |= set(zip(si.tolist(), sj.tolist()))

    # 경로와 비교
    S = sample_path(path or [], PATH_STEP)
    if len(S) >= 2:
        res.path_len_m = path_length(path)
        if len(P):
            d, _ = cKDTree(P[:, 2:4]).query(S)
            hit = d <= NEAR_PATH
        else:
            hit = np.zeros(len(S), dtype=bool)
        exp = np.array([bool(expected_fn(x, y)) for x, y in S]) if expected_fn else np.ones(len(S), dtype=bool)
        res.path_ratio = float(hit.mean())
        res.expected_ratio = float(exp.mean())
        res.agree_ratio = float((hit == exp).mean())
        step_len = res.path_len_m / max(len(S) - 1, 1)
        res.missed_expected_m = float((exp & ~hit).sum() * step_len)
        res.unexpected_m = float((~exp & hit).sum() * step_len)
        mi, mj = cell_of(S[~hit, 0], S[~hit, 1], cell)
        suspected |= set(zip(mi.tolist(), mj.tolist()))
    suspected -= obs_cells

    # 미검증: 예상 범위 안인데 안 잡혔고 걸은 경로에서도 먼 칸
    unverified: set = set()
    if exp_cells:
        if len(S) >= 2:
            centers = np.array([cell_center(i, j, cell) for i, j in exp_cells])
            dpath, _ = cKDTree(S).query(centers)
            tested = {c for c, dd in zip(exp_cells, dpath) if dd <= NEAR_PATH}
        else:
            tested = set()
        unverified = set(exp_cells) - obs_cells - suspected - tested

    if door is not None and len(P):
        dd = np.hypot(P[:, 2] - float(door[0]), P[:, 3] - float(door[1]))
        res.door_min_m = float(dd.min())
        res.door_seen = bool(res.door_min_m <= door_r)
    res.cells = {"observed": sorted(map(list, obs_cells)), "suspected": sorted(map(list, suspected)),
                 "unverified": sorted(map(list, unverified))}
    return res
